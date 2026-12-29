"""The leak tests: nothing that became public after a snapshot may change that snapshot."""

import numpy as np
import pandas as pd
import pytest

import features
from fetch import reduce_events

T = pd.Timestamp("2020-12-31")


def report(key, received, added, code="ABC", kind="Malfunction", **extra):
    return {"mdr_report_key": key, "date_received": received, "date_added": added, "event_type": kind,
            "report_number": "0012345-2020-1", "report_source_code": "Manufacturer report",
            "device": [{"device_report_product_code": code, "manufacturer_d_name": "Acme Medical, Inc."}],
            "product_problems": ["Battery Problem"], **extra}


REPORTS = [report("1", "20190305", "20190305"), report("2", "20200610", "20200610", kind="Death"),
           report("3", "20200810", "20200812"), report("4", "20200811", "20200811", code="XYZ")]
RECALLS = pd.DataFrame(
    [("ABC", "1", "2018-02-01", "2018-03-01", "12345", "2018-03-10", "Acme Medical", "old"),
     ("ABC", "2", "2020-11-01", "2021-02-01", "12345", None, "Acme Medical", "started before, posted after"),
     ("ABC", "3", "2021-05-01", "2021-06-01", "12345", "2021-06-05", "Acme Medical", "the answer"),
     ("XYZ", "4", "2021-07-01", "2021-08-01", "", None, "Other Co", "not Class I")],
    columns=["code", "event", "start", "known", "fei", "class1_known", "firm_name", "reason"])
for column in ("start", "known", "class1_known"):
    RECALLS[column] = pd.to_datetime(RECALLS[column])


def build(monkeypatch, reports, recalls):
    counts, problems, names = reduce_events(reports)
    tables = {"counts": counts, "problems": problems, "names": names}
    codes = pd.DataFrame({"name": ["Pump", "Tray"], "panel": ["HO", "HO"], "regulation": ["880.1", "880.1"],
                          "device_class": [2.0, 2.0], "implant": 0.0, "life_support": 0.0, "exempt": 0.0},
                         index=pd.Index(["ABC", "XYZ"], name="code"))
    clearances = pd.DataFrame({"code": ["ABC", "ABC"], "date": pd.to_datetime(["2015-01-01", "2021-01-15"]),
                               "firm": ["ACME", "ACME"], "supplement": False})
    products = pd.DataFrame({"firm": ["ACME", "ACME"], "code": ["ABC", "ABC"], "m": [150, 210], "products": [3, 50]})
    monkeypatch.setattr(features, "load_events", lambda kind: tables[kind].copy())
    monkeypatch.setattr(features, "load_codes", lambda: codes)
    monkeypatch.setattr(features, "load_clearances", lambda: clearances)
    monkeypatch.setattr(features, "load_products", lambda: products)
    monkeypatch.setattr(features, "load_recalls", lambda: recalls.copy())
    return features.Builder()


def test_values_and_label(monkeypatch):
    rows = build(monkeypatch, REPORTS, RECALLS).snapshot(T).set_index("code")
    abc = rows.loc["ABC"]
    assert (abc.reports_12m, abc.death_12m, abc.reports_36m) == (2, 1, 3)
    assert (abc.recalls_ever, abc.class1_ever, abc.recalls_1y) == (1, 1, 0)  # event 2 was not posted yet
    assert (abc.label, abc.label_known) == (1, pd.Timestamp("2021-06-05"))
    assert (rows.loc["XYZ"].label, rows.loc["XYZ"].label_any) == (0, 1)
    assert rows.loc["XYZ"].any_known == pd.Timestamp("2021-08-01")
    assert abc.any_known == pd.Timestamp("2021-06-01")


def test_the_future_cannot_change_the_past(monkeypatch):
    before = build(monkeypatch, REPORTS, RECALLS).snapshot(T)
    later = [report("5", "20201115", "20201115", kind="Death"),  # inside the three-month publishing gap
             report("6", "20200601", "20240301", kind="Death"),  # received early, added years later
             report("7", "20210301", "20210301", code="NEW")]
    more = pd.concat([RECALLS, RECALLS.iloc[[2]].assign(event="9", start=pd.Timestamp("2020-12-01"))])
    after = build(monkeypatch, REPORTS + later, more).snapshot(T)
    pd.testing.assert_frame_equal(before, after)


def test_fields_filled_in_later_are_never_read():
    late = dict(remedial_action=["Recall"], removal_correction_number="Z-1-2021",
                mdr_text=[{"text_type_code": "Additional Manufacturer Narrative", "text": "RECALLED"}])
    plain, edited = reduce_events([REPORTS[0]]), reduce_events([{**REPORTS[0], **late}])
    for a, b in zip(plain, edited):
        pd.testing.assert_frame_equal(a, b)


def test_missing_registration_numbers_are_not_credited_to_a_company(monkeypatch):
    builder = build(monkeypatch, [*REPORTS, report("8", "20200701", "20200701", report_number="", )], RECALLS)
    assert "" not in builder.makers.index
    assert features.NO_MAKER in set(builder.counts.firm)
    other = builder.firm_recalls[builder.firm_recalls.event == "4"]
    assert list(other.firm) == ["OTHER"]


@pytest.mark.parametrize("name,key", [("Medtronic Vascular, Inc.", "MEDTRONIC"), ("MEDTRONIC MiniMed", "MEDTRONIC"),
                                      ("GE Healthcare", "GE HEALTHCARE"), ("St. Jude Medical", "ST JUDE"), (None, "")])
def test_firm_key(name, key):
    assert features.firm_key(name) == key


def test_growth_is_damped():
    assert np.isclose(features.growth(pd.Series([0]), pd.Series([0]), 0.5)[0], 0)
