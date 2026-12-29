"""One row per device type (FDA product code) at each snapshot date.

Every number uses only what the public files held on the snapshot date: reports by the month they
were added to the file and held back three more months, recalls by the date they were posted,
recall class by the date of the FDA enforcement report, clearances by decision date.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import csv

from fetch import RAW, load_zip

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "data" / "processed" / "features.parquet"
RECENT_YEARS = 3
NO_MAKER = "?"  # patients, hospitals and reports without a registration number count as one extra source
REPORT_LAG = 3  # months. On 2026-12-29 the newest full month of reports in openFDA was September.
CONTEXT = ROOT / "data" / "processed" / "context.json"
SNAPSHOTS = list(pd.date_range("2008-12-31", "2026-12-31", freq="QE"))
START = pd.Period("2004-01", "M")
SUMS = ["reports", "events", "death", "injury", "malfunction", "voluntary", "facility"]
ID = ["snapshot", "code"]
LABELS = ["label", "label_known", "label_any", "any_known"]
# Device problem terms chosen by the reporter, grouped into themes a reviewer would recognise.
THEMES = {
    "power": r"battery|power|charg|circuit|voltage",
    "heat_shock": r"shock|heat|burn|smok|spark|arcing|flame|electrical",
    "software_signal": r"software|program|display|alarm|communicat|transmi|message|sens(?:e|ing)|signal|telemetry",
    "breakage": r"break|crack|fractur|detach|separat|ruptur|twist|bent|torn|degrad|corro|material|loose|disconnect",
    "leak_flow": r"leak|flow|occlu|obstruct|pump|infus|deliver|inflat|deflat|suction|pressure",
    "wrong_reading": r"reading|measure|result|imprecis|inaccura|calibrat|test",
    "contamination": r"contamin|steril|packag|foreign|particul|expir|label|mark",
}
GENERIC = {"ADVANCED", "GENERAL", "AMERICAN", "UNITED", "INTERNATIONAL", "GLOBAL", "MEDICAL", "FIRST", "NATIONAL",
           "SHENZHEN", "GUANGZHOU", "BEIJING", "SHANGHAI", "HANGZHOU", "NINGBO", "SUZHOU", "ZHEJIANG", "JIANGSU",
           "DEUTSCHE", "NOVA", "PRECISION", "ORTHOPEDIC", "SURGICAL", "DENTAL", "CARDIAC", "UNIVERSAL", "BIO"}


def firm_key(name: str | None) -> str:
    """Rough company name: 'Medtronic Vascular, Inc.' and 'MEDTRONIC MiniMed' both become MEDTRONIC."""
    words = re.sub(r"[^A-Z0-9 ]", " ", (name or "").upper().replace("'", "")).split()
    if not words:
        return ""
    return words[0] if len(words[0]) > 3 and words[0] not in GENERIC else " ".join(words[:2])


def load_recalls() -> pd.DataFrame:
    """One row per recall event and device type, with the date it started and the date it was public."""
    # A recall's class is public only once its enforcement report is out.
    severe = {x["recall_number"]: x["report_date"] for x in load_zip(RAW / "enforcement.zip")
              if x.get("classification") == "Class I"}
    rows = [(x.get("product_code"), x["res_event_number"], x["event_date_initiated"],
             x.get("event_date_posted") or x.get("event_date_created"), (x.get("firm_fei_number") or "").lstrip("0"),
             severe.get(x["product_res_number"]), x.get("recalling_firm"), x.get("reason_for_recall"))
            for x in load_zip(RAW / "recall.zip") if x.get("product_code")]
    frame = pd.DataFrame(rows, columns=["code", "event", "start", "known", "fei", "class1_known", "firm_name", "reason"])
    frame["start"], frame["known"] = pd.to_datetime(frame.start), pd.to_datetime(frame.known)
    frame["known"] = frame[["start", "known"]].max(axis=1)
    frame["class1_known"] = pd.to_datetime(frame.class1_known, format="%Y%m%d")
    frame["class1_known"] = frame[["known", "class1_known"]].max(axis=1).where(frame.class1_known.notna())
    return (frame.sort_values("known").groupby(["code", "event"], as_index=False)
            .agg(start=("start", "min"), known=("known", "min"), fei=("fei", "first"), class1_known=("class1_known", "min"),
                 firm_name=("firm_name", "first"), reason=("reason", "first")))


def load_codes() -> pd.DataFrame:
    frame = pd.DataFrame([{
        "code": x["product_code"], "name": x["device_name"], "panel": x.get("medical_specialty") or x.get("review_panel"),
        "regulation": x.get("regulation_number") or "", "device_class": x.get("device_class"),
        "implant": float(x.get("implant_flag") == "Y"), "life_support": float(x.get("life_sustain_support_flag") == "Y"),
        "exempt": float(x.get("submission_type_id") == "4"),
    } for x in load_zip(RAW / "classification.zip")])
    frame["device_class"] = pd.to_numeric(frame.device_class, errors="coerce")
    return frame.drop_duplicates("code").set_index("code")


def load_clearances() -> pd.DataFrame:
    rows = [(x.get("product_code"), x.get("decision_date"), x.get("applicant"), False)
            for x in load_zip(RAW / "510k.zip")]
    rows += [(x.get("product_code"), x.get("decision_date"), x.get("applicant"), bool(x.get("supplement_number")))
             for x in load_zip(RAW / "pma.zip")]
    frame = pd.DataFrame(rows, columns=["code", "date", "applicant", "supplement"])
    frame["date"] = pd.to_datetime(frame.date, errors="coerce")
    frame["firm"] = frame.applicant.map(firm_key)
    return frame.dropna(subset=["code", "date"])


def load_products() -> pd.DataFrame:
    """Catalogue entries in the FDA device ID database, counted by company, device type and publish month."""
    with zipfile.ZipFile(RAW / "gudid.zip") as archive:
        def read(name: str, columns: list[str]) -> pd.DataFrame:
            with archive.open(name) as file:
                return csv.read_csv(file, parse_options=csv.ParseOptions(delimiter="|", quote_char=False),
                                    convert_options=csv.ConvertOptions(include_columns=columns, column_types={
                                        c: "string" for c in columns})).to_pandas()
        device = read("device.txt", ["PrimaryDI", "devicePublishDate", "companyName"])
        codes = read("productCodes.txt", ["PrimaryDI", "productCode"]).drop_duplicates()
    device["firm"] = device.companyName.map({n: firm_key(n) for n in device.companyName.unique()})
    device["m"] = month_index(device.devicePublishDate.str.replace("-", "").str[:6])
    frame = codes.merge(device, on="PrimaryDI").rename(columns={"productCode": "code"})
    return frame.groupby(["firm", "code", "m"]).size().rename("products").reset_index()


def load_events(kind: str) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted((RAW / "events").glob(f"*.{kind}.parquet"))])


def month_index(month: pd.Series) -> pd.Series:
    return (month.str[:4].astype(int) - START.year) * 12 + month.str[4:].astype(int) - 1


def load_makers() -> pd.Series:
    """Company name for each manufacturer registration number, taken from the reports themselves."""
    names = load_events("names")
    names["maker"] = names.maker.str.lstrip("0")
    names = names[(names.maker != "") & (names.name != "")]
    names["firm"] = names.name.map({n: firm_key(n) for n in names.name.unique()})
    totals = names[names.firm != ""].groupby(["maker", "firm"], as_index=False).reports.sum()
    return totals.sort_values("reports").drop_duplicates("maker", keep="last").set_index("maker").firm


def visible_months(t: pd.Timestamp) -> int:
    """Months of reports, counted from START, that the public files would hold at the end of month t."""
    return (t.year - START.year) * 12 + t.month - REPORT_LAG


def growth(new: pd.Series, old: pd.Series, ratio: float) -> pd.Series:
    """Log change against the subject's own earlier pace, damped so that tiny counts stay near zero."""
    return np.log((new + 1) / (old * ratio + 1))


class Builder:
    def __init__(self) -> None:
        self.codes, self.clearances, self.makers = load_codes(), load_clearances(), load_makers()
        self.products, self.recalls = load_products(), load_recalls()
        # A recall is tied to a company by name, and by registration number when the two names differ.
        by_name = self.recalls.assign(firm=self.recalls.firm_name.map(firm_key))
        by_number = self.recalls.assign(firm=self.recalls.fei.map(self.makers)).dropna(subset=["firm"])
        self.firm_recalls = pd.concat([by_name, by_number]).drop_duplicates(["code", "event", "firm"])
        self.counts = self._tag(load_events("counts")).groupby(["firm", "code", "m"], as_index=False)[SUMS].sum()
        problems = self._tag(load_events("problems").query("side == 'device'"))
        self.problems = problems.groupby(["code", "problem", "m"], as_index=False).reports.sum()
        for name, pattern in THEMES.items():
            terms = pd.Series(self.problems.problem.unique())
            self.problems[name] = self.problems.reports * self.problems.problem.isin(
                terms[terms.str.contains(pattern, case=False)])

    def _tag(self, frame: pd.DataFrame) -> pd.DataFrame:
        firm = frame.maker.str.lstrip("0").map(self.makers).fillna(NO_MAKER)
        frame = frame.assign(m=month_index(frame.month), firm=firm)
        return frame[frame.m >= 0]

    def snapshot(self, date: str | pd.Timestamp) -> pd.DataFrame:
        t = pd.Timestamp(date)
        last = visible_months(t)
        seen = self.counts[self.counts.m < last]
        rows = self._volume(seen, last).reset_index()
        rows.insert(0, "snapshot", t)
        for step in (self._problems, self._products, self._clearances):
            rows = step(rows, last, t)
        rows = self._history(rows, t)
        rows = self._firms(rows, seen[seen.m >= last - 36], last, t)
        info = self.codes.reindex(rows.code)
        for column in ("device_class", "implant", "life_support", "exempt"):
            rows[column] = info[column].to_numpy()
        return label_rows(rows, self.recalls, t)

    def context(self, since: pd.Timestamp) -> dict:
        """Names, the companies behind recent reports, and Class I recalls after a date. For display only."""
        makers = {}
        for t in [s for s in SNAPSHOTS if s >= since]:
            last = visible_months(t)
            year = self.counts[(self.counts.m < last) & (self.counts.m >= last - 12) & (self.counts.firm != NO_MAKER)]
            total = year.groupby(["code", "firm"]).reports.sum().sort_values(ascending=False).reset_index()
            makers[str(t.date())] = {code: [[f, int(n)] for f, n in zip(g.firm[:3], g.reports[:3])]
                                     for code, g in total.groupby("code")}
        severe = self.recalls[self.recalls.class1_known.notna() & (self.recalls.start > since)].sort_values("start")
        used = set(self.counts.code)
        return {
            "names": {c: n for c, n in self.codes.name.items() if c in used},
            "makers": makers,
            "class1": [[r.code, str(r.start.date()), str(r.class1_known.date()), r.firm_name, (r.reason or "")[:240]]
                       for r in severe.itertuples()],
        }

    def _volume(self, seen: pd.DataFrame, last: int) -> pd.DataFrame:
        w = {n: seen[seen.m >= last - n].groupby("code")[SUMS].sum() for n in (3, 12, 36)}
        year, index = w[12], w[12].index
        w = {n: v.reindex(index, fill_value=0) for n, v in w.items()}
        before = w[36] - year
        out = pd.DataFrame({f"reports_{n}m": w[n].reports for n in w})
        for field in SUMS[2:]:
            out[f"{field}_12m"] = year[field]
            out[f"{field}_share"] = year[field] / year.reports
        out["death_36m"] = w[36].death
        out["death_share_change"] = out.death_share - (before.death + 0.1) / (before.reports + 5)
        out["injury_share_change"] = out.injury_share - (before.injury + 1) / (before.reports + 5)
        out["events_per_report"] = year.events / year.reports
        out["rise_12m"] = growth(year.reports, before.reports, 1 / 2)
        out["rise_3m"] = growth(w[3].reports, year.reports - w[3].reports, 1 / 3)
        out["death_rise"] = growth(year.death, before.death, 1 / 2)
        out["harm_rise"] = growth(year.death + year.injury, before.death + before.injury, 1 / 2)
        quarters = seen[seen.m >= last - 36]
        table = (quarters.assign(q=(last - 1 - quarters.m) // 3).pivot_table(
            index="code", columns="q", values="reports", aggfunc="sum", fill_value=0)
            .reindex(index=index, columns=range(12), fill_value=0))
        base = table[range(4, 12)]
        out["peak_z"] = (table[range(4)].max(axis=1) - base.mean(axis=1)) / np.sqrt(
            base.std(axis=1) ** 2 + base.mean(axis=1) + 1)
        out["active_quarters"] = (table > 0).sum(axis=1)
        out["months_since_first_report"] = last - seen.groupby("code").m.min().reindex(index)
        return out

    def _problems(self, rows: pd.DataFrame, last: int, t: pd.Timestamp) -> pd.DataFrame:
        k, themes = self.problems, list(THEMES)
        year = k[(k.m >= last - 12) & (k.m < last)]
        before = k[(k.m >= last - 36) & (k.m < last - 12)]
        now = year.groupby("code")[themes].sum().reindex(rows.code, fill_value=0).reset_index(drop=True)
        old = before.groupby("code")[themes].sum().reindex(rows.code, fill_value=0).reset_index(drop=True)
        for theme in themes:
            rows[f"{theme}_share"] = now[theme] / rows.reports_12m
            rows[f"{theme}_rise"] = growth(now[theme], old[theme], 1 / 2)
        kinds = year.groupby(["code", "problem"], as_index=False).reports.sum()
        kinds = kinds.merge(before[["code", "problem"]].drop_duplicates().assign(old=1), how="left")
        g = kinds.groupby("code")
        rows["problem_kinds"] = rows.code.map(g.size()).fillna(0)
        rows["new_problem_kinds"] = rows.code.map(kinds[kinds.old.isna()].groupby("code").size()).fillna(0)
        rows["top_problem_share"] = rows.code.map(g.reports.max()).fillna(0) / rows.reports_12m
        return rows

    def _products(self, rows: pd.DataFrame, last: int, t: pd.Timestamp) -> pd.DataFrame:
        seen = self.products[self.products.m < last]
        # The device ID database filled up from 2014 on, so ranks compare across years and raw counts do not.
        for name, part in (("products", seen), ("products_new", seen[seen.m >= last - 12])):
            rows[f"{name}_rank"] = rows.code.map(part.groupby("code").products.sum()).fillna(0).rank(pct=True)
        rows["product_firms_rank"] = rows.code.map(seen.groupby("code").firm.nunique()).fillna(0).rank(pct=True)
        return rows

    def _clearances(self, rows: pd.DataFrame, last: int, t: pd.Timestamp) -> pd.DataFrame:
        past = self.clearances[self.clearances.date <= t]
        for years in (1, 3, 10):
            part = past[past.date > t - pd.DateOffset(years=years)]
            rows[f"clearances_{years}y"] = rows.code.map(part.code.value_counts()).fillna(0)
        rows["cleared_firms_10y"] = rows.code.map(part.groupby("code").firm.nunique()).fillna(0)
        dates = past.groupby("code").date
        for name, series in (("first", dates.min()), ("last", dates.max())):
            rows[f"years_since_{name}_clearance"] = (t - rows.code.map(series)).dt.days / 365.25
        return rows

    def _history(self, rows: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
        for name, column in (("recalls", "known"), ("class1", "class1_known")):
            known = self.recalls[self.recalls[column] <= t]
            for label, years in (("1y", 1), ("3y", RECENT_YEARS), ("ever", 99)):
                part = known[known.start > t - pd.DateOffset(years=years)]
                rows[f"{name}_{label}"] = rows.code.map(part.groupby("code").event.nunique()).fillna(0)
            rows[f"years_since_{name}"] = (t - rows.code.map(known.groupby("code").start.max())).dt.days / 365.25
            near = known[known.start > t - pd.DateOffset(years=RECENT_YEARS)]
            # Sister device types: the same regulation number, or the same FDA specialty panel.
            regulation = rows.code.map(self.codes.regulation).replace("", np.nan)
            total = near.groupby(near.code.map(self.codes.regulation)).event.nunique()
            rows[f"sister_{name}_3y"] = (regulation.map(total).fillna(0) - rows[f"{name}_3y"]).clip(lower=0)
            rows[f"panel_{name}_rate"] = rows.groupby(rows.code.map(self.codes.panel))[f"{name}_3y"].transform(
                lambda s: (s > 0).mean())
        return rows

    def _firms(self, rows: pd.DataFrame, seen: pd.DataFrame, last: int, t: pd.Timestamp) -> pd.DataFrame:
        """Describe the companies behind the reports: how many, how concentrated, how often recalled."""
        year = seen[seen.m >= last - 12].groupby(["code", "firm"], as_index=False).reports.sum()
        before = seen[seen.m < last - 12][["code", "firm"]].drop_duplicates().assign(old=1)
        year = year.merge(before, how="left")
        year["share"] = year.reports / year.groupby("code").reports.transform("sum")
        types = year.groupby("firm").code.nunique()
        cleared = self.clearances[(self.clearances.date <= t)
                                  & (self.clearances.date > t - pd.DateOffset(years=10))]
        cleared = cleared[["code", "firm"]].drop_duplicates()
        for name, column in (("recalls", "known"), ("class1", "class1_known")):
            past = self.firm_recalls[self.firm_recalls[column] <= t]
            near = past[past.start > t - pd.DateOffset(years=RECENT_YEARS)]
            events = near.groupby("firm").event.nunique()
            for part, prefix in ((year, "maker"), (cleared, "cleared")):
                part[name] = part.firm.map(events).fillna(0)
                width = types if prefix == "maker" else cleared.groupby("firm").code.nunique()
                part[f"{name}_rate"] = part[name] / part.firm.map(width)
                g = part.groupby("code")
                rows[f"{prefix}_{name}_max"] = rows.code.map(g[name].max()).fillna(0)
                rows[f"{prefix}_{name}_rate_sum"] = rows.code.map(g[f"{name}_rate"].sum()).fillna(0)
            weighted = (year.share * np.log1p(year[name])).groupby(year.code).sum()
            rows[f"maker_{name}_weighted"] = rows.code.map(weighted).fillna(0)
            rows[f"linked_{name}_3y"] = linked_recalls(rows.code, past, near)
        g = year.groupby("code")
        rows["makers_12m"] = rows.code.map(g.size()).fillna(0)
        rows["new_makers"] = rows.code.map(g.old.apply(lambda s: s.isna().sum())).fillna(0)
        rows["top_maker_share"] = rows.code.map(g.share.max())
        return rows


def linked_recalls(codes: pd.Series, past: pd.DataFrame, near: pd.DataFrame) -> np.ndarray:
    """Recent recalls of other device types, weighted by how often the same companies recalled both types."""
    index, firms = pd.Index(sorted(set(codes) | set(past.code))), pd.Index(sorted(set(past.firm)))
    ever = np.zeros((len(firms), len(index)), dtype=np.float32)
    ever[firms.get_indexer(past.firm), index.get_indexer(past.code)] = 1
    both = ever.T @ ever
    size = np.diag(both).copy()
    np.fill_diagonal(both, 0)
    recent = np.log1p(near.groupby("code").event.nunique().reindex(index).fillna(0).to_numpy())
    return (both / (size[None, :] + 5) @ recent)[index.get_indexer(codes)]


def label_rows(rows: pd.DataFrame, recalls: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Mark device types with a Class I recall that starts in the 12 months after the snapshot."""
    window = recalls[(recalls.start > snapshot) & (recalls.start <= snapshot + pd.DateOffset(years=1))]
    severe = window.dropna(subset=["class1_known"]).groupby("code").class1_known.min()
    rows["label"] = rows.code.isin(severe.index).astype(int)
    # When each label was first public. Training for a snapshot uses only labels public by that date.
    rows["label_known"] = rows.code.map(severe)
    posted = window.groupby("code").known.min()
    rows["label_any"] = rows.code.isin(posted.index).astype(int)
    rows["any_known"] = rows.code.map(posted)
    return rows


def main() -> None:
    builder = Builder()
    table = pd.concat([builder.snapshot(date) for date in SNAPSHOTS], ignore_index=True)
    floats = table.select_dtypes("float64").columns
    table[floats] = table[floats].astype("float32").round(4)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(TABLE, index=False, compression="zstd")
    CONTEXT.write_text(json.dumps(builder.context(pd.Timestamp("2024-12-31")), indent=0) + "\n")
    print(table.shape, TABLE.stat().st_size, CONTEXT.stat().st_size)


if __name__ == "__main__":
    main()
