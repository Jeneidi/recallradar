import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests
from sklearn.metrics import average_precision_score

import pipeline


def test_device_class_scope():
    for path in ("README.md", "site/index.html"):
        text = (pipeline.ROOT / path).read_text().lower()
        assert "device class" in text and "recall severity" in text
        assert "serious recall" not in text


def test_history_cutoff(monkeypatch):
    def record(start, posted, event):
        return dict(product_code="ABC", event_date_initiated=start,
                    event_date_posted=posted, res_event_number=event)

    recalls = [
        record("2020-03-31", "2020-04-01", 1),  # just outside the year
        record("2020-04-01", "2020-04-02", 2),
        record("2020-04-01", "2020-04-02", 2),  # another product, same event
        record("2021-03-31", "2021-04-01", 3),  # still unpublished
        record("2021-04-01", "2023-01-01", 4),  # unknown at training cutoff
    ]
    period = next(p for p in pipeline.quarter_rows() if p["quarter"] == "2021 Q1")
    monkeypatch.setattr(pipeline, "quarter_rows", lambda: [period])
    monkeypatch.setattr(pipeline, "TOP_CODES_PER_QUARTER", 1)
    monkeypatch.setattr(pipeline, "distribution", lambda *args: {"ABC": 10})
    monkeypatch.setattr(pipeline, "manufacturer_count", lambda args: ("2021 Q1", "ABC", 1))
    monkeypatch.setattr(pipeline, "fetch_recall_records", lambda refresh: recalls)
    row = pipeline.build_features().iloc[0]
    assert (row.prior_recall_count, row.last_recall_date, row.label) == (1, "2020-04-01", 0)
    recalls[-1]["event_date_posted"] = "2022-12-31"
    assert pipeline.build_features().iloc[0].label == 1
    recalls[-1]["event_date_initiated"] = "2022-03-31"
    assert pipeline.build_features().iloc[0].label == 1
    recalls[-1]["event_date_initiated"] = "2022-04-01"
    assert pipeline.build_features().iloc[0].label == 0


def test_missing_counts(monkeypatch):
    periods = pipeline.quarter_rows()[:3]
    counts = {"2015 Q1": {"ABC": 9}, "2015 Q2": {"XYZ": 7}, "2015 Q3": {"ABC": 12}}
    monkeypatch.setattr(pipeline, "quarter_rows", lambda: periods)
    monkeypatch.setattr(pipeline, "distribution",
                        lambda p, event, refresh: {"XYZ": 1} if event else counts[p["quarter"]])
    monkeypatch.setattr(pipeline, "manufacturer_count", lambda args: (args[0]["quarter"], args[1], 1))
    monkeypatch.setattr(pipeline, "fetch_recall_records", lambda refresh: [])
    frame = pipeline.build_features()
    assert frame.report_growth.isna().all()
    assert pd.isna(frame.iloc[0].death_share) and pd.isna(frame.iloc[0].injury_share)
    assert frame.iloc[1].death_share == 1 / 7


def test_matched_inputs():
    frame = pd.read_csv(pipeline.PROCESSED / "features.csv")
    with patch("pipeline.lgb.train") as fit, patch("pipeline.paired_interval"):
        fit.return_value.predict.side_effect = [np.zeros(400), np.zeros(400), np.zeros((400, 8))]
        pipeline.run_model(frame)
    history, full = fit.call_args_list
    assert history.args[0] == full.args[0] and history.kwargs == full.kwargs
    history_data, full_data = history.args[1], full.args[1]
    columns = ["prior_recall_count", "time_since_last_recall_days"]
    pd.testing.assert_frame_equal(history_data.data, full_data.data[columns])
    assert list(full_data.data) == ["report_count", "injury_share", "death_share", "report_growth",
                                    "manufacturer_count", *columns]
    expected = frame.loc[frame.label_window_end < "2023-01-01", "label"]
    pd.testing.assert_series_equal(full_data.label, expected)
    pd.testing.assert_series_equal(history_data.label, expected)


def test_http_error(monkeypatch):
    response = requests.Response()
    response.status_code = 404
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)
    monkeypatch.setattr(pipeline, "CACHE", pipeline.ROOT)
    with pytest.raises(requests.HTTPError):
        pipeline.fetch_json(pipeline.RECALL_URL, {}, refresh=True)


def test_incomplete_page(monkeypatch):
    page = {"meta": {"results": {"total": 2}}, "results": [{"cfres_id": "1"}]}
    monkeypatch.setattr(pipeline, "fetch_json", lambda *args: page)
    with pytest.raises(ValueError, match="incomplete"):
        pipeline.fetch_recall_records(False)


def test_saved_comparison():
    results = json.loads((pipeline.SITE / "results.json").read_text())
    frame = pd.read_csv(pipeline.PROCESSED / "features.csv")
    test = frame[frame.quarter_start >= "2023-01-01"].reset_index(drop=True)
    scores = pd.DataFrame(results["predictions"])
    fields = ["quarter", "code", "label", "prior_recall_count", "report_count"]
    pd.testing.assert_frame_equal(scores[fields], test[fields])
    assert results["metrics"]["model_minus_history_ci_95"] == pipeline.paired_interval(scores)
    assert len(results["backtest"]) == test.quarter.nunique()
    assert set(results["demo_quarters"]) == set(test.quarter)
    for name, values in (("model", scores.model), ("history", scores.history),
                         ("prior_recall", test.prior_recall_count), ("volume", test.report_count)):
        ap = average_precision_score(test.label, values)
        assert results["metrics"]["average_precision"][name] == round(ap, 6)
        assert results["metrics"]["hits_at_50"][name] == test.label.loc[values.nlargest(50).index].sum()
    for row in results["backtest"]:
        q = test[test.quarter == row["quarter"]]
        picks = results["demo_quarters"][row["quarter"]]
        top = scores.loc[q.index].nlargest(10, "model")
        assert [item["code"] for item in picks] == list(top.code)
        for item, index in zip(picks, top.index):
            assert item["score"] == round(scores.model[index], 6)
            assert item["label"] == test.label[index]
            assert item["report_count"] == test.report_count[index]
            death = test.death_share[index]
            assert item["death_share"] == (None if pd.isna(death) else round(death, 6))
        assert row["model_precision_at_10"] == top.label.mean()
        assert row["volume_precision_at_10"] == q.nlargest(10, "report_count").label.mean()


def test_incomplete_table():
    frame = pd.read_csv(pipeline.PROCESSED / "features.csv")
    with patch("pipeline.lgb.train", side_effect=AssertionError("incomplete data reached training")):
        with pytest.raises(ValueError, match="incomplete"):
            pipeline.run_model(frame.iloc[:-1])


def test_published_scores():
    results = json.loads((pipeline.SITE / "results.json").read_text())
    readme = (pipeline.ROOT / "README.md").read_text()
    site = (pipeline.SITE / "index.html").read_text()
    for name, score in results["metrics"]["average_precision"].items():
        hits = results["metrics"]["hits_at_50"][name]
        assert f"| {score:.6f} | {hits} |" in readme
        assert f"<td>{score:.3f}</td><td>{hits} of 50</td>" in site
    for bound in results["metrics"]["model_minus_history_ci_95"]:
        assert f"{bound:.6f}" in readme and f"{bound:.6f}" in site
