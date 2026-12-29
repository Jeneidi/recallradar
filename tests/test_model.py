import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

import model


@pytest.fixture(scope="module")
def results():
    return json.loads(model.RESULTS.read_text())


@pytest.fixture(scope="module")
def scores():
    frame = pd.read_csv(model.ROOT / "data" / "processed" / "test_scores.csv.gz", keep_default_na=False)
    return frame.assign(snapshot=pd.to_datetime(frame.snapshot))


def test_training_uses_closed_windows_and_public_labels():
    table = model.load_table()
    train, test = model.split(table, model.FINAL[0])
    assert (train.end <= model.FINAL[0]).all() and (test.snapshot == model.FINAL[0]).all()
    for y, label, known in (("y", "label", "label_known"), ("y_any", "label_any", "any_known")):
        late = train[label].eq(1) & (train[known] > model.FINAL[0])
        assert late.any() and not train[y][late].any()
        assert (train[y][~late] == train[label][~late]).all()


def test_recalls_posted_after_the_snapshot_cannot_change_a_score(monkeypatch):
    # Fewer trees keep this quick. The labels and the path they take are the same as in the full model.
    for settings in (model.TREES, model.HISTORY_TREES, model.OLD_TREES):
        monkeypatch.setitem(settings, "max_iter", 40)
    table, t = model.load_table(), model.FINAL[0]
    edited = table.copy()
    for label, known in (("label", "label_known"), ("label_any", "any_known")):
        late = edited[known] > t
        assert late.any()
        edited.loc[late, label], edited.loc[late, known] = 0, pd.NaT
    before, after = (model.score_all(x, t)[0].drop(columns="label") for x in (table, edited))
    pd.testing.assert_frame_equal(before, after)


def test_measures():
    y, s = np.array([0, 1, 1, 0, 1.0]), np.array([0.9, 0.8, 0.4, 0.3, 0.2])
    assert np.isclose(model.average_precision(y, s, np.ones(5)), average_precision_score(y, s))
    assert np.isclose(model.caught(y, s, np.ones(5), 2), 1 / 3)
    # Weight 2 on a row means the same as listing it twice.
    assert np.isclose(model.average_precision(y, s, np.array([1, 2, 1, 1, 1.0])),
                      average_precision_score([0, 1, 1, 1, 0, 1], [0.9, 0.8, 0.8, 0.4, 0.3, 0.2]), atol=0.05)


def test_saved_scores_match_saved_results(results, scores):
    labels = model.load_table().set_index(["snapshot", "code"]).label
    assert (labels.loc[pd.MultiIndex.from_frame(scores[["snapshot", "code"]])].to_numpy() == scores.label).all()
    for name, part in (("all", scores), ("fresh", scores[scores.class1_3y == 0])):
        for method in model.METHODS:
            groups = [g for _, g in part.groupby("snapshot")]
            ap = np.mean([average_precision_score(g.label, g[method]) for g in groups])
            assert abs(ap - results[name][method]["average_precision"]) < 0.003  # ties are broken by row order


def test_lists_match_scores(results, scores):
    for row in results["by_snapshot"]:
        group = scores[scores.snapshot == row["snapshot"]]
        picks = results["lists"][row["snapshot"]]
        assert [p["code"] for p in picks["all"]] == list(group.nlargest(model.TOP, "model").code)
        assert sum(p["recall"] is not None for p in picks["all"]) == row["hits"]["model"]
        assert sum(p["recall"] is not None for p in picks["fresh"]) == row["fresh_hits"]["model"]


def test_published_numbers(results):
    readme = (model.ROOT / "README.md").read_text()
    site = (model.ROOT / "site" / "index.html").read_text()
    for name in ("all", "fresh"):
        for method in ("model", "history", "old", "reports", "four_numbers", "no_reports", "past_class1", "deaths"):
            row = results[name][method]
            cell = f"{row['average_precision']:.3f} | {row['caught_top_100']:.0%}"
            assert cell in readme, (name, method, cell)
            if method != "model":
                kind = "caught_top_100" if name == "fresh" else "average_precision"
                low, high = row[f"{kind}_gain_ci95"]
                interval = f"({low * 100:+.0f} to {high * 100:+.0f})" if name == "fresh" else f"({low:+.3f} to {high:+.3f})"
                assert interval in readme, (name, method, interval)
    for method in ("model", "history", "old", "reports", "four_numbers", "no_reports"):
        assert f"{results['fresh'][method]['caught_top_100']:.0%}" in site
        assert f"{results['all'][method]['average_precision']:.3f}" in site
    for text in (readme, site):
        assert "\u2014" not in text and "not proven" in text
