"""Train on the past, rank device types, and score the ranking against what happened next.

python model.py          final test (2025 and 2026 outcomes), forecast, site/results.json
python model.py --dev    the development years (outcomes 2017 to 2024) used for every choice
python model.py --early  a later check on older years (outcomes 2014 to 2016), planned in PLAN.md before scoring
"""

from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# NumPy on Apple chips raises false overflow warnings here. Real ones would fail the NaN check in main().
warnings.filterwarnings("ignore", message=".* encountered in matmul", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "data" / "processed" / "features.parquet"
CONTEXT = ROOT / "data" / "processed" / "context.json"
RESULTS = ROOT / "site" / "results.json"
FIRST_LABEL_END = pd.Timestamp("2012-12-31")  # FDA enforcement reports, which carry the class, start in 2012
EARLY = list(pd.date_range("2013-12-31", "2015-12-31", freq="QE"))
DEV = [pd.Timestamp(f"{y}-12-31") for y in range(2016, 2024)]
FINAL = list(pd.date_range("2024-12-31", "2025-12-31", freq="QE"))
FORECAST = pd.Timestamp("2026-12-31")
TOP = 100
NOT_FEATURES = ["snapshot", "code", "label", "label_known", "label_any", "any_known", "end"]

# The method this repo shipped before: seven features and one set of trees, with the nearest settings scikit-learn has.
OLD = ["reports_12m", "injury_share", "death_share", "rise_3m", "makers_12m", "recalls_1y", "years_since_recalls"]
OLD_TREES = dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=10, max_features=0.1)
HISTORY = ["recalls_1y", "recalls_3y", "recalls_ever", "years_since_recalls",
           "class1_1y", "class1_3y", "class1_ever", "years_since_class1"]
FOUR = ["reports_12m", "death_12m", "recalls_3y", "class1_ever"]
NO_REPORT_PREFIX = ("recalls_", "class1_", "years_since_", "sister_", "panel_", "cleared_", "clearances_", "linked_",
                    "product", "device_class", "implant", "life_support", "exempt")
TREES = dict(learning_rate=0.02, max_iter=400, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=100,
             max_features=0.3)
HISTORY_TREES = {**TREES, "max_iter": 300, "min_samples_leaf": 30, "l2_regularization": 5, "max_features": 0.1}
METHODS = {
    "model": "RecallRadar",
    "no_reports": "Same model without incident reports",
    "four_numbers": "Four numbers: reports, deaths, recalls, past Class I",
    "past_class1": "Past Class I count, then recent recalls, then reports",
    "history": "Recall history alone",
    "old": "Old RecallRadar (7 features)",
    "deaths": "Death reports",
    "reports": "Report count",
}


def load_table() -> pd.DataFrame:
    table = pd.read_parquet(TABLE)
    table["end"] = table.snapshot + pd.DateOffset(years=1)
    return table


def split(table: pd.DataFrame, snapshot: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on windows that closed by the snapshot, with only the labels that were public by then."""
    train = table[(table.end <= snapshot) & (table.end > FIRST_LABEL_END)].copy()
    train["y"] = (train.label.eq(1) & (train.label_known <= snapshot)).astype(int)
    train["y_any"] = (train.label_any.eq(1) & (train.any_known <= snapshot)).astype(int)
    if (train.snapshot >= snapshot).any():
        raise AssertionError("a training row starts on or after the test snapshot")
    return train, table[table.snapshot == snapshot].reset_index(drop=True)


def squash(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.astype(float).fillna(0)
    return np.sign(frame) * np.log1p(frame.abs())


def logistic(x: pd.DataFrame, y: pd.Series, c: float = 0.003):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)).fit(squash(x), y)


def boost(x: pd.DataFrame, y: pd.Series, z: pd.DataFrame, settings: dict) -> np.ndarray:
    """Mean chance over three seeds. The seed picks which features each split may look at."""
    x, z = x.astype("float32"), z.astype("float32")
    return np.mean([HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **settings).fit(x, y)
                    .predict_proba(z)[:, 1] for seed in range(3)], axis=0)


def odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ensemble(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, object]:
    """Average the log odds of three small models. Class I recalls are rare, so each is kept heavily damped."""
    x, z = train[columns], test[columns]
    direct = logistic(x, train.y)
    # Second view: chance of any recall, times the chance that a recall is Class I. It learns from far more recalls.
    recalled = train[train.y_any == 1]
    any_recall, severe = logistic(x, train.y_any), logistic(recalled[columns], recalled.y)
    trees = boost(x, train.y, z, TREES)
    prob = lambda model: model.predict_proba(squash(z))[:, 1]
    return (odds(prob(direct)) + odds(prob(any_recall) * prob(severe)) + odds(trees)) / 3, direct


@threadpool_limits.wrap(limits=1)  # sums over several threads differ in the last digits from run to run
def score_all(table: pd.DataFrame, snapshot: pd.Timestamp) -> tuple[pd.DataFrame, object, list[str]]:
    train, test = split(table, snapshot)
    columns = [c for c in table.columns if c not in NOT_FEATURES]
    no_reports = [c for c in columns if c.startswith(NO_REPORT_PREFIX)]
    out = test[["snapshot", "code", "label", "class1_3y"]].copy()
    out["model"], direct = ensemble(train, test, columns)
    out["no_reports"], _ = ensemble(train, test, no_reports)
    out["four_numbers"] = logistic(train[FOUR], train.y, 0.1).predict_proba(squash(test[FOUR]))[:, 1]
    out["past_class1"] = test.class1_ever + test.recalls_3y / 1e3 + test.reports_12m / 1e10
    out["history"] = boost(train[HISTORY], train.y, test[HISTORY], HISTORY_TREES)
    out["old"] = boost(train[OLD], train.y, test[OLD], OLD_TREES)
    out["deaths"] = test.death_12m + test.reports_12m / 1e8
    out["reports"] = test.reports_12m
    return out, direct, columns


def score_each(table: pd.DataFrame, snapshots: list[pd.Timestamp], workers: int) -> list[tuple]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(partial(score_all, table), snapshots))


def average_precision(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(-s, kind="stable")
    y, w = y[order], w[order]
    hits = np.cumsum(y * w)
    if not hits[-1]:
        return np.nan  # a resample can miss every positive in one snapshot
    return float((hits / np.maximum(np.cumsum(w), 1) * y * w).sum() / hits[-1])


def caught(y: np.ndarray, s: np.ndarray, w: np.ndarray, top: int = TOP) -> float:
    """Share of the Class I device types that sit in the first `top` places of the list."""
    order = np.argsort(-s, kind="stable")
    y, w = y[order], w[order]
    before = np.cumsum(w) - w
    if not (y * w).sum():
        return np.nan
    return float((np.clip(top - before, 0, w) * y).sum() / (y * w).sum())


def evaluate(scores: pd.DataFrame, draws: int = 2000) -> dict:
    """Mean over snapshots, with paired intervals that resample whole device types across all snapshots."""
    y, codes = scores.label.to_numpy(float), pd.factorize(scores.code)[0]
    groups = [np.flatnonzero(scores.snapshot == t) for t in scores.snapshot.unique()]
    values = {m: scores[m].to_numpy(float) for m in METHODS}
    rng = np.random.default_rng(7)

    def measure(w: np.ndarray) -> dict:
        return {m: [np.nanmean([f(y[g], v[g], w[g]) for g in groups]) for f in (average_precision, caught)]
                for m, v in values.items()}

    point = measure(np.ones(len(y)))
    n = codes.max() + 1
    samples = [measure(np.bincount(rng.integers(n, size=n), minlength=n)[codes].astype(float)) for _ in range(draws)]
    result = {}
    for m in METHODS:
        row = {}
        for i, name in enumerate(("average_precision", "caught_top_100")):
            row[name] = round(point[m][i], 4)
            if m != "model":
                gain = [s["model"][i] - s[m][i] for s in samples]
                row[f"{name}_gain"] = round(point["model"][i] - point[m][i], 4)
                row[f"{name}_gain_ci95"] = np.percentile(gain, [2.5, 97.5]).round(4).tolist()
            else:
                row[f"{name}_ci95"] = np.percentile([s[m][i] for s in samples], [2.5, 97.5]).round(4).tolist()
        result[m] = row
    return result


PHRASES = [  # first match wins
    ("maker_", "makers with many recent recalls"), ("cleared_", "makers with many recent recalls"),
    ("linked", "recalls in related devices"), ("sister", "recalls in related devices"),
    ("panel", "a specialty with many recalls"), ("class1", "past Class I recalls"), ("recalls", "past recalls"),
    ("death", "deaths in the reports"), ("harm_rise", "injuries and deaths rising"),
    ("injury", "injuries in the reports"), ("leak_flow", "leak, flow or pump problems"),
    ("power", "battery or power problems"), ("heat_shock", "heat, burn or shock problems"),
    ("software", "software, alarm or signal problems"), ("breakage", "breakage problems"),
    ("wrong_reading", "wrong readings"), ("contamination", "contamination or label problems"),
    ("problem_kinds", "many kinds of problem"), ("facility", "reports sent by hospitals"),
    ("voluntary", "reports sent by patients and staff"), ("clearance", "many cleared products"),
    ("product", "many products on the market"), ("life_support", "life-support use"),
    ("implant", "implanted in the body"), ("reports", "many reports"), ("malfunction", "many malfunctions"),
    ("rise", "reports rising"), ("peak", "a report spike"),
]


def reasons(direct, columns: list[str], rows: pd.DataFrame, count: int = 3) -> list[list[str]]:
    """What sets each row apart from the rest of its list, from the logistic part of the model."""
    push = direct[0].transform(squash(rows[columns])) * direct[1].coef_[0]
    phrase = [next((text for key, text in PHRASES if key in c), "") for c in columns]
    total = pd.DataFrame(push - push.mean(axis=0)).T.groupby(phrase).sum().drop(index="", errors="ignore")
    return [list(total[i][total[i] > 0].nlargest(count).index) for i in total]


def top_list(table: pd.DataFrame, scores: pd.DataFrame, direct, columns: list[str], context: dict) -> list[dict]:
    t = scores.snapshot.iloc[0]
    codes = scores.nlargest(TOP, "model").code
    rows = table[table.snapshot == t].set_index("code").loc[codes]
    severe = pd.DataFrame(context["class1"], columns=["code", "start", "public", "firm", "reason"])
    severe = severe[(severe.start > str(t.date())) & (severe.start <= str((t + pd.DateOffset(years=1)).date()))]
    out = []
    for (code, row), why in zip(rows.iterrows(), reasons(direct, columns, rows)):
        found = severe[severe.code == code]
        out.append({
            "code": code, "name": context["names"].get(code, code), "reports": int(row.reports_12m),
            "deaths": int(row.death_12m), "makers": [m for m, _ in context["makers"][str(t.date())].get(code, [])],
            "why": why, "recall": None if found.empty else {
                "start": found.start.iloc[0], "firm": found.firm.iloc[0], "reason": found.reason.iloc[0][:180]},
        })
    return out


def both_lists(table: pd.DataFrame, scores: pd.DataFrame, direct, columns: list[str], context: dict) -> dict:
    return {"all": top_list(table, scores, direct, columns, context),
            "fresh": top_list(table, scores[scores.class1_3y == 0], direct, columns, context)}


def show(result: dict) -> None:
    for m, row in result.items():
        print(f"{METHODS[m]:55s} AP {row['average_precision']:.3f}  caught in top {TOP} {row['caught_top_100']:.3f}",
              *(f"{k}={v}" for k, v in row.items() if "gain" in k))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    table = load_table()
    if args.dev or args.early:
        table = table[table.end <= "2024-12-31"]  # nothing from the final test years can be read here
        scores = pd.concat([scored[0] for scored in score_each(table, EARLY if args.early else DEV, args.workers)])
        draws = 2000 if args.early else 500
        show(evaluate(scores, draws))
        print("No Class I recall in the last 3 years:")
        show(evaluate(scores[scores.class1_3y == 0], draws))
        return
    context = json.loads(CONTEXT.read_text())
    parts, lists = [], {}
    *final, (forecast, direct_2027, _) = score_each(table, [*FINAL, FORECAST], args.workers)
    for t, (scores, direct, columns) in zip(FINAL, final):
        parts.append(scores)
        lists[str(t.date())] = both_lists(table, scores, direct, columns, context)
    scores = pd.concat(parts, ignore_index=True)
    fresh = scores[scores.class1_3y == 0]
    result = {
        "question": "Which device types will have a Class I recall start in the next 12 months?",
        "test": {
            "snapshots": [str(t.date()) for t in FINAL], "rows": len(scores), "codes": int(scores.code.nunique()),
            "positive_rows": int(scores.label.sum()), "positive_codes": int(scores[scores.label == 1].code.nunique()),
            "types_per_snapshot": round(len(scores) / len(FINAL)), "features": len(columns),
            "fresh_rows": len(fresh), "fresh_positive_rows": int(fresh.label.sum()),
        },
        "methods": METHODS, "all": evaluate(scores), "fresh": evaluate(fresh),
        "by_snapshot": [{
            "snapshot": str(t.date()), "positives": int(g.label.sum()), "types": len(g),
            "hits": {m: int(g.nlargest(TOP, m).label.sum()) for m in METHODS},
            "fresh_positives": int(g[g.class1_3y == 0].label.sum()),
            "fresh_hits": {m: int(g[g.class1_3y == 0].nlargest(TOP, m).label.sum()) for m in METHODS},
        } for t, g in scores.groupby("snapshot")],
        "lists": lists,
        "forecast": {"snapshot": str(FORECAST.date()), "until": "2027-12-31",
                     "list": both_lists(table, forecast, direct_2027, columns, context)},
    }
    show(result["all"])
    print("No Class I recall in the last 3 years:")
    show(result["fresh"])
    RESULTS.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    scores.to_csv(ROOT / "data" / "processed" / "test_scores.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})  # no timestamp, so a rerun leaves Git clean


if __name__ == "__main__":
    main()
