"""Build RecallRadar from the two verified openFDA endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score

from recallradar import FEATURE_COLUMNS, assert_no_future_leakage, precision_at_k, prior_recall_features


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache"
PROCESSED = ROOT / "data" / "processed"
SITE = ROOT / "site"
EVENT_URL = "https://api.fda.gov/device/event.json"
RECALL_URL = "https://api.fda.gov/device/recall.json"
HEADERS = {"User-Agent": "RecallRadar/1.0 (portfolio research project)"}
TRAIN_CUTOFF = pd.Timestamp("2022-12-31")
TOP_CODES_PER_QUARTER = 50


def _cache_path(url: str, params: dict[str, Any]) -> Path:
    key = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    return CACHE / f"{key}.json"


def fetch_json(url: str, params: dict[str, Any], refresh: bool = False) -> dict[str, Any]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = _cache_path(url, params)
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    for attempt in range(3):
        response = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if response.status_code == 200:
            payload = response.json()
            if not payload.get("results"):
                raise ValueError("empty openFDA response")
            path.write_text(json.dumps(payload))
            return payload
        if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
            time.sleep(5 * (2**attempt))
            continue
        response.raise_for_status()
    raise RuntimeError("openFDA request failed after retries")


def quarter_rows() -> list[dict[str, str]]:
    rows = []
    for start in pd.date_range("2015-01-01", "2024-10-01", freq="QS"):
        end = start + pd.offsets.QuarterEnd(0)
        rows.append(
            {
                "quarter": f"{start.year} Q{((start.month - 1) // 3) + 1}",
                "start": start.strftime("%Y-%m-%d"),
                "end": end.strftime("%Y-%m-%d"),
                "api_start": start.strftime("%Y%m%d"),
                "api_end": end.strftime("%Y%m%d"),
            }
        )
    return rows


def distribution(period: dict[str, str], event_type: str | None, refresh: bool) -> dict[str, int]:
    search = f"date_received:[{period['api_start']} TO {period['api_end']}]"
    if event_type:
        search += f" AND event_type:{event_type}"
    payload = fetch_json(
        EVENT_URL,
        {"search": search, "count": "device.device_report_product_code.exact", "limit": 100},
        refresh,
    )
    counts = {str(item["term"]): int(item["count"]) for item in payload["results"] if item["term"]}
    if not counts or (not event_type and len(counts) < TOP_CODES_PER_QUARTER):
        raise ValueError(f"incomplete event counts for {search}")
    return counts


def manufacturer_count(args: tuple[dict[str, str], str, bool]) -> tuple[str, str, int]:
    period, code, refresh = args
    search = (
        f"date_received:[{period['api_start']} TO {period['api_end']}] "
        f"AND device.device_report_product_code:{code}"
    )
    payload = fetch_json(
        EVENT_URL,
        {"search": search, "count": "device.manufacturer_d_name.exact", "limit": 100},
        refresh,
    )
    count = sum(bool(item["term"]) for item in payload["results"])
    if not count:
        raise ValueError(f"missing manufacturer counts for {search}")
    return period["quarter"], code, count


def fetch_recall_records(refresh: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen = set()
    for year in range(2015, 2026):
        params_base = {
            "search": (
                f"event_date_initiated:[{year}-01-01 TO {year}-12-31] "
                "AND openfda.device_class:[1 TO 2]"
            ),
            "limit": 100,
        }
        first = fetch_json(RECALL_URL, {**params_base, "skip": 0}, refresh)
        total = int(first["meta"]["results"]["total"])
        if total <= 0:
            raise ValueError(f"missing recall data for {year}")
        for skip in range(0, total, 100):
            payload = first if skip == 0 else fetch_json(RECALL_URL, {**params_base, "skip": skip}, refresh)
            page = payload["results"]
            if len(page) != min(100, total - skip) or int(payload["meta"]["results"]["total"]) != total:
                raise ValueError(f"incomplete recall page for {year} at {skip}")
            for record in page:
                if record["cfres_id"] in seen:
                    raise ValueError("duplicate recall record")
                seen.add(record["cfres_id"])
            records.extend(page)
        print(f"Fetched recalls for device classes I and II for {year} ({total} records)", flush=True)
    return records


def build_features(refresh: bool = False) -> pd.DataFrame:
    periods = quarter_rows()
    distributions: dict[tuple[str, str], dict[str, int]] = {}
    for index, period in enumerate(periods, start=1):
        for kind, event_type in (("all", None), ("injury", "Injury"), ("death", "Death")):
            distributions[(period["quarter"], kind)] = distribution(period, event_type, refresh)
        print(f"Fetched event distributions for {period['quarter']} ({index}/{len(periods)})", flush=True)

    candidates: list[tuple[dict[str, str], str]] = []
    raw_rows: list[dict[str, Any]] = []
    previous_counts: dict[str, int] = {}
    for period in periods:
        all_counts = distributions[(period["quarter"], "all")]
        injury_counts = distributions[(period["quarter"], "injury")]
        death_counts = distributions[(period["quarter"], "death")]
        top_codes = sorted(all_counts, key=all_counts.get, reverse=True)[:TOP_CODES_PER_QUARTER]
        for code in top_codes:
            total = all_counts[code]
            previous = previous_counts.get(code)
            raw_rows.append(
                {
                    "quarter": period["quarter"],
                    "quarter_start": period["start"],
                    "quarter_end": period["end"],
                    "code": code,
                    "report_count": total,
                    "injury_count": injury_counts.get(code, np.nan),
                    "death_count": death_counts.get(code, np.nan),
                    "injury_share": injury_counts.get(code, np.nan) / total,
                    "death_share": death_counts.get(code, np.nan) / total,
                    "report_growth": (total - previous) / previous if previous else np.nan,
                }
            )
            candidates.append((period, code))
        previous_counts = all_counts

    manufacturers: dict[tuple[str, str], int] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(manufacturer_count, (period, code, refresh)) for period, code in candidates]
        for index, future in enumerate(as_completed(futures), start=1):
            quarter, code, count = future.result()
            manufacturers[(quarter, code)] = count
            if index % 100 == 0 or index == len(futures):
                print(f"Fetched manufacturer counts ({index}/{len(futures)})", flush=True)

    # Several products can share a single recall event for the same code.
    events = {}
    for record in fetch_recall_records(refresh):
        code = record["product_code"]
        start = pd.Timestamp(record["event_date_initiated"])
        known = pd.Timestamp(record.get("event_date_posted") or record.get("event_date_created"))
        if not code or pd.isna(start) or pd.isna(known):
            raise ValueError("missing recall code or date")
        events.setdefault(code, {})[record["res_event_number"]] = (start, known)

    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        end = pd.Timestamp(row["quarter_end"])
        recalls = events.get(row["code"], {}).values()
        dates = [start for start, known in recalls if known <= end]
        label_start = end + pd.Timedelta(days=1)
        label_end = end + pd.DateOffset(months=12)
        prior_start = label_start - pd.DateOffset(months=12)
        forward = any(label_start <= start <= label_end and (label_end > TRAIN_CUTOFF or known <= TRAIN_CUTOFF)
                      for start, known in recalls)
        prior_count, time_since_last_recall_days, last_recall_date = prior_recall_features(dates, end, prior_start)
        rows.append(
            {
                **row,
                "manufacturer_count": manufacturers[(row["quarter"], row["code"])],
                "prior_recall_count": prior_count,
                "time_since_last_recall_days": time_since_last_recall_days,
                "last_recall_date": last_recall_date,
                "label": int(forward),
                "label_window_start": label_start.strftime("%Y-%m-%d"),
                "label_window_end": label_end.strftime("%Y-%m-%d"),
                "feature_date_max": row["quarter_end"],
            }
        )
    frame = pd.DataFrame(rows)
    assert_no_future_leakage(frame)
    return frame


def paired_interval(test: pd.DataFrame) -> list[float]:
    """Resample whole codes together for both rankings, keeping repeated quarters together."""
    groups = list(test.groupby("code").indices.values())
    rng = np.random.default_rng(42)
    y, full, history = (test[col].to_numpy() for col in ("label", "model", "history"))
    differences = []
    for _ in range(1000):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[idx])) == 2:
            differences.append(average_precision_score(y[idx], full[idx]) -
                               average_precision_score(y[idx], history[idx]))
    return np.percentile(differences, [2.5, 97.5]).round(6).tolist()


def shap_reason(values: np.ndarray, feature_names: list[str]) -> str:
    if max(values) <= 0:
        return "no feature pushed the score upward"
    index = int(np.argmax(values))
    phrases = {
        "report_count": "report volume pushed the score upward",
        "injury_share": "the injury share pushed the score upward",
        "death_share": "the death share pushed the score upward",
        "report_growth": "recent report growth pushed the score upward",
        "manufacturer_count": "the manufacturer count pushed the score upward",
        "prior_recall_count": "recent recall history pushed the score upward",
        "time_since_last_recall_days": "time since the last recall pushed the score upward",
    }
    return phrases[feature_names[index]]


def run_model(frame: pd.DataFrame) -> dict[str, Any]:
    assert_no_future_leakage(frame)
    expected = {p["quarter"]: TOP_CODES_PER_QUARTER for p in quarter_rows()}
    if len(frame) != sum(expected.values()) or frame.groupby("quarter").code.nunique().to_dict() != expected:
        raise ValueError("incomplete or duplicate code-quarter rows")
    train = frame[pd.to_datetime(frame["label_window_end"]) <= TRAIN_CUTOFF]
    test = frame[pd.to_datetime(frame["quarter_start"]) > TRAIN_CUTOFF].reset_index(drop=True)
    if any(set(rows["label"]) != {0, 1} for rows in (train, test)):
        raise ValueError("training and test sets must each contain both labels")

    def fit(columns):
        data = lgb.Dataset(train[columns], label=train["label"])
        return lgb.train(
            dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=10,
                 colsample_bytree=0.9, seed=42, num_threads=1, verbosity=-1),
            data, num_boost_round=150,
        )

    history = ["prior_recall_count", "time_since_last_recall_days"]
    baseline = fit(history)
    model = fit(FEATURE_COLUMNS)
    test["history"] = baseline.predict(test[history], num_threads=1)
    test["model"] = model.predict(test[FEATURE_COLUMNS], num_threads=1)
    # LightGBM returns one SHAP value per feature, followed by the expected value.
    contributions = model.predict(test[FEATURE_COLUMNS], pred_contrib=True, num_threads=1)[:, :-1]
    scores = {"model": test.model, "history": test.history,
              "prior_recall": test.prior_recall_count, "volume": test.report_count}
    metrics = {
        "average_precision": {key: round(float(average_precision_score(test.label, score)), 6)
                              for key, score in scores.items()},
        "hits_at_50": {key: precision_at_k(test.label, score, 50)[1] for key, score in scores.items()},
        "model_minus_history_ci_95": paired_interval(test),
    }

    demo_quarters = {}
    backtest = []
    for quarter, group in test.groupby("quarter", sort=False):
        items = []
        for index, row in group.nlargest(10, "model").iterrows():
            items.append({
                "code": row["code"],
                "score": round(float(row["model"]), 6),
                "label": int(row["label"]),
                "report_count": int(row["report_count"]),
                "death_share": None if pd.isna(row["death_share"]) else round(float(row["death_share"]), 6),
                "reason": shap_reason(contributions[index], FEATURE_COLUMNS),
            })
        demo_quarters[quarter] = items
        backtest.append({
            "quarter": quarter,
            "model_precision_at_10": precision_at_k(group.label, group.model, 10)[0],
            "volume_precision_at_10": precision_at_k(group.label, group.report_count, 10)[0],
        })

    return {
        "project": "RecallRadar",
        "recorded_with": "Python and LightGBM",
        "recorded_date": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "data": {
            "rows": len(frame),
            "quarters": int(frame["quarter"].nunique()),
            "unique_codes": int(frame["code"].nunique()),
            "train_rows": len(train),
            "gap_rows": len(frame) - len(train) - len(test),
            "test_rows": len(test),
            "test_codes": int(test["code"].nunique()),
            "test_positive_rows": int(test["label"].sum()),
            "top_codes_per_quarter": TOP_CODES_PER_QUARTER,
        },
        "metrics": metrics,
        "backtest": backtest,
        "demo_quarters": demo_quarters,
        "predictions": test[["quarter", "code", "label", "model", "history",
                             "prior_recall_count", "report_count"]].to_dict("records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--refresh", action="store_true", help="ignore the local API response cache")
    source.add_argument("--offline", action="store_true", help="use the checked-in feature table")
    args = parser.parse_args()
    path = PROCESSED / "features.csv"
    frame = pd.read_csv(path, float_precision="round_trip") if args.offline else build_features(args.refresh)
    result = run_model(frame)
    output = json.dumps(result, indent=2, allow_nan=False)
    if not args.offline:
        frame.to_csv(path, index=False)
    (SITE / "results.json").write_text(output + "\n")
    print(json.dumps(result["data"], indent=2))
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
