"""Download the openFDA bulk files and reduce 27 million incident reports to monthly counts.

Each report file is streamed to a temp file, counted, then deleted, so peak disk use stays small.
Finished files are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
GUDID_URL = "https://accessgudid.nlm.nih.gov/release_files/download/AccessGUDID_Delimited_Full_Release_20261201.zip"
INDEX_URL = "https://api.fda.gov/download.json"
HEADERS = {"User-Agent": "RecallRadar/2.0 (research project)"}
HOSTS = {"api.fda.gov", "download.open.fda.gov", "accessgudid.nlm.nih.gov"}
TABLES = ("recall", "classification", "510k", "pma", "enforcement")
FIRST_YEAR = 2004
CODE = re.compile(r"^[A-Z]{3}$")


def check_url(url: str) -> str:
    """The file list comes from the network, so only https links to the expected FDA and NLM hosts are opened."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in HOSTS:  # netloc, so a user name or a port is refused too
        raise ValueError(f"refused to open {url!r}")
    return url


class CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, check_url(newurl))


OPENER = urllib.request.build_opener(CheckedRedirects)


def fetch(url: str):
    return OPENER.open(urllib.request.Request(check_url(url), headers=HEADERS), timeout=120)


def download(url: str, path: Path) -> None:
    for attempt in range(8):
        try:
            with fetch(url) as response, path.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            zipfile.ZipFile(path)
            return
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == 7:
                raise RuntimeError(f"{url} returned {error.code}") from None
            time.sleep(int(error.headers.get("Retry-After") or 30) + 5)  # the server says how long to back off
        except (OSError, zipfile.BadZipFile):
            if attempt == 7:
                raise
            time.sleep(5)


def load_zip(path: Path) -> list[dict]:
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read(archive.namelist()[0]))["results"]


def reduce_events(records: list[dict]) -> tuple[pd.DataFrame, ...]:
    """Count reports by device type, maker and the month the report was in the public file.

    The recall number, the remedial action and the maker's follow-up notes are skipped: they can be filled in
    years later and would leak the answer. Follow-ups can also change event type and problem terms.
    """
    counts: dict[tuple, Counter] = {}
    problems: Counter = Counter()
    names: Counter = Counter()
    for record in records:
        received, added = record.get("date_received") or "", record.get("date_added") or ""
        month = max(received, added)[:6]  # a report received earlier but added later was not visible yet
        if len(month) != 6:
            continue
        maker = (record.get("report_number") or "").split("-")[0]
        if record.get("report_source_code") != "Manufacturer report" or not maker.isdigit():
            maker = ""
        noe = record.get("noe_summarized") or "1"
        noe = int(noe) if noe.isdigit() else 1
        kind = record.get("event_type") or ""
        patient = {p for person in record.get("patient") or [] for p in person.get("patient_problems") or [] if p}
        codes = {d.get("device_report_product_code") or "" for d in record.get("device") or []}
        first = (record.get("device") or [{}])[0]
        names[(first.get("device_report_product_code") or "", maker, (first.get("manufacturer_d_name") or "")[:60],
               (first.get("brand_name") or "")[:60])] += 1
        for code in codes:
            if not CODE.match(code):
                continue
            c = counts.setdefault((code, month, maker), Counter())
            c["reports"] += 1
            c["events"] += max(noe, 1)
            c["death"] += kind == "Death"
            c["injury"] += kind == "Injury"
            c["malfunction"] += kind == "Malfunction"
            c["voluntary"] += record.get("report_source_code") == "Voluntary report"
            c["facility"] += record.get("report_source_code") == "User Facility report"
            for problem in {p for p in record.get("product_problems") or [] if p}:
                problems[(code, month, maker, "device", problem)] += 1
            for problem in patient:
                problems[(code, month, maker, "patient", problem)] += 1
    fields = ["reports", "events", "death", "injury", "malfunction", "voluntary", "facility"]
    a = pd.DataFrame([(*k, *(v[f] for f in fields)) for k, v in counts.items()],
                     columns=["code", "month", "maker", *fields])
    p = pd.DataFrame([(*k, v) for k, v in problems.items()], columns=["code", "month", "maker", "side", "problem", "reports"])
    n = pd.DataFrame([(*k, v) for k, v in names.items()], columns=["code", "maker", "name", "brand", "reports"])
    return a, p, n


def process(url: str, name: str) -> str:
    with tempfile.TemporaryDirectory(dir=RAW) as folder:
        path = Path(folder) / "part.zip"
        download(url, path)
        records = load_zip(path)
    tables = reduce_events(records)
    for kind, table in zip(("counts", "problems", "names"), tables):
        table.to_parquet(RAW / "events" / f"{name}.{kind}.parquet", index=False)
    (RAW / "events" / f"{name}.done").write_text(str(len(records)))
    return f"{name}: {len(records)} reports"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    (RAW / "events").mkdir(parents=True, exist_ok=True)
    with fetch(INDEX_URL) as response:
        index = json.load(response)["results"]["device"]
    for table in TABLES:
        path = RAW / f"{table}.zip"
        if not path.exists():
            download(index[table]["partitions"][0]["file"], path)
    if not (RAW / "gudid.zip").exists():  # the site keeps only recent releases: update the date in GUDID_URL
        download(GUDID_URL, RAW / "gudid.zip")
    (RAW / "export.json").write_text(json.dumps({t: index[t]["export_date"] for t in (*TABLES, "event")}))
    jobs = []
    for part in index["event"]["partitions"]:
        folder, file = part["file"].split("/")[-2:]
        name = f"{folder}-{file.split('-')[2]}"
        if folder[:4].isdigit() and int(folder[:4]) >= FIRST_YEAR and not (RAW / "events" / f"{name}.done").exists():
            jobs.append((part["file"], name))
    with ProcessPoolExecutor(args.workers) as pool:
        for i, job in enumerate(as_completed([pool.submit(process, *j) for j in jobs]), 1):
            print(f"[{i}/{len(jobs)}] {job.result()}", flush=True)


if __name__ == "__main__":
    main()
