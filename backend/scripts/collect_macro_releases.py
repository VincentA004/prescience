"""Download ALFRED first releases and matching same-vintage prior index levels."""

import argparse
import csv
import io
import re
import sys
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.macro_forecast import FIRST_RELEASES, previous_month

BASE = "https://alfred.stlouisfed.org"
FIRST_OBSERVATION = "2000-01-01"
LAST_OBSERVATION = "2025-11-30"
LAST_VINTAGE = "2025-12-31"


def initial_releases(client, series, *, start=FIRST_OBSERVATION, end=LAST_OBSERVATION, vintage=LAST_VINTAGE):
    page = client.get(f"{BASE}/series/downloaddata", params={"seid": series}).raise_for_status()
    select = page.text.split('id="form_selected_vintage_dates"')[1].split("</select>")[0]
    vintages = [stamp for stamp in re.findall(r'<option value="(\d{4}-\d\d-\d\d)"', select)
                if start <= stamp <= vintage]
    response = client.post(page.url, data={
        "form[obs_start_date]": start, "form[obs_end_date]": end,
        "form[units]": "lin", "form[file_type]": "4", "form[file_format]": "csv", "form[download_data]": "",
        "form[selected_vintage_dates][]": vintages,
    }).raise_for_status()
    with ZipFile(io.BytesIO(response.content)) as archive:
        datafile, = [name for name in archive.namelist() if name.endswith(".csv") and "readme" not in name.lower()]
        return archive.read(datafile)


def levels(client, series, releases):
    dates = [row["realtime_start_date"] for row in releases]
    earliest = date.fromisoformat(releases[0]["period_start_date"])
    body = client.get(f"{BASE}/graph/alfredgraph.csv", params={
        "id": ",".join([series] * len(dates)), "vintage_date": ",".join(dates),
        "cosd": previous_month(earliest).isoformat(), "coed": releases[-1]["period_start_date"],
    }).raise_for_status()
    return {row["observation_date"]: row for row in csv.DictReader(io.StringIO(body.text))}


def paired_levels(client, series, raw):
    releases = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    for index in range(0, len(releases), 10):
        batch = releases[index:index + 10]
        indexed = levels(client, series, batch)
        for row in batch:
            month, vintage = row["period_start_date"], row["realtime_start_date"]
            column = series + "_" + vintage.replace("-", "")
            previous = previous_month(date.fromisoformat(month)).isoformat()
            current = indexed.get(month, {}).get(column)
            prior = indexed.get(previous, {}).get(column)
            if not current or not prior:
                indexed_single = levels(client, series, [row])
                current = indexed_single.get(month, {}).get(column)
                prior = indexed_single.get(previous, {}).get(column)
            if current in (None, "", ".") or prior in (None, "", "."):
                continue
            if abs(float(current) - float(row[series])) > 0.0001:
                raise ValueError(f"First release and vintage disagree for {series}/{month}")
            yield month, vintage, float(current), float(prior)


def collect(output, *, start=FIRST_OBSERVATION, end=LAST_OBSERVATION, vintage=LAST_VINTAGE):
    if not date.fromisoformat(start) <= date.fromisoformat(end) <= date.fromisoformat(vintage):
        raise ValueError("Use ordered observation dates and a vintage on or after the last observation")
    output.mkdir(parents=True, exist_ok=False)
    with httpx.Client(timeout=45, follow_redirects=True) as client:
        for series in FIRST_RELEASES.values():
            raw = initial_releases(client, series, start=start, end=end, vintage=vintage)
            (output / f"{series}-initial.csv").write_bytes(raw)
            if series == "UNRATE":
                continue
            rows = list(paired_levels(client, series, raw))
            with (output / f"{series}-initial-change.csv").open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("period_start_date", "realtime_start_date", "current_index", "previous_index"))
                writer.writerows(rows)
            print(f"{series} {len(rows)} matched first releases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default=FIRST_OBSERVATION)
    parser.add_argument("--end", default=LAST_OBSERVATION)
    parser.add_argument("--vintage", default=LAST_VINTAGE)
    args = parser.parse_args()
    collect(args.output, start=args.start, end=args.end, vintage=args.vintage)
