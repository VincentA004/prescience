"""Freeze January–August 2026 Kalshi threshold contracts and their first-release inputs."""

import argparse
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import sleep

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.macro_forecast import FIRST_RELEASES, MONTHS, load_releases, market_evidence, previous_month, rounded
from scripts.run_tribe_clips import write_json

API = "https://external-api.kalshi.com/trade-api/v2"
STRIKES = {"KXCPI": "0.2", "KXPCECORE": "0.2", "KXU3": "4.2"}
FAMILIES = {"KXCPI": "headline_cpi", "KXPCECORE": "core_pce", "KXU3": "unemployment"}
MONTHS_2026 = tuple(date(2026, month, 1) for month in range(1, 9))


def source_for(family, month, releases):
    if family == "core_pce":
        series, origin = "core_cpi", month
    else:
        series, origin = family, previous_month(month)
    release = releases[series][origin]
    label = f"{MONTHS[origin.month - 1]} {origin.year}"
    receipt = f"{FIRST_RELEASES[series]} and its {release.published} first-release vintage"
    url = f"https://alfred.stlouisfed.org/series?seid={FIRST_RELEASES[series]}"
    if family == "unemployment":
        title = f"{label} Employment Situation"
        post = f"The unemployment rate was {release.value:.1f}%."
    else:
        title = f"{label} Consumer Price Index"
        subject = "CPI excluding food and energy" if family == "core_pce" else "Seasonally adjusted headline CPI"
        direction = "rose" if release.value > 0 else "fell"
        change = f"{direction} {abs(release.value):.1f}%" if release.value else "was unchanged"
        post = f"{subject} {change} month to month."
    return {"source_id": f"bls-{series}-{origin:%Y-%m}", "publisher": "BLS", "title": title,
            "published_on": release.published.isoformat(), "post": post, "url": url,
            "vintage": receipt, "sha256": sha256(post.encode()).hexdigest()}


def quote_at(rows, cutoff):
    for row in sorted(rows, key=lambda row: row["end_period_ts"], reverse=True):
        end = row["end_period_ts"]
        if not cutoff - 86400 <= end <= cutoff:
            continue
        bid = row.get("yes_bid", {}).get("close")
        ask = row.get("yes_ask", {}).get("close")
        if bid is not None and ask is not None and 0 < float(bid) <= float(ask) < 1:
            return {"hour_ended_at": end, "bid": float(bid), "ask": float(ask)}
    return None


def get(client, path, *, params=None):
    for delay in (0.15, 1, 2, 4, 8):
        sleep(delay)
        response = client.get(path, params=params)
        if response.status_code not in {429, 502, 503, 504}:
            return response
    return response.raise_for_status()


def capture(client, series, month, releases):
    month_code = MONTHS[month.month - 1][:3].upper()
    ticker = f"{series}-{month:%y}{month_code}-T{STRIKES[series]}"
    for endpoint in ("/historical/markets", "/markets"):
        response = get(client, f"{endpoint}/{ticker}")
        if response.status_code != 404:
            break
    if response.status_code == 404:
        return None, None, {"event_id": ticker, "reason": "Fixed-strike contract unavailable"}
    market = response.raise_for_status().json()["market"]
    family = FAMILIES[series]
    close = utc_time(market["close_time"])
    cutoff = close.replace(hour=0, minute=0, second=0, microsecond=0)
    settled = utc_time(market["settlement_ts"])
    observation = releases[family][month]
    if not utc_time(market["open_time"]) < cutoff < close <= settled or observation.published != close.date():
        raise ValueError(f"Release and market timing disagree for {ticker}")
    source = source_for(family, month, releases)
    event = {"event_id": ticker, "kalshi_series_ticker": series, "question": market["title"],
             "settlement_rule": market["rules_primary"], "source_cutoff_at": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "forecast_deadline_at": market["close_time"], "sources": [source]}
    evidence = market_evidence(event)
    if (market["ticker"] != ticker or evidence is None or evidence.family != family
            or evidence.month != month or evidence.threshold != rounded(STRIKES[series])):
        raise ValueError(f"Contract or input does not match the fixed design for {ticker}")
    outcome = {"no": 0, "yes": 1}[market["result"]]
    if (rounded(observation.value) > evidence.threshold) != outcome:
        raise ValueError(f"First published value and Kalshi disagree for {ticker}")
    end = int(cutoff.timestamp())
    path = (f"{endpoint}/{ticker}/candlesticks" if endpoint.startswith("/historical") else
            f"/series/{series}/markets/{ticker}/candlesticks")
    quotes = get(client, path, params={"start_ts": end - 86400, "end_ts": end, "period_interval": 60})
    book = quote_at(quotes.raise_for_status().json()["candlesticks"], end)
    settlement = {"event_id": ticker, "outcome": outcome, "settled_at": market["settlement_ts"],
                  "first_released_on": observation.published.isoformat(), "published_value": observation.value,
                  "market_api": str(response.url), "quote_api": str(quotes.url), "quote": book}
    return event, settlement, None


def collect(args):
    releases = load_releases(args.releases)
    with httpx.Client(base_url=API, timeout=30) as client:
        rows = [capture(client, series, month, releases) for month in MONTHS_2026 for series in STRIKES]
    events = [event for event, _, _ in rows if event is not None]
    comparisons = [comparison for _, comparison, _ in rows if comparison is not None]
    excluded = [exclusion for _, _, exclusion in rows if exclusion is not None]
    metadata = {"design": "One fixed strike per reference month and metric. UTC midnight before scheduled "
                           "settlement-day trading closes. Inputs are pre-cutoff original release vintages.",
                "strikes": STRIKES, "candidate_count": len(rows), "excluded": excluded,
                "release_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                   for path in sorted(args.releases.glob("*initial*.csv"))}}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "events.json", {**metadata, "events": events})
    write_json(args.output / "comparisons.json", {"events": comparisons})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--releases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args())
