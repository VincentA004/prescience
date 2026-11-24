"""Record finalized Kalshi outcomes in the evaluator's independent outcome directory."""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.kalshi_benchmark import utc_time
from scripts.capture_kalshi import API


def _market_response(client: httpx.Client, url: str) -> httpx.Response:
    for attempt in range(5):
        response = client.get(url)
        if response.status_code != 429 or attempt == 4:
            return response
        time.sleep(2 ** attempt)


def record_outcome(event: dict, outcomes_dir: Path, client: httpx.Client, now: datetime) -> str:
    ticker = event["kalshi_market_ticker"]
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", ticker) or event["event_id"] != ticker:
        raise ValueError("The event ID must match its Kalshi market ticker")
    if now < utc_time(event["forecast_deadline_at"]):
        return "pending"
    path = outcomes_dir / f"{ticker}.json"
    if path.exists():
        return "recorded"

    url = f"{API}/markets/{ticker}"
    response = _market_response(client, url)
    if response.status_code == 404:
        url = f"{API}/historical/markets/{ticker}"
        response = _market_response(client, url)
    market = response.raise_for_status().json()["market"]
    if (market["ticker"], market["event_ticker"]) != (ticker, event["kalshi_event_ticker"]):
        raise ValueError(f"Kalshi returned a different contract for {ticker}")
    outcome = {"yes": 1, "no": 0}.get(market.get("result"))
    if market["status"] not in {"finalized", "settled"} or outcome is None or market.get("is_provisional"):
        return "pending"
    if now < utc_time(market["close_time"]):
        return "pending"
    record = {
        "question": event["question"], "settlement_rule": event["settlement_rule"], "outcome": outcome,
        "kalshi_market_ticker": ticker, "kalshi_event_ticker": event["kalshi_event_ticker"],
        "recorded_at": now.isoformat(), "resolution_source": url,
    }
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    return "recorded"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--outcomes-dir", required=True, type=Path)
    args = parser.parse_args()
    events = json.loads(args.manifest.read_text(encoding="utf-8"))["events"]
    args.outcomes_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    with httpx.Client(timeout=20) as client:
        for event in events:
            print(event["event_id"], record_outcome(event, args.outcomes_dir, client, now))
