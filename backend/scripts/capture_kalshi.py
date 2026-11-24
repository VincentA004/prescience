"""Capture public open Kalshi contracts for a prespecified research scope."""

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

API = "https://api.elections.kalshi.com/trade-api/v2"
MARKET_FIELDS = (
    "ticker", "event_ticker", "title", "yes_sub_title", "market_type", "status", "open_time",
    "close_time", "expected_expiration_time", "rules_primary", "rules_secondary",
)


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _stamp(value):
    return value.isoformat().replace("+00:00", "Z")


def _get(client, params):
    for attempt in range(6):
        response = client.get(f"{API}/events", params=params)
        if response.status_code != 429 or attempt == 5:
            return response.raise_for_status().json()
        time.sleep(2 ** attempt)


def capture(scope: dict, client: httpx.Client) -> dict:
    cutoff = _now()
    events = []
    for family, series_list in scope["groups"].items():
        for series in series_list:
            params = {
                "status": "open", "series_ticker": series, "with_nested_markets": "true", "limit": 200,
            }
            cursors = set()
            while True:
                data = _get(client, params)
                for event in data["events"]:
                    events.append({
                        "family": family, "series_ticker": series, "event_ticker": event["event_ticker"],
                        "category": event["category"], "title": event["title"],
                        "markets": [{field: market.get(field) for field in MARKET_FIELDS}
                                    for market in event.get("markets", [])],
                    })
                cursor = data.get("cursor")
                time.sleep(1.15)
                if not cursor:
                    break
                if cursor in cursors:
                    raise ValueError(f"Kalshi repeated a cursor for {series}")
                cursors.add(cursor)
                params["cursor"] = cursor
    return {
        "scope": scope["scope"], "groups": scope["groups"], "min_lead_hours": scope["min_lead_hours"],
        "enrollment_at": _stamp(cutoff), "captured_at": _stamp(_now()),
        "max_close_at": _stamp(cutoff + timedelta(days=scope["horizon_days"])),
        "events": events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with httpx.Client(timeout=20) as client:
        snapshot = capture(json.loads(args.scope.read_text(encoding="utf-8")), client)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(snapshot, file, indent=2, allow_nan=False)
        file.write("\n")
