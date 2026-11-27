"""Freeze Kalshi questions, source evidence, and matched run inputs."""

import hashlib
import json
import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

DEVELOPMENT_EVENTS = 4
HELD_OUT_EVENTS = 12
SEEDS = (1904, 1905, 1906)
ACTOR_COUNT = 6
ROUNDS = 6
FORECAST_MODEL = "nvidia/nemotron-3.5-lightning-20260807:free"
MODEL_RELEASE = "2026-08-11"
MODEL_EVIDENCE = "https://openrouter.ai/nvidia/nemotron-3.5-lightning-20260807:free"
RECOMMENDER_MODEL = "Twitter/twhin-bert-base"
RECOMMENDER_REVISION = "82ac392ce81f94560c391311ee2ddd024c5ac1fc"
RECOMMENDER_AS_OF = "2023-07-07"
RECOMMENDER_EVIDENCE = f"https://huggingface.co/api/models/{RECOMMENDER_MODEL}/revision/{RECOMMENDER_REVISION}"
PROFILES = """username,description,user_char
reporter,Public affairs reporter,Cross-checks claims and notes the dates of public reports.
analyst,Data analyst,Distinguishes recent readings from longer-term trends.
observer,Civic observer,Reviews context and notices changes from previous announcements.
researcher,Research librarian,Tracks definitions and provenance for reported facts.
reader,Local reader,Asks what the evidence means and how uncertain it is.
editor,News editor,Considers alternative explanations and the limits of each source.
"""


def utc_time(value: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("Use UTC timestamps ending in Z")
    return datetime.fromisoformat(value)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def benchmark_source_hashes(config: dict, *, source_count: int = 4) -> dict[str, str]:
    posts = config["event_config"]["initial_posts"]
    hashes = {post["source_id"]: _digest(post["content"].encode("utf-8")) for post in posts}
    if type(source_count) is not int or source_count < 1:
        raise ValueError("Benchmark source count must be a positive integer")
    if len(posts) != source_count or len(hashes) != source_count:
        raise ValueError(f"Expected {source_count} distinct benchmark sources")
    return hashes


def _json_bytes(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def _source_packs(evidence: dict, as_of: date | None) -> dict[str, list[dict]]:
    sources = {}
    for row in evidence["sources"]:
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in (
            "source_id", "title", "publisher", "url", "published_on", "content",
        )):
            raise ValueError("Each source needs an ID, title, publisher, URL, publication date, and verified excerpt")
        if row["source_id"] in sources:
            raise ValueError(f"Duplicate source ID {row['source_id']}")
        uri = urlsplit(row["url"])
        if uri.scheme != "https" or not uri.hostname:
            raise ValueError(f"Expected a public HTTPS link for {row['source_id']}")
        published = date.fromisoformat(row["published_on"])
        if as_of is not None and published >= as_of:
            raise ValueError(f"Source {row['source_id']} must have been published before the enrollment date")
        # Only this frozen string becomes an agent observation. The URL is provenance.
        post = f"{row['publisher']} • {row['published_on']} • {row['title']}\n{row['content']}"
        sources[row["source_id"]] = {
            **{key: row[key] for key in ("source_id", "title", "publisher", "url", "published_on")},
            "post": post, "sha256": _digest(post.encode("utf-8")),
        }
    packs = {}
    for family, ids in evidence["families"].items():
        if len(ids) < 4 or len(set(ids)) != len(ids) or (as_of is not None and len(ids) != 4):
            raise ValueError(f"{family} needs four distinct evidence IDs")
        pack = [sources[source_id] for source_id in ids]
        if len({source["url"] for source in pack}) != len(pack):
            raise ValueError(f"{family} needs distinct source documents")
        packs[family] = pack
    return packs


def _enroll(capture: dict, evidence: dict) -> tuple[list[dict], list[dict]]:
    cutoff = utc_time(capture["enrollment_at"])
    recorded = utc_time(capture["captured_at"])
    if recorded < cutoff:
        raise ValueError("The market capture predates its enrollment time")
    if cutoff.date() <= date.fromisoformat(MODEL_RELEASE):
        raise ValueError("The enrollment must follow release of the benchmark model")
    first_close = max(cutoff + timedelta(hours=capture["min_lead_hours"]), recorded)
    last_close = utc_time(capture["max_close_at"])
    packs = _source_packs(evidence, cutoff.date())
    eligible = []
    rejected = []
    seen_tickers = set()
    for event in capture["events"]:
        family = event["family"]
        for market in event["markets"]:
            ticker = market["ticker"]
            if ticker in seen_tickers or not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", ticker):
                raise ValueError(f"Invalid or repeated market ticker {ticker!r}")
            seen_tickers.add(ticker)
            if (market["status"] not in {"active", "open"} or market["market_type"] != "binary"
                    or utc_time(market["open_time"]) > cutoff):
                reason = "binary contract was unavailable at enrollment"
            elif not first_close < utc_time(market["close_time"]) <= last_close:
                reason = "outside the frozen closing window"
            elif not market.get("title") or not market.get("rules_primary"):
                reason = "missing question or settlement rule"
            elif family not in packs:
                reason = "missing four verified sources"
            else:
                eligible.append((utc_time(market["close_time"]), ticker, event, market))
                continue
            rejected.append({"ticker": ticker, "reason": reason})

    selected = []
    groups, events = set(), set()
    for close, ticker, event, market in sorted(eligible, key=lambda row: row[:2]):
        family, event_ticker = event["family"], event["event_ticker"]
        group = f"{family}:{close.date().isoformat()}"
        if group in groups or event_ticker in events:
            rejected.append({"ticker": ticker, "reason": "another contract represents the same release or meeting"})
            continue
        groups.add(group)
        events.add(event_ticker)
        selected.append(_market_entry(event, market, group, capture["enrollment_at"], packs[family]))
    required = DEVELOPMENT_EVENTS + HELD_OUT_EVENTS
    if len(selected) < required:
        raise ValueError(f"Only {len(selected)} qualified underlying events. Need {required} before freezing the split.")
    for event in selected[required:]:
        rejected.append({"ticker": event["event_id"], "reason": "later than the last selected event"})
    return selected[:required], rejected


def _market_entry(event: dict, market: dict, group: str, cutoff: str, sources: list[dict]) -> dict:
    ticker = market["ticker"]
    question = market["title"].replace("**", "").strip()
    if market.get("yes_sub_title"):
        question = f"{question} (Yes selection: {market['yes_sub_title']})"
    rule = "\n\n".join(
        market[field].replace("**", "").strip()
        for field in ("rules_primary", "rules_secondary") if market.get(field)
    )
    return {
        "event_id": ticker, "kalshi_market_ticker": ticker, "kalshi_event_ticker": event["event_ticker"],
        "kalshi_series_ticker": event["series_ticker"], "underlying_group": group,
        "source_cutoff_at": cutoff, "forecast_deadline_at": market["close_time"],
        "question": question, "settlement_rule": rule, "sources": sources,
        "matched_runs": [f"runs/{ticker}/repeat-{index}" for index in range(1, len(SEEDS) + 1)],
    }


def _enroll_retrospective(capture: dict, evidence: dict) -> tuple[list[dict], list[dict]]:
    first, last, captured = (utc_time(capture[key]) for key in ("min_close_at", "max_close_at", "captured_at"))
    if not date.fromisoformat(MODEL_RELEASE) < first.date() <= last.date() or not first < last <= captured:
        raise ValueError("The historical window must follow model release and finish before capture")
    packs = _source_packs(evidence, None)
    candidates, excluded = [], []
    seen_tickers = set()
    for event in capture["events"]:
        family = event["family"]
        for market in event["markets"]:
            ticker = market["ticker"]
            if ticker in seen_tickers or not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", ticker):
                raise ValueError(f"Invalid or repeated market ticker {ticker!r}")
            seen_tickers.add(ticker)
            close = utc_time(market["close_time"])
            available = [row for row in packs.get(family, []) if date.fromisoformat(row["published_on"]) < close.date()]
            available.sort(key=lambda row: (row["published_on"], row["source_id"]), reverse=True)
            if (market["status"] not in {"finalized", "settled"} or market["market_type"] != "binary"
                    or not market.get("settlement_ts") or not close <= utc_time(market["settlement_ts"]) <= captured):
                reason = "binary settlement had not finalized"
            elif not first <= close < last:
                reason = "outside the historical closing window"
            elif not market.get("title") or not market.get("rules_primary"):
                reason = "missing question or settlement rule"
            elif len(available) < 4:
                reason = "fewer than four pre-close sources"
            else:
                try:
                    volume = Decimal(market["volume_fp"])
                except (InvalidOperation, TypeError):
                    volume = Decimal(0)
                if volume.is_finite() and volume > 0:
                    candidates.append((volume, close, ticker, event, market, available[:4]))
                    continue
                reason = "missing positive contract volume"
            excluded.append({"ticker": ticker, "reason": reason})

    selected = []
    groups, events = set(), set()
    for volume, close, ticker, event, market, sources in sorted(candidates, key=lambda row: (-row[0], row[1], row[2])):
        group = f"{event['family']}:{close.date().isoformat()}"
        event_ticker = event["event_ticker"]
        if group in groups or event_ticker in events:
            excluded.append({"ticker": ticker, "reason": "another contract has more volume for the same release or meeting"})
            continue
        groups.add(group)
        events.add(event_ticker)
        row = _market_entry(event, market, group, market["close_time"], sources)
        selected.append({**row, "contract_volume": str(volume), "settled_at": market["settlement_ts"]})
    required = DEVELOPMENT_EVENTS + HELD_OUT_EVENTS
    if len(selected) < required:
        raise ValueError(f"Only {len(selected)} settled events have four pre-close sources. Need {required}.")
    for event in selected[required:]:
        excluded.append({"ticker": event["event_id"], "reason": "below the enrolled cohorts by volume"})
    enrolled = sorted(selected[:required], key=lambda row: (row["forecast_deadline_at"], row["event_id"]))
    return enrolled, excluded


def _run_config(event: dict, seed: int, design: str = "prospective") -> dict:
    sources = event["sources"]
    return {
        "simulation_id": event["event_id"],
        f"{design}_benchmark": {
            "forecast_deadline_at": event["forecast_deadline_at"], "model": FORECAST_MODEL,
            "source_sha256": {source["source_id"]: source["sha256"] for source in sources},
        },
        "activation_schedule": [[(actor + step) % ACTOR_COUNT for actor in range(ACTOR_COUNT)]
                                for step in range(ROUNDS)],
        "forecast": {"question": event["question"], "settlement_rule": event["settlement_rule"], "seed": seed},
        "event_config": {"initial_posts": [
            {"poster_agent_id": index, "source_id": row["source_id"], "content": row["post"]}
            for index, row in enumerate(sources)
        ]},
        "prescience": {
            "seed": seed, "beta": 0.0, "noise_scale": 0.0, "baseline": [0.5] * 7,
            "source_readouts": {row["source_id"]: [0.5] * 7 for row in sources},
        },
    }


def freeze_benchmark(capture_raw: bytes, evidence_raw: bytes, output: Path) -> dict:
    capture = json.loads(capture_raw)
    design = capture.get("design", "prospective")
    if design not in {"prospective", "retrospective"}:
        raise ValueError("Choose a prospective or retrospective market capture")
    enroll = _enroll_retrospective if design == "retrospective" else _enroll
    events, excluded = enroll(capture, json.loads(evidence_raw))
    output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "design": design, "enrollment_at": capture.get("enrollment_at", capture["captured_at"]),
        "market_snapshot_completed_at": capture["captured_at"],
        "scope": capture["scope"], "series": capture["groups"],
        "selection": "Earliest close then market ticker, with at most one contract per release or decision.",
        "capture_sha256": _digest(capture_raw), "evidence_sha256": _digest(evidence_raw),
        "forecast_model": {"id": FORECAST_MODEL, "released_on": MODEL_RELEASE, "evidence": MODEL_EVIDENCE},
        "development_control_readouts": "Neutral fixtures for beta=0. The neural readout is gated by validation.",
    }
    if design == "retrospective":
        provenance["selection"] = (
            "Top contract volumes, then close time and ticker. One contract per release or meeting. "
            "The earliest four selected events are development."
        )
        provenance["close_window"] = [capture["min_close_at"], capture["max_close_at"]]
    splits = {"development": events[:DEVELOPMENT_EVENTS], "held-out": events[DEVELOPMENT_EVENTS:]}
    for name, rows in splits.items():
        conditions = ["stock", "beta-zero"] if name == "development" else ["stock", "beta-zero", "prescience"]
        (output / f"{name}.json").write_bytes(_json_bytes({
            "split": name, "conditions": conditions, "provenance": provenance, "events": rows,
        }))
        for event in rows:
            for index, seed in enumerate(SEEDS, start=1):
                folder = output / "inputs" / event["event_id"] / f"repeat-{index}"
                folder.mkdir(parents=True)
                (folder / "twitter_profiles.csv").write_text(PROFILES, encoding="utf-8")
                (folder / "simulation_config.json").write_bytes(_json_bytes(_run_config(event, seed, design)))
    (output / "selection.json").write_bytes(_json_bytes({
        **provenance, "selected": {name: [event["event_id"] for event in rows] for name, rows in splits.items()},
        "excluded_contracts": excluded,
    }))
    (output / "outcomes").mkdir()
    return splits
