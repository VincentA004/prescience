import hashlib
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.prescience.kalshi_benchmark import FORECAST_MODEL, benchmark_source_hashes, freeze_benchmark
from app.prescience.forecast import ForecastBallots, ForecastConfig
from app.prescience.state_engine import EMOTIONS
from scripts.prepare_kalshi_exploratory import _publish_inputs, publish_matched_view
from scripts.record_kalshi_outcomes import record_outcome
from scripts.run_kalshi_controls import _pending
from scripts.run_matched_twitter import _write_json


def _inputs():
    start = datetime(2026, 11, 23, tzinfo=timezone.utc)
    evidence = [
        {"source_id": f"source-{i}", "publisher": "Test agency", "title": f"Report {i}",
         "url": f"https://example.test/{i}", "published_on": "2026-11-22", "content": f"Evidence {i}"}
        for i in range(4)
    ]
    events = []
    for i in range(17):
        close = (start + timedelta(days=i + 2)).isoformat().replace("+00:00", "Z")
        event = f"EVENT-{i:02}"
        markets = [
            {"ticker": f"{event}-{strike}", "market_type": "binary", "status": "active",
             "open_time": "2026-11-22T12:00:00Z", "close_time": close,
             "title": "Will the report cross the threshold?", "rules_primary": "Yes if the official value is above it.",
             "yes_sub_title": f"Above {strike}", "result": "DO NOT COPY", "last_price_dollars": "0.70"}
            for strike in ("B", "A")
        ]
        events.append({"family": "reports", "event_ticker": event, "series_ticker": "REPORT", "markets": markets})
    capture = {
        "enrollment_at": "2026-11-23T00:00:00Z", "captured_at": "2026-11-23T00:01:00Z",
        "max_close_at": "2027-01-31T00:00:00Z", "min_lead_hours": 24, "groups": {"reports": ["REPORT"]},
        "scope": "Dated releases", "events": list(reversed(events)),
    }
    return capture, {"sources": evidence, "families": {"reports": [row["source_id"] for row in evidence]}}


def test_freeze_orders_markets_and_writes_seeded_outcome_free_inputs(tmp_path):
    capture, evidence = _inputs()
    output = tmp_path / "benchmark"
    encoded = json.dumps(capture).encode()
    result = freeze_benchmark(encoded, json.dumps(evidence).encode(), output)
    assert [len(events) for events in result.values()] == [4, 12]
    assert [event["event_id"] for event in result["development"]] == [f"EVENT-{i:02}-A" for i in range(4)]
    assert result["held-out"][0]["event_id"] == "EVENT-04-A"
    selection = json.loads((output / "selection.json").read_text())
    assert selection["capture_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert len(selection["excluded_contracts"]) == 18
    paths = sorted((output / "inputs" / "EVENT-00-A").glob("*/simulation_config.json"))
    configs = [json.loads(path.read_text()) for path in paths]
    assert [config["forecast"]["seed"] for config in configs] == [1904, 1905, 1906]
    assert all(config["prospective_benchmark"]["model"] == FORECAST_MODEL for config in configs)
    assert all(benchmark_source_hashes(config) == configs[0]["prospective_benchmark"]["source_sha256"]
               for config in configs)
    assert all(len(config["activation_schedule"]) == 6 for config in configs)
    assert not list((output / "outcomes").iterdir())
    assert "DO NOT COPY" not in (output / "held-out.json").read_text()
    assert "last_price" not in paths[0].read_text()


def test_freeze_rejects_same_day_evidence_before_creating_the_output(tmp_path):
    capture, evidence = _inputs()
    evidence["sources"][0]["published_on"] = "2026-11-23"
    output = tmp_path / "benchmark"
    with pytest.raises(ValueError, match="published before"):
        freeze_benchmark(json.dumps(capture).encode(), json.dumps(evidence).encode(), output)
    assert not output.exists()


def test_retrospective_prefers_volume_and_uses_only_pre_close_news(tmp_path):
    capture, evidence = _inputs()
    capture.update({"design": "retrospective", "min_close_at": "2026-11-23T00:00:00Z",
                    "captured_at": "2027-02-01T00:00:00Z"})
    for rank, event in enumerate(reversed(capture["events"])):
        leading, trailing = event["markets"]
        for market in (leading, trailing):
            market.update({"status": "finalized", "settlement_ts": market["close_time"]})
        leading["volume_fp"], trailing["volume_fp"] = str(1000 + rank), "10"
    same_day = {**evidence["sources"][0], "source_id": "later", "published_on": "2026-11-26",
                "url": "https://example.test/5", "content": "Published on this event's closing day"}
    evidence["sources"].append(same_day)
    evidence["families"]["reports"].append("later")
    output = tmp_path / "historical"
    splits = freeze_benchmark(json.dumps(capture).encode(), json.dumps(evidence).encode(), output)
    first = splits["development"][0]
    assert first["event_id"] == "EVENT-01-B"
    assert first["contract_volume"] == "1001"
    assert first["source_cutoff_at"] == first["forecast_deadline_at"]
    assert {row["source_id"] for row in first["sources"]} == {f"source-{i}" for i in range(4)}
    assert "later" in {row["source_id"] for row in splits["development"][1]["sources"]}
    config_path = output / "inputs" / first["event_id"] / "repeat-1" / "simulation_config.json"
    raw = config_path.read_text()
    assert all(key not in raw for key in ("contract_volume", "settled_at", "DO NOT COPY"))
    config = json.loads(raw)
    assert "retrospective_benchmark" in config
    ballot = ForecastBallots(ForecastConfig.from_simulation_config(config), tmp_path / "ballots.json")
    assert ballot.report["as_of"] == first["forecast_deadline_at"]
    assert not list((output / "outcomes").iterdir())


def test_outcome_fetch_waits_for_close_and_records_only_a_final_yes_or_no(tmp_path):
    calls = []
    status = "closed"

    def response(request):
        calls.append(request.url)
        return httpx.Response(200, json={"market": {
            "ticker": "TEST-ONE", "event_ticker": "TEST", "status": status, "result": "yes",
            "close_time": "2026-12-01T12:00:00Z",
        }})

    event = {
        "kalshi_market_ticker": "TEST-ONE", "kalshi_event_ticker": "TEST", "event_id": "TEST-ONE",
        "forecast_deadline_at": "2026-12-01T12:00:00Z", "question": "Will it pass?", "settlement_rule": "Official vote",
    }
    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        assert record_outcome(event, tmp_path, client, datetime.fromisoformat("2026-12-01T11:59:00Z")) == "pending"
        assert not calls
        after = datetime.fromisoformat("2026-12-01T13:00:00Z")
        assert record_outcome(event, tmp_path, client, after) == "pending"
        assert not list(tmp_path.iterdir())
        status = "finalized"
        assert record_outcome(event, tmp_path, client, after) == "recorded"
        assert len(calls) == 2
    record = json.loads((tmp_path / "TEST-ONE.json").read_text())
    assert record["outcome"] == 1 and record["question"] == event["question"]


def test_exploratory_cache_keeps_frozen_feeds_and_schedules_after_matched_controls(tmp_path):
    capture, evidence = _inputs()
    capture.update({"design": "retrospective", "min_close_at": "2026-11-23T00:00:00Z",
                    "captured_at": "2027-02-01T00:00:00Z"})
    for event in capture["events"]:
        for rank, market in enumerate(event["markets"]):
            market.update({"status": "finalized", "settlement_ts": market["close_time"],
                           "volume_fp": str(100 - rank)})
    root = tmp_path / "historical"
    event = freeze_benchmark(json.dumps(capture).encode(), json.dumps(evidence).encode(), root)["development"][0]
    folder = root / "runs" / event["event_id"] / "repeat-1"
    prepared = root / "inputs" / folder.relative_to(root / "runs") / "simulation_config.json"
    baseline = {
        "emotion_order": EMOTIONS, "neutral_clips": {},
        "variants": {variant: {"baseline": [0.5] * 7} for variant in ("full", "audio_language")},
    }
    decoded = {
        row["source_id"]: {
            "source": {"content": row["post"]}, "provenance": {},
            "variants": {variant: [0.6] * 7 for variant in ("full", "audio_language")},
        } for row in event["sources"]
    }
    assert _publish_inputs(root, [event], decoded, {}, baseline) == 3
    specs = [("development", 1904, prepared, folder)]
    trials, _ = _pending(root, specs, True)
    assert trials[0].conditions == ("stock", "beta-zero")
    original = json.loads(prepared.read_bytes())
    report = {
        "seed": 1904, "input_mode": "live", "benchmark_design": "retrospective",
        "activation_schedule": original["activation_schedule"], "recommender": {},
        "llm": {"provider": "openrouter", "model": FORECAST_MODEL},
    }
    for condition in ("stock", "beta-zero"):
        (folder / condition).mkdir(parents=True)
    control_receipt = {**report, "conditions": {name: {"passed": True} for name in ("stock", "beta-zero")}}
    _write_json(folder / "report.json", control_receipt)
    trials, waiting = _pending(root, specs, True)
    assert not waiting and trials[0].conditions == ("prescience",)
    trial = trials[0]
    config = json.loads(trial.config.read_bytes())
    assert config["forecast"] == original["forecast"]
    assert config["event_config"] == original["event_config"]
    assert config["prescience"] == {"seed": 1904, "beta": 1.0, "noise_scale": 0.0}
    condition_folder = trial.folder / "prescience"
    condition_folder.mkdir(parents=True)
    (trial.folder / "multimodal-readouts.json").write_bytes(
        (trial.config.parent.parent / "multimodal-readouts.json").read_bytes()
    )
    _write_json(condition_folder / "simulation_config.json", config)
    _write_json(trial.folder / "report.json", {**report, "conditions": {"prescience": {"passed": True}}})
    publish_matched_view(root, folder)
    matched = root / "exploratory" / "matched" / folder.relative_to(root / "runs")
    assert (matched / "stock").resolve() == folder / "stock"
    assert (matched / "prescience").resolve() == condition_folder
    assert set(json.loads((matched / "report.json").read_bytes())["conditions"]) == {"stock", "beta-zero", "prescience"}
    assert json.loads((folder / "report.json").read_bytes()) == control_receipt
