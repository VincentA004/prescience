import json
from types import SimpleNamespace

import pytest

from app import ollama
from app.prescience.forecast import ForecastConfig
from scripts.benchmark_macro_controls import FIXTURE, HOSTED_MODEL, config_for
from scripts.benchmark_macro_ensemble import PROFILES, compile_scenario, metrics, score
from scripts.collect_macro_ensemble_events import quote_at
from scripts.run_matched_twitter import _forecast_deadline


def test_macro_controls_pin_single_source_and_exact_evidence_cutoff():
    event = json.loads((FIXTURE / "events.json").read_bytes())["events"][0]
    config = config_for(event)
    settings = ForecastConfig.from_simulation_config(config)
    source, = event["sources"]
    assert settings.as_of == event["source_cutoff_at"]
    assert settings.sources == {0: (source["source_id"], source["post"])}
    assert _forecast_deadline(config, None, False, local_model=ollama.MODEL) is None
    config["event_config"]["initial_posts"][0]["content"] += " altered"
    with pytest.raises(ValueError, match="frozen benchmark evidence"):
        _forecast_deadline(config, None, False, local_model=ollama.MODEL)


def test_hosted_macro_controls_require_the_frozen_qwen_model():
    event = json.loads((FIXTURE / "events.json").read_bytes())["events"][0]
    config = config_for(event, model=HOSTED_MODEL)
    assert _forecast_deadline(config, SimpleNamespace(model=HOSTED_MODEL), False) is None
    with pytest.raises(ValueError, match="frozen OpenRouter model"):
        _forecast_deadline(config, SimpleNamespace(model="different"), False)


def test_macro_world_can_start_from_the_same_six_control_ballots():
    event = json.loads((FIXTURE / "events.json").read_bytes())["events"][0]
    priors = dict(zip(PROFILES, (0.11, 0.2, 0.33, 0.4, 0.55, 0.6), strict=True))
    scenario = compile_scenario(event, starting_priors=priors)
    assert {name: row["prior_yes"] for name, row in scenario["actors"].items()} == priors
    assert scenario["provenance"] == compile_scenario(event)["provenance"]
    with pytest.raises(ValueError, match="all six"):
        compile_scenario(event, starting_priors={"reporter": 0.11})


def test_quote_selection_excludes_future_stale_and_one_sided_prices():
    def candle(end, bid, ask):
        return {"end_period_ts": end, "yes_bid": {"close": bid}, "yes_ask": {"close": ask}}

    cutoff = 200000
    rows = [candle(cutoff + 3600, "0.5", "0.6"), candle(cutoff, "0.5", "1.0"),
            candle(cutoff - 3600, "0.3", "0.5"), candle(cutoff - 90000, "0.5", "0.6")]
    assert quote_at(rows, cutoff) == {"hour_ended_at": cutoff - 3600, "bid": 0.3, "ask": 0.5}


def test_market_comparison_uses_matched_contracts_and_rejects_outcome_leakage():
    def sample(ticker):
        return {"event_id": ticker, "source_cutoff_at": "2026-01-02T00:00:00Z",
                "forecast_deadline_at": "2026-01-02T13:29:00Z", "jobs_verified": 4,
                "forecast_range": {"min": 0.7, "max": 0.7},
                "probability_yes": {"ensemble": 0.7, "source_only": 0.7, "first_future": 0.7, "starting_prior": 0.5}}

    forecasts = [sample("quoted"), sample("unquoted")]
    labeled = [{"event_id": row["event_id"], "outcome": y, "settled_at": "2026-01-02T15:00:00Z",
                "first_released_on": "2026-01-02", "quote": quote}
               for row, y, quote in zip(forecasts, (1, 0), (
                   {"hour_ended_at": 1767312000, "bid": 0.7, "ask": 0.9}, None), strict=True)]
    summary = metrics(score(forecasts, labeled))
    assert summary["mean_brier"]["ensemble"] == pytest.approx(0.29)
    assert summary["market_comparison"]["events"] == 1
    assert summary["market_comparison"]["mean_brier"] == pytest.approx({"ensemble": 0.09, "kalshi_midpoint": 0.04})

    labeled[0]["first_released_on"] = "2026-01-01"
    with pytest.raises(ValueError, match="previously released"):
        score(forecasts, labeled)
