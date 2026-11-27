from datetime import date
from decimal import Decimal
from hashlib import sha256

import pytest

from app.prescience.macro_forecast import HistoricalCase, ThresholdDistribution, market_evidence
from app.prescience.world_simulation import WorldSimulation
from scripts.benchmark_world_validation import NETWORK, compile_scenario


def test_threshold_distribution_uses_the_contracts_reported_precision():
    history = [HistoricalCase(date(2020, 1, 1), date(2020, 2, 1), 0.2, 0.2)] * 60
    forecast = ThresholdDistribution.fit(history, conditioned=True)
    assert forecast.probability(0.4, Decimal("0.1")) == pytest.approx(60.5 / 61)
    assert forecast.probability(0.4, Decimal("0.2")) == pytest.approx(0.5 / 61)


def test_cpi_signal_requires_the_actual_prior_month_and_dated_monthly_value():
    report = {"source_id": "cpi-oct", "title": "October 2026 consumer price index", "publisher": "BLS",
              "published_on": "2026-11-10", "post": "Seasonally adjusted headline CPI fell 0.4% in October."}
    event = {"kalshi_series_ticker": "KXCPI", "source_cutoff_at": "2026-11-25T19:00:00Z",
             "settlement_rule": "If the Consumer Price Index (CPI) increases by more than 0.1% (single-decimal) "
                                "in November 2026, then the market resolves to Yes.", "sources": [report]}
    estimate = market_evidence(event)
    assert (estimate.source_id, estimate.signal, estimate.threshold) == ("cpi-oct", -0.4, Decimal("0.1"))
    report["post"] = "Headline CPI increased 2.5% year over year."
    assert market_evidence(event) is None
    report["post"] = "Headline CPI was unchanged year over year."
    assert market_evidence(event) is None
    report["post"] = "Headline CPI was unchanged month to month."
    assert market_evidence(event).signal == 0.0
    report.update(post="Headline CPI fell 0.4% in October.", published_on="2026-11-26")
    assert market_evidence(event) is None


@pytest.mark.asyncio
async def test_market_world_uses_packaged_calibration_by_default():
    key = "cpi-oct"
    post = "Seasonally adjusted headline CPI rose 0.4% in October."
    event = {"event_id": "CPI-November", "kalshi_series_ticker": "KXCPI", "question": "Will CPI rise above 0.1%?",
             "source_cutoff_at": "2026-11-25T19:00:00Z", "forecast_deadline_at": "2026-12-10T13:29:00Z",
             "settlement_rule": "If the Consumer Price Index (CPI) increases by more than 0.1% (single-decimal) "
                                "in November 2026, then the market resolves to Yes.",
             "sources": [{"source_id": key, "title": "October 2026 consumer price index", "publisher": "BLS",
                          "published_on": "2026-11-10", "post": post, "sha256": sha256(post.encode()).hexdigest()}]}
    roster = [{"username": actor, "description": actor} for actor in NETWORK]
    ballots = {index: {"probability_yes": 0.4, "supporting_observation_ids": [key] if index == 0 else [],
                       "observed_sources": [{"observation_id": key}] if index == 0 else []}
               for index in range(len(roster))}
    cached = {"prior": {"probability_yes": 0.4}, "sources": {key: {"probability_yes": 0.5}}}
    scenario = compile_scenario(event, roster, ballots, cached, {key: {"relevance": 2}}, None, [],
                                dict.fromkeys(NETWORK, 0.65), 1904)
    receipt = scenario["provenance"]["quantitative_evidence"]
    assert receipt["model"] == "conditioned"
    assert receipt["probability_yes"] == pytest.approx(0.7265372168284789)
    assert receipt["calibration_sha256"]
    world = WorldSimulation.from_scenario(scenario)
    report = await world.step()
    assert report["event_forecast"]["direct_source_id"] == key
    assert report["probability_yes"] == receipt["probability_yes"]

    other = compile_scenario({**event, "kalshi_series_ticker": "KXOTHER"}, roster, ballots, cached,
                             {key: {"relevance": 2}}, None, [], dict.fromkeys(NETWORK, 0.65), 1904)
    assert "quantitative_evidence" not in other["provenance"]
    assert other["event_forecast"]["baseline_source_id"] is None
