from datetime import date, timedelta

import pytest

from app.prescience.forecast_update import ForecastBelief, ForecastUpdateSettings
from app.prescience.reference_class import WeeklyClaims, claims_evidence


def test_vintage_forecast_uses_inclusive_cutoff_and_historical_changes(tmp_path):
    path = tmp_path / "claims.csv"
    start = date(2023, 1, 7)
    rows = ["observation_date,ICSA_20241231"]
    for index in range(53):
        rows.append(f"{start + timedelta(weeks=index)},{201000 if index % 2 else 200000}")
    path.write_text("\n".join(rows))
    model = WeeklyClaims.load(path, date(2024, 12, 31))
    assert model.estimate(200000, 201000) == 0.5
    assert model.estimate(200000, 202000) == pytest.approx(0.5 / 53)
    with pytest.raises(ValueError, match="requested ALFRED vintage"):
        WeeklyClaims.load(path, date(2024, 12, 30))


def test_claims_evidence_checks_the_release_date_measure_and_exact_week():
    prior = {"source_id": "prior", "publisher": "U.S. Department of Labor", "published_on": "2026-01-01",
             "post": "The advance count for the week ending December 27 was 194,000, seasonally adjusted."}
    future = {**prior, "source_id": "future", "published_on": "2026-01-08",
              "post": "The advance count for the week ending January 3 was 200,000, seasonally adjusted."}
    event = {"settlement_rule": "If there are at least 200,000 initial jobless claims for the week ending "
                                "Jan 3, 2026, then the market resolves to Yes.",
             "source_cutoff_at": "2026-01-08T13:25:00Z", "sources": [prior, future]}
    assert claims_evidence(event) == ("prior", 194000, 200000)
    with pytest.raises(ValueError, match="directly comparable prior-week"):
        claims_evidence({**event, "sources": [future]})


def test_observed_model_assessment_uses_the_direct_channel_even_for_skeptical_actors():
    config = {"prior_floor": 0, "update_rate": 1, "peer_weights": {"0": 0, "1": 1}, "sources": {
        "claims": {"probability_yes": 0.2, "reference_probability_yes": None, "channel": "direct", "confidence": 1},
    }}
    settings = ForecastUpdateSettings.from_config(config, {"claims": ("event", "release")})
    a = ForecastBelief(settings, 0.5, (), actor_id=0)
    b = ForecastBelief(settings, 0.5, ("claims",), actor_id=1)
    assert a.probability == b.probability == 0.5
    assert a.observe(["claims", "claims"])["state"]["probability_yes"] == pytest.approx(0.2)
    assert b.observe(["claims"])["state"]["probability_yes"] == 0.5
