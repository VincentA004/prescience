from datetime import date, timedelta

import pytest

from app.prescience.claims_context import ClaimsContext, exchange_holidays, holiday_week
from app.prescience.reference_class import WeeklyClaims
from scripts.validate_claims_signal import forecast, score


def test_paired_comparison_detects_numerical_skill_without_relay_skill():
    dates = [(date(2026, 1, 1) + timedelta(weeks=i)).isoformat() for i in range(21)]
    estimates = {"market": 0.5, "market_plus_direct": 0.625,
                 "market_plus_world": 0.625, "market_plus_no_relay": 0.625}
    forecasts = [{"event_id": day, "release_date": day, "probability_yes": estimates} for day in dates[1:]]
    outcomes = [{"event_id": day, "outcome": 1} for day in dates[1:]]
    result = score(forecasts, outcomes, dates)
    assert result["events"] == 20 and result["scheduled"] == 21
    comparisons = result["comparisons"]
    assert comparisons["incremental_over_market"]["mean_brier_gain"] == pytest.approx(0.109375)
    assert comparisons["incremental_over_market"]["paired_95_interval"] == pytest.approx([0.109375, 0.109375])
    assert comparisons["incremental_over_no_relay"] == {"mean_brier_gain": 0, "paired_95_interval": [0, 0]}

    with pytest.raises(ValueError, match="one outcome"):
        score(forecasts, outcomes[:-1], dates)


def test_calendar_and_market_sessions_treat_thanksgiving_separately():
    assert holiday_week(date(2026, 11, 28))
    assert date(2026, 11, 26) in exchange_holidays(2026)
    assert date(2026, 11, 27) not in exchange_holidays(2026)
    assert date(2026, 11, 11) not in exchange_holidays(2026)
    closes = {date(2026, 11, 20): 20.0, date(2026, 11, 25): 30.0, date(2026, 11, 27): 40.0}
    features, sessions = ClaimsContext.features(closes, tuple(closes), date(2026, 11, 28),
                                               cutoff=date(2026, 11, 27))
    assert sessions == (date(2026, 11, 20), date(2026, 11, 25))
    assert features == pytest.approx((0.405465, 1.0, 0.0))


@pytest.mark.asyncio
async def test_independent_evidence_is_reposted_and_no_repost_arm_has_same_source_inputs():
    reference = WeeklyClaims(date(2024, 12, 31), (-4000, -2000, 0, 2000, 4000))
    closes = {date(2026, 11, 20): 20.0, date(2026, 11, 25): 30.0}
    context = ClaimsContext(reference, closes, tuple(closes), (0, 0, 0), (5, -2, 1), 200)
    row = {"event_id": "synthetic-claims", "question": "Will claims reach 190,000?",
           "settlement_rule": "Yes at 190,000 or higher.", "week_ending": "2026-11-28",
           "source_cutoff_at": "2026-11-27T22:00:00Z", "forecast_deadline_at": "2026-12-03T13:29:00Z",
           "previous": {"claims": 189000}, "threshold": 190000, "market": 0.5}
    result = await forecast(row, reference, context=context)
    world = result["world_receipts"]["world"]
    no_reposts = result["world_receipts"]["no_relay"]
    assert world["reposts"] > 0 and no_reposts["reposts"] == 0
    assert {group["group"] for group in world["contributions"]} == {"vix", "calendar"}
    assert {group["group"] for group in no_reposts["contributions"]} == {"vix", "calendar"}
    assert all(len(group["proposals"]) == 1 for group in no_reposts["contributions"])
    assert any(len(group["proposals"]) > 1 for group in world["contributions"])
