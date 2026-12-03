"""Seeded synthetic personas and frozen LLM judgments for reproducible futures."""

import json
from datetime import timedelta
from math import isfinite
from random import Random
from zoneinfo import ZoneInfo

from .persona_variants import PROFILE_VARIANTS
from .round_journal import fingerprint

TRAIT_PIN_LIMITS = {
    "sharing_probability": (0, 1),
    "exploration": (0, 1),
    "reaction_intensity": (.7, 1.3),
}


def validate_trait_pins(pins):
    if not isinstance(pins, dict) or pins.keys() - TRAIT_PIN_LIMITS.keys():
        raise ValueError("Invalid persona trait pins")
    for key, value in pins.items():
        lo, hi = TRAIT_PIN_LIMITS[key]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"Pin {key} between {lo:g} and {hi:g}")


def future_traits(persona, seed, actor):
    """Use separate streams so an edit to one trait cannot reroll the others."""
    def draw(field, low, high):
        return seeded_rng("persona-trait", seed, actor, field).uniform(low, high)

    return {
        "sharing_probability": max(0.0, min(1.0, persona["sharing_probability"] + draw("speak", -.09, .09))),
        "exploration": draw("explore", 0, 1),
        "reaction_intensity": draw("reaction", .7, 1.3),
        "delay": persona["repost_delay"] if "repost_delay" in persona else 1 + int(draw("delay", 0, 1) < .22),
        **persona.get("trait_pins", {}),
    }


def attention_slots(persona, traits, briefing_at, tick, base_slots):
    hour = (briefing_at + timedelta(hours=2 * (tick - 1))).astimezone(ZoneInfo(persona["timezone"])).hour
    on_shift = (hour - persona["shift_start"]) % 24 < 9
    return base_slots + int(on_shift and traits["exploration"] > .84)

# Fictional profiles. Geography describes working hours and access, not personality.
TEMPLATES = (
    ("reporter", "Release desk editor", "Washington, DC", "America/New_York", "Verifies official tables before publishing and prioritizes nationally representative releases."),
    ("labor", "Labor economist", "Chicago", "America/Chicago", "Studies hiring freezes, vacancies, quits and the gaps between household and employer surveys."),
    ("prices", "Retail pricing analyst", "Atlanta", "America/New_York", "Tracks sticky shelf prices, freight costs and the difference between temporary promotions and lasting cuts."),
    ("producer", "Manufacturing procurement lead", "Detroit", "America/Detroit", "Follows purchase orders and supplier quotes and has seen factory slowdowns reach payrolls late."),
    ("markets", "Rates strategist", "New York", "America/New_York", "Studies inflation surprises and knows individual indicators can be noisy and revised."),
    ("editor", "Economics editor", "Los Angeles", "America/Los_Angeles", "Works a morning shift and waits for corroboration before forwarding a strong claim."),
    ("smallbiz", "Small-business researcher", "Austin", "America/Chicago", "Interviewed owners about rent, wage pressure and the seasonal variation in filling vacancies."),
    ("policy", "Monetary-policy researcher", "Boston", "America/New_York", "Studies persistence in service prices and separates changes in components from broad trends."),
    ("trade", "Trade economist", "London", "Europe/London", "Tracks shipping prices and import demand and tends to check whether domestic surveys agree."),
    ("consumer", "Consumer credit analyst", "Toronto", "America/Toronto", "Follows household credit stress and distinguishes current consumer resilience from deteriorating margins."),
    ("union", "Labor newsletter editor", "Mexico City", "America/Mexico_City", "Reads employment releases carefully and watches hours worked as a precursor to changes in employment."),
    ("industrial", "Industrial sector correspondent", "São Paulo", "America/Sao_Paulo", "Covers factory output and emphasizes the difference between local supplier stories and official statistics."),
    ("data", "Statistical methods reviewer", "Dublin", "Europe/Dublin", "Checks release definitions, rounding and revisions. Distrusts forecasts built from one vivid anecdote."),
    ("logistics", "Logistics demand analyst", "Singapore", "Asia/Singapore", "Tracks freight volumes and notices supply shifts sooner than broader demand changes."),
    ("services", "Services-sector researcher", "Accra", "Africa/Accra", "Studies labor-intensive service firms and looks for corroboration across independent surveys."),
    ("macro", "Macro research associate", "Seoul", "Asia/Seoul", "Compares survey and hard-data releases and considers how base effects can distort apparent momentum."),
)

FAMILY_QUESTIONS = {
    "headline_cpi": "Will US seasonally adjusted headline CPI rise more than 0.2% month over month?",
    "core_pce": "Will US core PCE rise more than 0.2% month over month?",
    "unemployment": "Will the US seasonally adjusted unemployment rate exceed 4.2%?",
}
ROSTER_VERSION = 2


def seeded_rng(*parts):
    return Random(int(fingerprint(list(parts))[:16], 16))


def make_roster(master_seed, count=16, *, version=ROSTER_VERSION):
    """Choose one fictional profile per selected role, always including the forecaster."""
    if type(master_seed) is not int or type(count) is not int or not 2 <= count <= len(TEMPLATES):
        raise ValueError("Use an integer master seed and between 2 and 16 personas")
    if type(version) is not int or version not in (1, ROSTER_VERSION):
        raise ValueError("Unsupported persona roster version")
    ranked = seeded_rng("roster", master_seed).sample(TEMPLATES[1:], count - 1)
    roster = {}
    for actor, role, city, timezone, background in (TEMPLATES[0], *ranked):
        if version == ROSTER_VERSION:
            variants = ((city, timezone, background), *PROFILE_VARIANTS[actor])
            index = seeded_rng("profile-variant", master_seed, actor).randrange(len(variants))
            city, timezone, background = variants[index]
        rng = seeded_rng("identity", master_seed, actor)
        roster[actor] = {
            "role": role, "city": city, "timezone": timezone, "background": background,
            "experience_years": rng.randint(5, 20), "shift_start": rng.randint(6, 9),
            "discussion_style": rng.choice(("cautious", "direct", "collaborative")),
            "sharing_probability": round(rng.uniform(.72, .96), 3),
        }
        if version == ROSTER_VERSION:
            roster[actor]["profile_id"] = f"{actor}-{index + 1}"
    return roster


def validate_judgments(rows, roster):
    if not isinstance(rows, list) or len(rows) != len(roster):
        raise ValueError("Expected exactly one LLM judgment per actor")
    judgments = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"actor", "probability_yes", "rationale", "watch_for"}:
            raise ValueError("Invalid persona judgment fields")
        actor, prior = row["actor"], row["probability_yes"]
        if (not isinstance(actor, str) or actor not in roster or actor in judgments
                or type(prior) not in (int, float) or not isfinite(prior) or not .01 <= prior <= .99
                or any(not isinstance(row[key], str) or not 0 < len(row[key].strip()) <= 220
                       for key in ("rationale", "watch_for"))):
            raise ValueError("Invalid or duplicate persona judgment")
        judgments[actor] = {key: row[key] for key in ("probability_yes", "rationale", "watch_for")}
    return judgments


def judgment_messages(family, historical_probability, roster, *, full_profile, feedback=None):
    profiles = [{"actor": actor, **{key: persona[key] for key in
                (("role", "city", "background", "experience_years", "discussion_style") if full_profile else ("role",))}}
                for actor, persona in roster.items()]
    context = {
        "question": FAMILY_QUESTIONS[family], "briefing": {"historical_base_rate": historical_probability,
        "settlement": "A strict threshold after rounding the release to one decimal place."},
        "profiles": profiles,
    }
    if feedback:
        context["format_feedback"] = feedback
    return [
        {"role": "system", "content": "Simulate each listed analyst independently before they receive any event data. "
         "The reference month is deliberately unspecified. Use only the supplied role or persona and historical base "
         "rate, and make no claims about actual releases. Start near the base rate unless the given profile justifies "
         "a different assessment. Return a JSON object with a judgments array in input order. Each judgment must have "
         "actor (exact ID), probability_yes (number from .01 to .99), rationale and watch_for (each 5–12 words)."},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]
