"""Apply cached language-model readings to persona state and bounded actions."""

from .persona import FAMILY_QUESTIONS
from .round_journal import fingerprint

LENSES = {
    "measurement": "Data reviewer: checks definitions, comparability and independent confirmation.",
    "households": "Household and labor researcher: watches wages, job security, demand and services.",
    "supply": "Supply specialist: watches input prices, production, freight and pass-through.",
    "policy": "Macro and policy analyst: watches persistent inflation, expectations and broad corroboration.",
}
ROLES = {
    "measurement": {"data", "reporter", "editor", "macro"},
    "households": {"labor", "consumer", "union", "services", "smallbiz"},
    "supply": {"producer", "trade", "industrial", "logistics"},
}
TOPICS = ("prices", "jobs", "production", "regional", "none")
STANCE = {"against": -1, "mixed": 0, "for": 1}
PROTOCOL = 2


def valid_readings(rows):
    return (isinstance(rows, dict) and rows.keys() == LENSES.keys()
            and all(isinstance(row, dict) and row.keys() == {"stance", "share", "search", "reason"}
                    and row["stance"] in tuple(STANCE) and row["search"] in TOPICS
                    and type(row["share"]) is int and 0 <= row["share"] <= 2
                    and isinstance(row["reason"], str) and 0 < len(row["reason"].strip()) <= 120
                    for row in rows.values()))


def source_topic(source):
    if source.startswith(("bls-core_cpi", "bls-headline_cpi", "bls-ppi", "bea-core-pce")):
        return "prices"
    if source.startswith("bls-unemployment"):
        return "jobs"
    if source.startswith("fed-g17"):
        return "production"
    if source.startswith("fed-beige"):
        return "regional"
    return "none"


def prompt_key(family, topic, text):
    return fingerprint([PROTOCOL, FAMILY_QUESTIONS[family], LENSES, topic, text])


def attach_readings(scenario, family, cached):
    book = {row["id"]: cached[prompt_key(family, source_topic(row["id"]), row["content"])]
            for row in scenario["evidence"]}
    return scenario | {"evidence_interpretations": book}


def readings_for(book, actor):
    lens = next((lens for lens, roles in ROLES.items() if actor in roles), "policy")
    return {source: readings[lens] for source, readings in book.items()}


def mental_state(previous, readings, new, intensity):
    if not new:
        return previous
    weights = {source: 1 + readings[source]["share"] for source in new}
    direction = sum(weights[source] * STANCE[readings[source]["stance"]] for source in new) / sum(weights.values())
    # Scale how much new claims move qualitative state. Preserve unresolved
    # context between reads, and keep the numerical forecast independent.
    revised = previous["direction"] + .5 * intensity * (direction - previous["direction"])
    follow_up = max(new, key=lambda source: (readings[source]["share"], source))
    return {"direction": round(revised, 6), "follow_up": readings[follow_up]["search"]}
