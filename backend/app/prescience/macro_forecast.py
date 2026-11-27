"""Convert point-in-time release evidence into probabilities of published thresholds."""

import csv
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from functools import cache
from hashlib import sha256
from importlib.resources import files
from math import isfinite
from pathlib import Path
from statistics import fmean

MONTHS = "January February March April May June July August September October November December".split()
MONTH_PATTERN = "(" + "|".join(MONTHS) + r") (\d{4})"
RATE = r"(-?\d+(?:\.\d+)?)%"
MONTHLY_CHANGE = rf"(?:(rose|increased|fell|declined|decreased)\s+{RATE}|was unchanged(?=\s+month to month))"
FIRST_RELEASES = {"unemployment": "UNRATE", "headline_cpi": "CPIAUCSL",
                  "core_pce": "PCEPILFE", "core_cpi": "CPILFESL"}
RULES = {
    "KXU3": ("unemployment", rf"is above {RATE} in {MONTH_PATTERN},"),
    "KXCPI": ("headline_cpi", rf"increases by more than {RATE} \(single-decimal\) in {MONTH_PATTERN},"),
    "KXPCECORE": ("core_pce", rf"is above {RATE} in {MONTH_PATTERN} according to the Bureau of Economic Analysis"),
}
MODEL_FILE = "macro_calibration.json"


def previous_month(month):
    return (month - timedelta(days=1)).replace(day=1)


def rounded(value):
    return Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Release:
    month: date
    published: date
    value: float


def load_releases(root: Path) -> dict[str, dict[date, Release]]:
    result = {}
    for family, series in FIRST_RELEASES.items():
        suffix = "initial" if series == "UNRATE" else "initial-change"
        with (root / f"{series}-{suffix}.csv").open(newline="") as stream:
            rows = {}
            for row in csv.DictReader(stream):
                month = date.fromisoformat(row["period_start_date"])
                published = date.fromisoformat(row["realtime_start_date"])
                if series == "UNRATE" and row[series] in ("", "."):
                    continue
                value = float(row[series]) if series == "UNRATE" else (
                    100 * (float(row["current_index"]) / float(row["previous_index"]) - 1)
                )
                if month in rows or month.day != 1 or published <= month or not isfinite(value):
                    raise ValueError(f"Unexpected monthly release record for {series}/{month}")
                rows[month] = Release(month, published, float(rounded(value)))
            result[family] = rows
    return result


@dataclass(frozen=True)
class HistoricalCase:
    month: date
    published: date
    signal: float
    value: float


def historical_cases(releases, family):
    for month, observation in sorted(releases[family].items()):
        if family == "core_pce":
            previous = releases["core_cpi"].get(month)
        else:
            previous = releases[family].get(previous_month(month))
        if previous is not None and previous.published < observation.published:
            value = observation.value - previous.value if family == "unemployment" else observation.value
            yield HistoricalCase(month, observation.published, previous.value, value)


@dataclass(frozen=True)
class ThresholdDistribution:
    mean_signal: float
    mean_value: float
    slope: float
    residuals: tuple[float, ...]

    @classmethod
    def fit(cls, rows, *, conditioned):
        if len(rows) < 60:
            raise ValueError("A threshold distribution needs five years of past comparable releases")
        x, y = fmean(row.signal for row in rows), fmean(row.value for row in rows)
        centered = [(row.signal - x, row.value - y) for row in rows]
        variance = sum(a * a for a, _ in centered)
        slope = sum(a * b for a, b in centered) / (1.15 * variance) if conditioned and variance else 0.0
        return cls(x, y, slope, tuple(b - a * slope for a, b in centered))

    def probability(self, signal, threshold, *, offset=0.0):
        location = offset + self.mean_value + self.slope * (signal - self.mean_signal)
        wins = sum(rounded(location + residual) > threshold for residual in self.residuals)
        return (wins + 0.5) / (len(self.residuals) + 1)


@dataclass(frozen=True)
class MarketEvidence:
    family: str
    source_id: str
    signal: float
    threshold: Decimal
    month: date

    def probability(self, distribution: ThresholdDistribution) -> float:
        offset = self.signal if self.family == "unemployment" else 0.0
        return distribution.probability(self.signal, self.threshold, offset=offset)

    def receipt(self, *, model, training_releases):
        return {"source_id": self.source_id, "observed": self.signal, "training_releases": training_releases,
                "model": model, "threshold": str(self.threshold)}


def market_evidence(event) -> MarketEvidence | None:
    rule = RULES.get(event["kalshi_series_ticker"])
    if rule is None:
        return None
    family, pattern = rule
    settlement = event["settlement_rule"]
    if family == "core_pce" and not ("month-over-month" in settlement and "excluding food and energy" in settlement):
        return None
    match = re.search(pattern, settlement)
    if match is None:
        return None
    bound, month_name, year = match.groups()
    month = date(int(year), MONTHS.index(month_name) + 1, 1)
    origin = month if family == "core_pce" else previous_month(month)
    cutoff = date.fromisoformat(event["source_cutoff_at"][:10])
    candidates = []
    for source in event["sources"]:
        published = date.fromisoformat(source["published_on"])
        if source["publisher"] != "BLS" or not origin <= published < cutoff or (
            published - origin > timedelta(days=55)
        ) or f"{MONTHS[origin.month - 1]} {origin.year}" not in source["title"]:
            continue
        if family == "unemployment":
            prefix = "" if "employment situation" in source["title"].casefold() else "national "
            phrase = rf"\b{prefix}unemployment rate\s+(?:was|at|rose to|fell to)\s+{RATE}"
        elif family == "headline_cpi":
            phrase = rf"\b(?:headline CPI|CPI)\s+{MONTHLY_CHANGE}"
            if "consumer price index" not in source["title"].casefold():
                continue
        else:
            phrase = rf"\bCPI excluding food and energy\s+{MONTHLY_CHANGE}\s+month to month"
            if "consumer price index" not in source["title"].casefold():
                continue
        measurement = re.search(phrase, source["post"], re.IGNORECASE)
        if measurement is not None:
            if family == "unemployment":
                value = float(measurement[1])
            else:
                value = float(measurement[2]) if measurement[2] is not None else 0.0
                if measurement[1] and measurement[1].casefold() in {"fell", "declined", "decreased"}:
                    value = -abs(value)
            trailing = source["post"][measurement.end():].lstrip().casefold()
            if family == "headline_cpi" and trailing.startswith(("year", "over the year", "over the last 12")):
                continue
            candidates.append(MarketEvidence(family, source["source_id"], value, Decimal(bound), month))
    return candidates[0] if len(candidates) == 1 else None


def apply_quantitative_evidence(scenario, evidence, estimate, receipt):
    candidate = deepcopy(scenario)
    source = next(row for row in candidate["evidence"] if row["id"] == evidence.source_id)
    source.update(probability_yes=estimate, confidence=1.0, reference_probability_yes=None)
    candidate["event_forecast"].update(baseline_source_id=evidence.source_id, anchor_requires_attention=True)
    candidate.setdefault("provenance", {})["quantitative_evidence"] = receipt
    return candidate


@cache
def _calibration():
    raw = files(__package__).joinpath(MODEL_FILE).read_bytes()
    artifact = json.loads(raw)
    if artifact["version"] != 1:
        raise ValueError("Unsupported macro forecast calibration")
    return artifact["families"], sha256(raw).hexdigest()


def apply_market_forecast(scenario, event):
    """Use the validated calibration when a matching pre-cutoff release is available."""
    evidence = market_evidence(event)
    if evidence is None:
        return scenario
    families, digest = _calibration()
    family = families[evidence.family]
    if (date.fromisoformat(event["source_cutoff_at"][:10]) <= date.fromisoformat(family["last_published"])
            or evidence.month <= date.fromisoformat(family["last_observation_month"])):
        return scenario
    article = next(row for row in event["sources"] if row["source_id"] == evidence.source_id)
    source = next(row for row in scenario["evidence"] if row["id"] == evidence.source_id)
    if sha256(article["post"].encode()).hexdigest() != article["sha256"] or source["content"] != article["post"]:
        raise ValueError("Numerical forecast source does not match the frozen evidence")
    parameters = family["distribution"]
    distribution = ThresholdDistribution(parameters["mean_signal"], parameters["mean_value"],
                                         parameters["slope"], tuple(parameters["residuals"]))
    estimate = evidence.probability(distribution)
    receipt = evidence.receipt(model=family["model"], training_releases=len(distribution.residuals))
    receipt.update(calibration_sha256=digest, probability_yes=estimate)
    return apply_quantitative_evidence(scenario, evidence, estimate, receipt)
