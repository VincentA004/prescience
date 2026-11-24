"""Empirical threshold forecasts from a dated historical reference class."""

import csv
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

CLAIMS_RELEASE = re.compile(
    r"\b(?:The )?advance (?:seasonally adjusted )?count for the week ending "
    r"([A-Za-z]+ \d{1,2}) was ([\d,]+)\b",
)
CLAIMS_RULE = re.compile(
    r"^If there are at least ([\d,]+) initial jobless claims for the week ending "
    r"([A-Za-z]+ \d{1,2}, \d{4}), then the market resolves to Yes\.",
)
MONTHS = "January February March April May June July August September October November December".split()


def _week(text: str, year: int) -> date:
    month, day = text.split()
    matches = [i for i, name in enumerate(MONTHS, 1) if name.startswith(month)]
    if len(matches) != 1:
        raise ValueError("Expected an unambiguous calendar month")
    return date(year, matches[0], int(day))


@dataclass(frozen=True)
class WeeklyClaims:
    """Use one-week empirical changes from a fixed ALFRED vintage."""

    vintage: date
    changes: tuple[int, ...]

    @classmethod
    def load(cls, path: Path, vintage: date) -> "WeeklyClaims":
        column = "ICSA_" + vintage.strftime("%Y%m%d")
        with path.open(newline="") as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames != ["observation_date", column]:
                raise ValueError("Expected weekly claims from the requested ALFRED vintage")
            records = [(date.fromisoformat(row["observation_date"]), int(row[column])) for row in rows]
        if (len(records) < 53 or any(not 0 < value or week >= vintage or week.weekday() != 5
                                    for week, value in records)
                or any(after - before != timedelta(days=7)
                       for (before, _), (after, _) in zip(records, records[1:]))):
            raise ValueError("Expected at least one year of consecutive weekly values available before the vintage")
        return cls(vintage, tuple(after - before for (_, before), (_, after) in zip(records, records[1:])))

    def estimate(self, latest: int, threshold: int) -> float:
        matches = sum(latest + change >= threshold for change in self.changes)
        return (matches + 0.5) / (len(self.changes) + 1)


def claims_evidence(event: dict) -> tuple[str, int, int]:
    rule = CLAIMS_RULE.match(event["settlement_rule"])
    if rule is None:
        raise ValueError("Expected an at-least threshold for weekly initial claims")
    period, year = rule[2].split(", ")
    target = _week(period, int(year))
    cutoff = date.fromisoformat(event["source_cutoff_at"][:10])
    matches = []
    for source in event["sources"]:
        if source["publisher"] != "U.S. Department of Labor":
            continue
        published = date.fromisoformat(source["published_on"])
        value = CLAIMS_RELEASE.search(source["post"])
        if value is None or published >= cutoff:
            continue
        observed = _week(value[1], published.year)
        if observed > published:
            observed = _week(value[1], published.year - 1)
        if target - observed == timedelta(days=7) and timedelta(days=0) < published - observed <= timedelta(days=8):
            matches.append((source["source_id"], int(value[2].replace(",", "")), int(rule[1].replace(",", ""))))
    if len(matches) != 1:
        raise ValueError("Expected one observed, directly comparable prior-week release")
    return matches[0]
