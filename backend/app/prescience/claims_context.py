"""Point-in-time weekly claims estimates from financial volatility and the reporting calendar."""

import csv
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cache
from math import log
from pathlib import Path

import numpy as np
from dateutil.easter import easter

from .reference_class import WeeklyClaims

VIX_URL = "https://www.cboe.com/tradable-products/vix/vix-historical-data/"
HOLIDAYS_URL = "https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/"
WEEK = timedelta(days=7)


def observed(day):
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def weekday_of_month(year, month, weekday, index):
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (index - 1))


@cache
def federal_holidays(year):
    fixed = [(1, 1), (7, 4), (11, 11), (12, 25)]
    if year >= 2021:
        fixed.append((6, 19))
    memorial = date(year, 5, 31)
    return frozenset([
        *(observed(date(year, month, day)) for month, day in fixed),
        observed(date(year + 1, 1, 1)),
        weekday_of_month(year, 1, 0, 3), weekday_of_month(year, 2, 0, 3),
        memorial - timedelta(days=memorial.weekday()), weekday_of_month(year, 9, 0, 1),
        weekday_of_month(year, 10, 0, 2), weekday_of_month(year, 11, 3, 4),
    ])


def holiday_week(week_ending):
    holidays = federal_holidays(week_ending.year) | federal_holidays(week_ending.year - 1)
    return any(week_ending - timedelta(days=days) in holidays for days in range(1, 6))


@cache
def exchange_holidays(year):
    memorial = date(year, 5, 31)
    new_year = date(year, 1, 1)
    closed = {
        observed(date(year, 7, 4)), observed(date(year, 12, 25)),
        weekday_of_month(year, 1, 0, 3), weekday_of_month(year, 2, 0, 3),
        easter(year) - timedelta(days=2), memorial - timedelta(days=memorial.weekday()),
        weekday_of_month(year, 9, 0, 1), weekday_of_month(year, 11, 3, 4),
    }
    if new_year.weekday() != 5:
        closed.add(observed(new_year))
    if year >= 2022:
        closed.add(observed(date(year, 6, 19)))
    return frozenset(closed)


@dataclass(frozen=True)
class ClaimsContext:
    reference: WeeklyClaims
    closes: dict[date, float]
    close_dates: tuple[date, ...]
    center: tuple[float, ...]
    coefficients: tuple[float, ...]
    training_weeks: int

    @classmethod
    def fit(cls, claims: Path, volatility: Path, vintage: date):
        reference = WeeklyClaims.load(claims, vintage)
        column = "ICSA_" + vintage.strftime("%Y%m%d")
        with claims.open(newline="") as stream:
            rows = [(date.fromisoformat(row["observation_date"]), int(row[column])) for row in csv.DictReader(stream)]
        with volatility.open(newline="") as stream:
            closes = {}
            for row in csv.DictReader(stream):
                day = datetime.strptime(row["DATE"], "%m/%d/%Y").date()
                close = float(row["CLOSE"])
                if day.weekday() >= 5 or day in exchange_holidays(day.year):
                    continue
                if day in closes or not 0 < close < 200:
                    raise ValueError("Expected one valid Cboe close per session")
                closes[day] = close
        dates = tuple(sorted(closes))
        features = []
        changes = []
        for (prior, before), (target, after) in zip(rows, rows[1:]):
            # Only train on weeks whose reports were already available at the dated vintage.
            if target + timedelta(days=6) > vintage:
                continue
            numbers, _ = cls.features(closes, dates, target)
            features.append(numbers)
            changes.append(max(-30.0, min(30.0, (after - before) / 1000)))
        if len(features) < 104:
            raise ValueError("Need at least two years of eligible claims training weeks")
        matrix = np.asarray(features)
        center = matrix.mean(axis=0)
        centered = matrix - center
        # Fixed shrinkage protects rare holiday weeks and unusually large one-week moves.
        penalties = np.diag(np.maximum((centered ** 2).sum(axis=0) * 0.25, 1.0))
        coefficients = np.linalg.solve(centered.T @ centered + penalties, centered.T @ changes)
        return cls(reference, closes, dates, tuple(center.tolist()), tuple(coefficients.tolist()), len(features))

    @staticmethod
    def features(closes, dates, target, *, cutoff=None):
        if target.weekday() != 5:
            raise ValueError("Weekly claims observation dates must be Saturdays")
        sessions = []
        for week in (target - WEEK, target):
            last_day = min(week, cutoff) if cutoff is not None else week
            position = bisect_right(dates, last_day - timedelta(days=1))
            if not position or week - dates[position - 1] > timedelta(days=5):
                raise ValueError(f"No dated market close for week ending {week}")
            sessions.append(dates[position - 1])
        before, current = sessions
        change = max(-0.5, min(0.5, log(closes[current] / closes[before])))
        return (change, float(holiday_week(target)), float(holiday_week(target - WEEK))), tuple(sessions)

    def estimate(self, target, cutoff, latest, threshold):
        if cutoff <= self.reference.vintage or target <= self.reference.vintage:
            raise ValueError("The calibration vintage must predate the forecast and target")
        values, sessions = self.features(self.closes, self.close_dates, target, cutoff=cutoff)
        first, last = sessions
        volatility, current_holiday, prior_holiday = [
            (value - mean) * coefficient
            for value, mean, coefficient in zip(values, self.center, self.coefficients, strict=True)
        ]

        def shifted(delta_in_thousands):
            adjustment = 1000 * round(delta_in_thousands)
            matches = sum(latest + adjustment + change >= threshold for change in self.reference.changes)
            return (matches + 0.5) / (len(self.reference.changes) + 1)

        return {
            "combined_probability_yes": shifted(volatility + current_holiday + prior_holiday),
            "sources": {
                "vix": {"origin": "Cboe", "url": VIX_URL, "probability_yes": shifted(volatility),
                        "available_on": last.isoformat(), "first_session": first.isoformat(),
                        "content": f"Cboe VIX closed at {self.closes[first]:.2f} on {first} and "
                                   f"{self.closes[last]:.2f} on {last}."},
                "calendar": {"origin": "U.S. Office of Personnel Management", "url": HOLIDAYS_URL,
                             "probability_yes": shifted(current_holiday + prior_holiday),
                             "content": f"Federal holiday in the workweek ending {target}: {bool(values[1])}. "
                                        f"Federal holiday in the preceding workweek: {bool(values[2])}."},
            },
        }
