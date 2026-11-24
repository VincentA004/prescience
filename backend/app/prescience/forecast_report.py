"""Publish saved forecasts and score them against a separate outcome record.

Place forecast_outcome.json alongside a simulation's forecast_ballots.json,
or at the root of a matched run. Set question and settlement_rule to the
saved forecast's values and outcome to the integer 1 (Yes) or 0 (No).
An absent outcome file leaves the question pending.
"""

import json
import re
from html import escape
from pathlib import Path

from .forecast import BALLOT_FILE, BALLOT_PHASES, summarize_ballots
from ..utils.locale import t

OUTCOME_FILE = "forecast_outcome.json"


def load_forecast(run_dir: Path) -> dict | None:
    """Snapshot a complete forecast using the probabilities already saved by the runner."""
    try:
        saved = json.loads((run_dir / BALLOT_FILE).read_text(encoding="utf-8"))
        if saved["status"] != "completed":
            return {"status": "unavailable"}
        question, rule = saved["question"], saved["settlement_rule"]
        if any(not isinstance(text, str) or not text.strip() for text in (question, rule)):
            raise ValueError("Invalid forecast question or settlement rule")
        phases = {}
        actor_ids = None
        for phase in BALLOT_PHASES:
            result = saved["phases"][phase]
            ballots = result["ballots"]
            actors = {row["actor_id"] for row in ballots}
            if (
                not actors or len(actors) != len(ballots)
                or any(type(actor) is not int or actor < 0 for actor in actors)
                or (actor_ids is not None and actors != actor_ids)
            ):
                raise ValueError("Invalid forecast ballot coverage")
            actor_ids = actors
            for row in ballots:
                probability = row["probability_yes"]
                if type(probability) not in (float, int) or not 0 <= probability <= 1 or type(row["prior_only"]) is not bool:
                    raise ValueError("Invalid forecast ballot")
            expected = summarize_ballots(ballots)
            if any(type(result[key]) is not type(value) or result[key] != value for key, value in expected.items()):
                raise ValueError("Forecast summary disagrees with saved ballots")
            phases[phase] = {key: result[key] for key in expected}
        return {"status": "completed", "question": question, "settlement_rule": rule, "phases": phases}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return {"status": "unavailable"}


def read_resolution(outcome_path: Path, *, question: str, settlement_rule: str) -> dict:
    """Load a separate outcome record bound to the forecast's question and rule."""
    resolution = {"status": "pending", "outcome": None}
    try:
        record = json.loads(outcome_path.read_text(encoding="utf-8"))
        outcome = record["outcome"]
        if type(outcome) is not int or outcome not in (0, 1):
            raise ValueError("Outcome must be the integer 0 or 1")
        if (record["question"], record["settlement_rule"]) != (question, settlement_rule):
            raise ValueError("Outcome record refers to a different forecast question or settlement rule")
        resolution = {"status": "resolved", "outcome": outcome}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        resolution["status"] = "invalid"
    return resolution


def binary_brier(probability_yes: float, outcome: int) -> float:
    return (probability_yes - outcome) ** 2


def score_forecast(forecast: dict, outcome_path: Path) -> dict:
    """Add binary Brier scores on the 0–1 convention, using the saved Yes probabilities."""
    if forecast["status"] != "completed":
        return forecast
    resolution = read_resolution(
        outcome_path, question=forecast["question"], settlement_rule=forecast["settlement_rule"],
    )
    outcome = resolution["outcome"]
    phases = {
        phase: {**summary, "brier_score": None if outcome is None else binary_brier(summary["probability_yes"], outcome)}
        for phase, summary in forecast["phases"].items()
    }
    return {**forecast, "resolution": resolution, "phases": phases}


def _markdown_text(value: str) -> str:
    text = escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#!|])", r"\\\1", text)


def forecast_markdown(forecast: dict) -> str:
    """Render report text independently of the model-written narrative."""
    labels = "step4.forecast."
    lines = [f"## {t(labels + 'title')}", ""]
    if forecast["status"] != "completed":
        return "\n".join([*lines, t(labels + "unavailable"), ""])

    resolution = forecast["resolution"]
    outcome = (
        "yes" if resolution["outcome"] == 1 else "no"
    ) if resolution["status"] == "resolved" else resolution["status"]
    lines.extend([
        _markdown_text(forecast["question"]), "",
        f"**{t(labels + 'settlementRule')}** {_markdown_text(forecast['settlement_rule'])}", "",
        f"**{t(labels + 'outcome')}** {t(labels + outcome)}", "",
        "| " + " | ".join(t(labels + key) for key in ("phase", "probabilityYes", "probabilityNo", "brier")) + " |",
        "| --- | ---: | ---: | ---: |",
    ])
    for phase in BALLOT_PHASES:
        summary = forecast["phases"][phase]
        brier = "—" if summary["brier_score"] is None else f"{summary['brier_score']:.6g}"
        lines.append(
            f"| {t(labels + phase)} | {summary['probability_yes']} | {summary['probability_no']} | {brier} |"
        )
    return "\n".join([*lines, ""])
