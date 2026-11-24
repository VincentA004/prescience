"""Pool and score forecasts from archived matched Twitter runs."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean, pstdev

from .evidence_ranking import RANKING_ARMS
from .forecast import BALLOT_PHASES
from .forecast_report import binary_brier, load_forecast, read_resolution
from .kalshi_benchmark import ACTOR_COUNT, ROUNDS, benchmark_source_hashes, utc_time

CONDITIONS = ("stock", "beta-zero", "prescience")
COMPARISONS = (
    ("prescience", "stock"), ("prescience", "beta-zero"), ("beta-zero", "stock"),
    ("tribe-ranked", "text-only"), ("tribe-ranked", "tribe-shuffled"), ("tribe-shuffled", "text-only"),
)
ACTORS_PER_RUN = 6
RUNS_PER_CONDITION = 3
ACCURACY_THRESHOLD = 0.5
RUN_STATUSES = ("completed", "missing", "failed", "invalid")
BASELINE_POLICY = "Stock's audited pre-discussion ballots are the shared reference for each repeat."


@dataclass(frozen=True)
class Event:
    event_id: str
    question: str
    settlement_rule: str
    matched_runs: tuple[Path | None, ...]
    benchmark: dict | None = None


def _read_manifest(path: Path) -> tuple[list[str], list[Event]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("The evaluation manifest must be an object")
    conditions = manifest.get("conditions", list(CONDITIONS))
    if (
        not isinstance(conditions, list) or not conditions
        or any(condition not in (*CONDITIONS, *RANKING_ARMS) for condition in conditions)
        or len(conditions) != len(set(conditions))
    ):
        raise ValueError("conditions must list unique stock, beta-zero, or prescience policies")
    entries = manifest.get("events")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The evaluation manifest needs a nonempty events array")

    events = []
    event_ids = set()
    used_runs = set()
    provenance = manifest.get("provenance", {})
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each event must be an object")
        event_id = entry.get("event_id")
        if not isinstance(event_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", event_id):
            raise ValueError("event_id must be usable as an outcome filename")
        if event_id in event_ids:
            raise ValueError(f"Duplicate event_id {event_id!r}")
        question, rule = entry.get("question"), entry.get("settlement_rule")
        if any(not isinstance(value, str) or not value.strip() for value in (question, rule)):
            raise ValueError(f"{event_id} requires a question and settlement_rule")
        slots = entry.get("matched_runs")
        if (
            not isinstance(slots, list) or len(slots) != RUNS_PER_CONDITION
            or any(slot is not None and (not isinstance(slot, str) or not slot.strip()) for slot in slots)
        ):
            raise ValueError(f"{event_id} requires three matched_runs slots with directory paths or null")
        runs = tuple((path.parent / slot).resolve() if slot is not None else None for slot in slots)
        for directory in (run for run in runs if run is not None):
            if directory in used_runs:
                raise ValueError(f"Matched run directory reused across replicate slots: {directory}")
            used_runs.add(directory)
        event_ids.add(event_id)
        benchmark = None
        design = provenance.get("design")
        if design in {"prospective", "retrospective"}:
            start, deadline = (utc_time(entry[key]) for key in ("source_cutoff_at", "forecast_deadline_at"))
            source_hashes = {item["source_id"]: item["sha256"] for item in entry["sources"]}
            if (start > deadline or (design == "prospective" and start == deadline)
                    or len(entry["sources"]) != 4 or len(source_hashes) != 4):
                raise ValueError(f"Invalid benchmark times or sources for {event_id}")
            benchmark = {
                "design": design, "start": start, "deadline": deadline, "source_hashes": source_hashes,
                "model": provenance["forecast_model"]["id"],
            }
            if design == "retrospective":
                benchmark["settled_at"] = utc_time(entry["settled_at"])
                if benchmark["settled_at"] < deadline:
                    raise ValueError(f"Invalid settlement time for {event_id}")
        events.append(Event(event_id, question.strip(), rule.strip(), runs, benchmark))
    return conditions, events


def _matched_report(directory: Path) -> dict:
    saved = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or not isinstance(saved.get("conditions"), dict):
        raise ValueError("Expected a matched-run report with condition audits")
    return saved


def _read_replicate(event: Event, directory: Path | None, conditions: list[str]) -> dict:
    if directory is None:
        return {name: {"status": "missing", "reason": "No directory assigned"} for name in conditions}
    try:
        saved = _matched_report(directory)
    except FileNotFoundError:
        return {name: {"status": "missing", "reason": "Matched-run report is missing"} for name in conditions}
    except (OSError, ValueError, RecursionError):
        return {name: {"status": "invalid", "reason": "Matched-run report is unreadable or malformed"} for name in conditions}

    if event.benchmark and (saved.get("input_mode"), saved.get("llm"), saved.get("benchmark_design", "prospective")) != (
        "live", {"provider": "openrouter", "model": event.benchmark["model"]}, event.benchmark["design"],
    ):
        return {name: {"status": "invalid", "reason": "Run used different inference settings from the frozen benchmark"}
                for name in conditions}
    rows = {name: _read_condition(event, directory, name, saved["conditions"].get(name)) for name in conditions}
    ranked = [name for name in conditions if name in RANKING_ARMS and rows[name]["status"] == "completed"]
    if ranked and any(rows[name]["ranking_protocol"] != rows[ranked[0]]["ranking_protocol"] for name in ranked):
        for name in ranked:
            rows[name] = {"status": "invalid", "reason": "Ranked arms used different budgets or scoring settings"}
    return rows


def _read_condition(event: Event, directory: Path, name: str, case: dict | None) -> dict:
    if case is None:
        return {"status": "missing", "reason": "Condition has no matched-run audit"}
    # The live pilot stores the audit alongside timing and inference telemetry.
    audit = case.get("audit", case) if isinstance(case, dict) else None
    if not isinstance(audit, dict) or type(audit.get("passed")) is not bool:
        return {"status": "invalid", "reason": "Condition audit is malformed"}
    if not audit["passed"]:
        return {"status": "failed", "reason": audit.get("error") or "Condition audit failed"}
    ranking = audit.get("evidence_ranking", {})
    if name in RANKING_ARMS and (
        not isinstance(ranking, dict) or ranking.get("variant") != RANKING_ARMS[name]
        or not isinstance(ranking.get("protocol"), dict)
    ):
        return {"status": "invalid", "reason": "Run lacks the required evidence-ranking policy or budget"}
    if event.benchmark:
        try:
            started, finished = (datetime.fromisoformat(audit[key]) for key in ("started_at", "finished_at"))
            config = json.loads((directory / name / "simulation_config.json").read_text(encoding="utf-8"))
            if event.benchmark["design"] == "prospective" and not (
                event.benchmark["start"] <= started <= finished < event.benchmark["deadline"]
            ):
                raise ValueError("Forecast timestamps fall outside the prospective window")
            if event.benchmark["design"] == "retrospective" and not event.benchmark["settled_at"] <= started <= finished:
                raise ValueError("Retrospective runs must start after the archived settlement")
            if benchmark_source_hashes(config) != event.benchmark["source_hashes"]:
                raise ValueError("Run sources disagree with the frozen evidence")
            if audit.get("feed_refreshes") != ACTOR_COUNT * ROUNDS:
                raise ValueError("Run is missing verified benchmark feed receipts")
        except (OSError, TypeError, ValueError, KeyError) as error:
            return {"status": "invalid", "reason": str(error)}
    saved = load_forecast(directory / name)
    if saved is None:
        return {"status": "missing", "reason": "Saved forecast ballots are missing"}
    if saved["status"] != "completed":
        return {"status": "invalid", "reason": "Saved forecast is incomplete or malformed"}
    if (saved["question"], saved["settlement_rule"]) != (event.question, event.settlement_rule):
        return {"status": "invalid", "reason": "Saved forecast belongs to a different question or settlement rule"}
    audited = audit.get("forecast")
    for phase, summary in saved["phases"].items():
        if summary["ballot_count"] != ACTORS_PER_RUN:
            return {"status": "invalid", "reason": "Expected six actor ballots in each phase"}
        audited_phase = audited.get(phase) if isinstance(audited, dict) else None
        if not isinstance(audited_phase, dict) or any(
            type(audited_phase.get(key)) is not type(value) or audited_phase[key] != value
            for key, value in summary.items()
        ):
            return {"status": "invalid", "reason": "Saved forecast disagrees with the matched-run audit"}
    result = {
        "status": "completed",
        "probability_yes": {phase: row["probability_yes"] for phase, row in saved["phases"].items()},
    }
    if name in RANKING_ARMS:
        result["ranking_protocol"] = ranking["protocol"]
    return result


def _pool_phase(runs: list[dict], phase: str, outcome: int | None) -> dict | None:
    probabilities = [run["probability_yes"][phase] for run in runs if run["status"] == "completed"]
    if len(probabilities) != RUNS_PER_CONDITION:
        return None
    yes = fmean(probabilities)
    return {
        "probability_yes": yes,
        "probability_no": 1.0 - yes,
        "run_stddev": pstdev(probabilities),
        "brier_score": None if outcome is None else binary_brier(yes, outcome),
        "correct_at_0_5": None if outcome is None else (yes >= ACCURACY_THRESHOLD) == bool(outcome),
    }


def _pool_condition(runs: list[dict], outcome: int | None, reference: dict | None) -> dict:
    after = _pool_phase(runs, "post_discussion", outcome)
    phases = {}
    improvement = None
    if after is not None:
        if reference is not None:
            phases["pre_discussion"] = reference
            if outcome is not None:
                improvement = reference["brier_score"] - after["brier_score"]
        phases["post_discussion"] = after
    return {
        "completed_runs": sum(run["status"] == "completed" for run in runs), "runs": runs, "phases": phases,
        "post_brier_improvement": improvement,
    }


def _post_brier(conditions: dict, name: str) -> float | None:
    return conditions[name]["phases"].get("post_discussion", {}).get("brier_score")


def _comparison_key(candidate: str, baseline: str) -> str:
    return f"{candidate}_minus_{baseline}".replace("-", "_")


def _evaluate_event(event: Event, conditions: list[str], comparisons: list[tuple[str, str]], outcomes_dir: Path) -> dict:
    resolution = read_resolution(
        outcomes_dir / f"{event.event_id}.json",
        question=event.question,
        settlement_rule=event.settlement_rule,
    )
    replicates = []
    names = list(dict.fromkeys([*conditions, "stock"]))
    for index, directory in enumerate(event.matched_runs, start=1):
        rows = _read_replicate(event, directory, names)
        replicates.append({
            name: {"replicate": index, "matched_run": str(directory) if directory is not None else None, **row}
            for name, row in rows.items()
        })
    outcome = resolution["outcome"]
    reference = _pool_phase([rows["stock"] for rows in replicates], "pre_discussion", outcome)
    pooled = {name: _pool_condition([rows[name] for rows in replicates], outcome, reference) for name in conditions}
    paired = {}
    for candidate, baseline in comparisons:
        left, right = _post_brier(pooled, candidate), _post_brier(pooled, baseline)
        paired[_comparison_key(candidate, baseline)] = None if left is None or right is None else left - right
    return {
        "event_id": event.event_id, "question": event.question, "settlement_rule": event.settlement_rule,
        "resolution": resolution, "shared_pre_discussion": reference,
        "conditions": pooled, "paired_post_brier_differences": paired,
    }


def _average(values: list[float]) -> float | None:
    return fmean(values) if values else None


def _condition_summary(events: list[dict], name: str) -> dict:
    results = [event["conditions"][name] for event in events]
    run_counts = Counter(run["status"] for result in results for run in result["runs"])
    phases = {}
    for phase in BALLOT_PHASES:
        scored = [
            row for result in results
            if (row := result["phases"].get(phase)) is not None and row["brier_score"] is not None
        ]
        scores = [row["brier_score"] for row in scored]
        missing = len(events) - len(scores)
        score_sum = sum(scores)
        phases[phase] = {
            "scored_events": len(scores),
            "mean_brier": _average(scores),
            "accuracy": _average([row["correct_at_0_5"] for row in scored]),
            "full_set_brier_bounds": {
                "lower": score_sum / len(events), "upper": (score_sum + missing) / len(events),
                "missing_scores": missing,
            },
        }
    return {
        "complete_events": sum(result["completed_runs"] == RUNS_PER_CONDITION for result in results),
        "run_counts": {status: run_counts[status] for status in RUN_STATUSES},
        "phases": phases,
    }


def evaluate_events(manifest_path: Path, outcomes_dir: Path) -> dict:
    """Evaluate a frozen event list and independent outcome records without model calls."""
    conditions, specs = _read_manifest(manifest_path)
    comparisons = [pair for pair in COMPARISONS if all(name in conditions for name in pair)]
    events = [_evaluate_event(spec, conditions, comparisons, outcomes_dir) for spec in specs]
    outcome_counts = Counter(event["resolution"]["status"] for event in events)
    paired = {}
    for candidate, baseline in comparisons:
        key = _comparison_key(candidate, baseline)
        values = [
            value for event in events if (value := event["paired_post_brier_differences"][key]) is not None
        ]
        paired[key] = {
            "candidate": candidate, "baseline": baseline, "paired_events": len(values),
            "mean_post_brier_difference": _average(values),
        }
    return {
        "actors_per_run": ACTORS_PER_RUN, "runs_per_condition": RUNS_PER_CONDITION,
        "accuracy_threshold": ACCURACY_THRESHOLD, "conditions": conditions, "events": events,
        "pre_discussion_policy": BASELINE_POLICY,
        "summary": {
            "enrolled_events": len(events),
            "outcomes": {status: outcome_counts[status] for status in ("resolved", "pending", "invalid")},
            "conditions": {name: _condition_summary(events, name) for name in conditions},
            "paired_post_brier": paired,
        },
    }


def _decimal(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def evaluation_markdown(report: dict) -> str:
    """Render the event table and the complete-case and full-set summaries."""
    summary = report["summary"]
    outcomes = summary["outcomes"]
    count = summary["enrolled_events"]
    label = "event" if count == 1 else "events"
    lines = [
        "# Forecast evaluation", "",
        f"{count} {label} · {outcomes['resolved']} resolved · "
        f"{outcomes['pending']} pending · {outcomes['invalid']} invalid outcomes", "",
        BASELINE_POLICY,
        "For earlier runs, this is a reporting adjustment. Saved ballots and post-discussion scores are preserved.", "",
        "## Event forecasts", "",
        "| Event | Outcome | Condition | Runs | Shared P(Yes) before | P(Yes) after | Shared Brier before | Brier after | Brier improvement | After-run SD |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for event in report["events"]:
        resolution = event["resolution"]
        outcome = {0: "No", 1: "Yes"}.get(resolution["outcome"], resolution["status"].capitalize())
        for name, result in event["conditions"].items():
            before = event["shared_pre_discussion"] or {}
            after = result["phases"].get("post_discussion", {})
            lines.append(
                f"| {event['event_id']} | {outcome} | {name} | {result['completed_runs']}/{RUNS_PER_CONDITION} | "
                f"{_decimal(before.get('probability_yes'))} | {_decimal(after.get('probability_yes'))} | "
                f"{_decimal(before.get('brier_score'))} | {_decimal(after.get('brier_score'))} | "
                f"{_decimal(result['post_brier_improvement'])} | "
                f"{_decimal(after.get('run_stddev'))} |"
            )

    comparisons = summary["paired_post_brier"]
    if comparisons:
        labels = [f"{row['candidate']} − {row['baseline']}" for row in comparisons.values()]
        lines.extend([
            "", "## Paired post-discussion Brier differences", "",
            "| Event | " + " | ".join(labels) + " |",
            "| --- | " + " | ".join(["---:"] * len(labels)) + " |",
        ])
        for event in report["events"]:
            differences = event["paired_post_brier_differences"]
            lines.append(f"| {event['event_id']} | " + " | ".join(_decimal(differences[key]) for key in comparisons) + " |")
        for label, field in (("Eligible events", "paired_events"), ("Mean difference", "mean_post_brier_difference")):
            values = [
                str(row[field]) if field == "paired_events" else _decimal(row[field])
                for row in comparisons.values()
            ]
            lines.append(f"| {label} | " + " | ".join(values) + " |")

    lines.extend([
        "", "## Across-event scores", "",
        "| Condition | Phase | Events scored | Mean Brier | Accuracy | Full-set Brier bounds |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for name, result in summary["conditions"].items():
        for phase, label in zip(BALLOT_PHASES, ("Before discussion", "After discussion"), strict=True):
            row = result["phases"][phase]
            bounds = row["full_set_brier_bounds"]
            lines.append(
                f"| {name} | {label} | {row['scored_events']} | {_decimal(row['mean_brier'])} | "
                f"{_decimal(row['accuracy'])} | [{_decimal(bounds['lower'])}, {_decimal(bounds['upper'])}] |"
            )
    lines.extend([
        "", "Bounds treat each unavailable event score as 0 for the lower bound and 1 for the upper bound.",
        "", "| Condition | Completed runs | Missing | Failed | Invalid |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, result in summary["conditions"].items():
        counts = result["run_counts"]
        lines.append(f"| {name} | {counts['completed']} | {counts['missing']} | {counts['failed']} | {counts['invalid']} |")
    return "\n".join([*lines, ""])
