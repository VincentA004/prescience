"""Prepare deterministic future jobs and combine their audited outcomes."""

from collections import defaultdict
from statistics import fmean, median

from .round_journal import fingerprint
from .world_simulation import WorldSimulation

VERSION = 1
MAX_FUTURES = 1024


def plan(checkpoint, *, count, seed, through, platform, intervention=None):
    if fingerprint(checkpoint["payload"]) != checkpoint["sha256"]:
        raise ValueError("The starting checkpoint digest is invalid")
    if type(count) is not int or not 1 <= count <= MAX_FUTURES or type(seed) is not int:
        raise ValueError(f"Provide an integer seed and 1 to {MAX_FUTURES} futures per policy")
    if platform not in ("memory", "oasis"):
        raise ValueError("Use the memory or OASIS platform")
    data = checkpoint["payload"]["actors"]
    simulation = WorldSimulation.from_snapshot(data["simulation"])
    if (type(through) is not int or not simulation.world.tick < through or simulation.world.outcome is not None):
        raise ValueError("Simulate an unsettled checkpoint through a later tick")
    if simulation.bank is not None and through < simulation.bank.close_tick:
        raise ValueError("Bank ensembles must run through settlement")
    if intervention is not None:
        if not simulation.world.tick < intervention["tick"] <= through:
            raise ValueError("The intervention must happen inside the future horizon")
        event = simulation.intervene(intervention["source_id"], tuple(intervention["audience"]), intervention["tick"])
        intervention = {"source_id": event.source_id, "audience": list(event.audience), "tick": event.tick}
    return {"version": VERSION, "checkpoint": checkpoint, "count": count, "seed": seed, "through": through,
            "platform": platform, "intervention": intervention}


def members(manifest):
    """Derive a distinct stream for each pair, sharing it across its policies."""
    if manifest["version"] != VERSION:
        raise ValueError("Unsupported ensemble manifest")
    checkpoint = manifest["checkpoint"]
    arms = {"baseline": None}
    if manifest["intervention"] is not None:
        arms["intervention"] = manifest["intervention"]
    for index in range(manifest["count"]):
        future_seed = int(fingerprint([checkpoint["sha256"], manifest["seed"], index])[:16], 16)
        for name, intervention in arms.items():
            job = {"kind": "world_future", "protocol": VERSION, "checkpoint": checkpoint, "seed": future_seed,
                   "through": manifest["through"], "platform": manifest["platform"], "intervention": intervention}
            yield {"id": fingerprint(job), "pair": index, "arm": name, "job": job}


def _pattern(result):
    if "bank" in result:
        if result["world_outcome"] == 1:
            return f"failure_at_tick_{result['bank']['failed_at']}"
        return "bank_survived"
    p_yes = result["probability_yes"]
    return "yes_favored" if p_yes > 0.5 else "no_favored" if p_yes < 0.5 else "even_odds"


def _arm_summary(rows, bank):
    estimates = [row["value"] for row in rows]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pattern"]].append(row)
    patterns = []
    for pattern, group in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        metric = "liquid_reserve" if bank else "value"
        center = median(row[metric] for row in group)
        typical = min(group, key=lambda row: (abs(row[metric] - center), row["pair"]))
        patterns.append({"pattern": pattern, "count": len(group), "share": len(group) / len(rows),
                         "representative": typical["job_id"]})
    summary = {"futures": len(rows), "probability_yes": fmean(estimates),
               "range": {"min": min(estimates), "median": median(estimates), "max": max(estimates)},
               "patterns": patterns}
    if bank:
        summary.update(failures=sum(estimates), failure_probability=fmean(estimates),
                       mean_liquid_reserve=fmean(row["liquid_reserve"] for row in rows))
    return summary


def aggregate(manifest, results):
    roster = list(members(manifest))
    if {member["id"] for member in roster} != results.keys():
        raise ValueError("An ensemble aggregate requires every declared future exactly once")
    bank = manifest["checkpoint"]["payload"]["actors"]["simulation"]["scenario"].get("bank") is not None
    rows, by_arm, by_pair = [], defaultdict(list), defaultdict(dict)
    for member in roster:
        job_id = member["id"]
        result = results[job_id]
        if result["job_sha256"] != job_id or result["seed"] != member["job"]["seed"]:
            raise ValueError("A future result does not match its assigned job")
        if bank and ("bank" not in result or type(result["world_outcome"]) is not int
                     or result["world_outcome"] not in (0, 1)):
            raise ValueError("Every bank future must have a settled outcome")
        row = {"job_id": job_id, "pair": member["pair"], "arm": member["arm"], "seed": result["seed"],
               "pattern": _pattern(result), "journal_sha256": result["journal_sha256"],
               "value": result["world_outcome"] if bank else result["probability_yes"]}
        if bank:
            row["liquid_reserve"] = result["bank"]["liquid_reserve"]
        rows.append(row)
        by_arm[row["arm"]].append(row)
        by_pair[row["pair"]][row["arm"]] = row["value"]
    report = {"mode": "bank_failure" if bank else "forecast", "checkpoint_sha256": manifest["checkpoint"]["sha256"],
              "pairs": manifest["count"], "arms": {name: _arm_summary(group, bank) for name, group in by_arm.items()},
              "members": rows}
    if "intervention" in by_arm:
        changes = [value["intervention"] - value["baseline"] for value in by_pair.values()]
        report["paired"] = {"probability_change": fmean(changes)}
        if bank:
            report["paired"].update(failures_prevented=sum(change < 0 for change in changes),
                                    failures_introduced=sum(change > 0 for change in changes))
    return report
