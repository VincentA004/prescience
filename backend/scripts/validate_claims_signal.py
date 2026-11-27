"""Measure incremental Brier skill on weekly claims using point-in-time evidence."""

import argparse
import asyncio
import calendar
import csv
import io
import json
import re
import sys
from argparse import Namespace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.claims_context import ClaimsContext
from app.prescience.forecast_report import binary_brier
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.reference_class import WeeklyClaims
from app.prescience.world_simulation import WorldSimulation
from scripts.benchmark_macro_ensemble import NETWORK, PROFILES, ROLES
from scripts.collect_macro_ensemble_events import API, get, quote_at
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_simulation import audit, run

SERIES = "KXJOBLESSCLAIMS"
VINTAGE = date(2025, 12, 31)
RULE = re.compile(r"^If there are at least ([\d,]+) (?:seasonally adjusted )?initial jobless claims "
                  r"for the week ending ([A-Za-z]+ \d{1,2}, \d{4}), then the market resolves to Yes\.")
WEIGHT = 0.25
HISTORY_START = date(2026, 1, 15)
HISTORY_END = date(2026, 9, 24)


def previous_release(client, target):
    observed = target - timedelta(days=7)
    vintages = [observed + timedelta(days=days) for days in (3, 4, 5, 6)]
    url = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
    params = {"id": "ICSA,ICSA,ICSA,ICSA", "vintage_date": ",".join(map(str, vintages)),
              "cosd": observed.isoformat(), "coed": observed.isoformat()}
    response = get(client, url, params=params).raise_for_status()
    rows = [row for row in csv.DictReader(io.StringIO(response.text))
            if row["observation_date"] == observed.isoformat()]
    if rows:
        row, = rows
        for vintage in vintages:
            value = row["ICSA_" + vintage.strftime("%Y%m%d")]
            if value not in ("", "."):
                return vintage, int(value), str(response.url)
    return None


def capture(client, release, *, prospective=False):
    month = calendar.month_abbr[release.month].upper()
    event_id = f"{SERIES}-{release:%y}{month}{release:%d}"
    endpoints = ("/markets",) if prospective else ("/historical/markets", "/markets")
    for endpoint in endpoints:
        response = get(client, API + endpoint, params={"event_ticker": event_id, "limit": 100})
        markets = response.raise_for_status().json()["markets"]
        if markets:
            break
    read_at = datetime.now(timezone.utc).replace(microsecond=0)
    if not markets:
        return None, None, "No listed contracts"
    comparable = []
    for market in markets:
        rule = RULE.match(market["rules_primary"])
        if rule:
            threshold = int(rule[1].replace(",", ""))
            target = datetime.strptime(rule[2], "%b %d, %Y").date()
            comparable.append((threshold, market, target))
    if not comparable or len({item[2] for item in comparable}) != 1:
        return None, None, "No unambiguous inclusive first-release threshold"
    target = comparable[0][2]
    prior = previous_release(client, target)
    if prior is None:
        return None, None, "Prior week's initial figure unavailable"
    published, latest, source_url = prior
    threshold, market, _ = min(comparable, key=lambda item: (abs(item[0] - latest), item[0]))
    ticker = market["ticker"]
    close = utc_time(market["close_time"])
    cutoff = read_at if prospective else close - timedelta(days=1)
    if not utc_time(market["open_time"]) < cutoff < close or published >= cutoff.date():
        return None, None, "Market or source unavailable by cutoff"
    if prospective:
        bid, ask = float(market["yes_bid_dollars"]), float(market["yes_ask_dollars"])
        quote = {"captured_at": cutoff.isoformat(), "bid": bid, "ask": ask} if 0 < bid <= ask < 1 else None
    else:
        path = (f"{endpoint}/{ticker}/candlesticks" if endpoint.startswith("/historical") else
                f"/series/{SERIES}/markets/{ticker}/candlesticks")
        end = int(cutoff.timestamp())
        response = get(client, API + path, params={"start_ts": end - 86400, "end_ts": end, "period_interval": 60})
        quote = quote_at(response.raise_for_status().json()["candlesticks"], end)
    if quote is None:
        return None, None, "No two-sided pre-cutoff quote"
    midpoint = (quote["bid"] + quote["ask"]) / 2
    if not (0.2 <= midpoint <= 0.8 and quote["ask"] - quote["bid"] <= 0.2 + 1e-12):
        return None, None, "Quote outside the predeclared midpoint or spread bounds"
    row = {"event_id": ticker, "release_date": release.isoformat(), "week_ending": target.isoformat(),
           "source_cutoff_at": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "forecast_deadline_at": market["close_time"],
           "question": market["title"], "settlement_rule": market["rules_primary"], "threshold": threshold,
           "previous": {"claims": latest, "released_on": published.isoformat(), "source_url": source_url},
           "quote": quote, "quote_api": str(response.url), "market": midpoint}
    outcome = None if prospective else {"event_id": ticker, "outcome": {"yes": 1, "no": 0}[market["result"]]}
    return row, outcome, None


async def forecast(row, model, *, context=None, trace=None):
    direct = model.estimate(row["previous"]["claims"], row["threshold"])
    actors = {}
    for name, role in PROFILES.items():
        group, _, attention, share, openness = ROLES[role]
        actors[name] = {"group": group, "role": role, "prior_yes": row["market"], "share_budget": 2,
                        "profile": {"openness": openness, "attention_slots": attention, "share_threshold": share}}
    scenario = {"version": 1, "seed": 1904, "actors": actors, "followers": NETWORK,
                "evidence": [{"id": "claims", "claim": "prior-week-claims", "origin": "U.S. Department of Labor",
                              "content": f"The preceding week's advance figure was {row['previous']['claims']:,}.",
                              "probability_yes": direct, "available_tick": 1, "salience": 0.9}],
                "events": [{"kind": "release", "tick": 1, "source_id": "claims", "audience": ["reporter"]}],
                "forecast": {key: row[key] for key in ("event_id", "question", "settlement_rule",
                                                       "source_cutoff_at", "forecast_deadline_at")},
                "event_forecast": {"scope": "weekly-claims", "baseline_source_id": "claims",
                                   "anchor_requires_attention": True, "source_groups": {"claims": "claims"},
                                   "strategies": {actor: actor for actor in actors}, "strength": 0.5}}
    arms = {"market": row["market"], "direct": direct}
    if context is not None:
        receipt = context.estimate(date.fromisoformat(row["week_ending"]), utc_time(row["source_cutoff_at"]).date(),
                                   row["previous"]["claims"], row["threshold"])
        arms["numeric_with_context"] = receipt["combined_probability_yes"]
        for name, audience in (("vix", "observer"), ("calendar", "reader")):
            source = receipt["sources"][name]
            scenario["evidence"].append({
                "id": name, "claim": name, "origin": source["origin"], "content": source["content"],
                "probability_yes": source["probability_yes"], "reference_probability_yes": direct,
                "confidence": 1.0, "salience": 0.9, "available_tick": 1,
            })
            scenario["events"].append({"kind": "release", "tick": 1, "source_id": name, "audience": [audience]})
            scenario["event_forecast"]["source_groups"][name] = name
        scenario["provenance"] = {"independent_evidence": receipt}
    ablated = {**scenario, "actors": {name: {**actor, "share_budget": 0} for name, actor in actors.items()}}
    receipts = {}
    for name, current in (("world", scenario), ("no_relay", ablated)):
        if trace is None:
            world = WorldSimulation.from_scenario(current)
            for _ in range(4):
                await world.step()
            report = world.report()
            reposts = sum(op["method"] == "repost" for op in world.platform_operations)
        else:
            trace.mkdir(exist_ok=True)
            scenario_path = trace / f"{name}.json"
            write_json(scenario_path, current)
            output = trace / name
            report = await run(Namespace(command="run", scenario=scenario_path, output=output,
                                         through=3, platform="oasis", policy="state"))
            verified = await audit(output)
            reposts = report["platform_operations"].get("repost", 0)
        if report["event_forecast"]["direct_source_id"] != "claims":
            raise ValueError(f"Official source was not attended for {row['event_id']}/{name}")
        if name == "no_relay" and reposts:
            raise ValueError("The no-repost ablation executed a repost")
        arms[name] = report["probability_yes"]
        receipts[name] = {"reposts": reposts, "contributions": report["event_forecast"]["contributions"]}
        if trace is not None:
            receipts[name]["journal_sha256"] = verified["journal_sha256"]
    arms.update({f"market_plus_{arm}": (1 - WEIGHT) * row["market"] + WEIGHT * estimate
                 for arm, estimate in arms.items() if arm != "market"})
    return {**row, "probability_yes": arms, "world_receipts": receipts,
            **({"independent_evidence": receipt} if context is not None else {})}


def paired_interval(differences):
    # A random restart occurs on average every four release weeks.
    rng, size = Random(1904), len(differences)
    samples = []
    for _ in range(10_000):
        index = rng.randrange(size)
        total = count = 0
        for _ in range(size):
            value = differences[index]
            if value is not None:
                total += value
                count += 1
            index = rng.randrange(size) if rng.random() < 0.25 else (index + 1) % size
        if count:
            samples.append(total / count)
    if len(samples) < 2:
        return None
    bounds = quantiles(samples, n=40)
    return [bounds[0], bounds[-1]]


def score(forecasts, outcomes, dates):
    indexed = {row["event_id"]: row["outcome"] for row in outcomes}
    if (len(indexed) != len(outcomes) or len(indexed) != len(forecasts)
            or set(indexed) != {row["event_id"] for row in forecasts}):
        raise ValueError("Provide one outcome for each frozen forecast")
    losses = {}
    for row in forecasts:
        outcome = indexed[row["event_id"]]
        if type(outcome) is not int or outcome not in (0, 1) or row["release_date"] in losses:
            raise ValueError("Use one binary outcome per release")
        if any(not 0 <= probability <= 1 for probability in row["probability_yes"].values()):
            raise ValueError("Forecast probabilities must be between zero and one")
        losses[row["release_date"]] = {arm: binary_brier(p, outcome) for arm, p in row["probability_yes"].items()}
    if not losses or not losses.keys() <= set(dates) or len(dates) != len(set(dates)):
        raise ValueError("Use unique release dates from the fixed evaluation window")
    comparisons = {}
    baselines = {"incremental_over_market": "market", "incremental_over_direct": "market_plus_direct",
                 "incremental_over_no_relay": "market_plus_no_relay"}
    if "market_plus_numeric_with_context" in next(iter(losses.values())):
        baselines["incremental_over_numeric_with_context"] = "market_plus_numeric_with_context"
    for label, baseline in baselines.items():
        paired = {day: scores[baseline] - scores["market_plus_world"] for day, scores in losses.items()}
        interval = paired_interval([paired.get(day) for day in sorted(dates)]) if len(losses) >= 20 else None
        comparisons[label] = {"mean_brier_gain": fmean(paired.values()), "paired_95_interval": interval}
    return {"events": len(losses), "scheduled": len(dates),
            "mean_brier": {arm: fmean(row[arm] for row in losses.values()) for arm in next(iter(losses.values()))},
            "comparisons": comparisons, "losses_by_release": losses}


async def main(args):
    context = ClaimsContext.fit(args.history, args.volatility, args.vintage) if args.volatility else None
    history = context.reference if context is not None else WeeklyClaims.load(args.history, args.vintage)
    if args.start.weekday() != 3 or args.end.weekday() != 3 or args.end < args.start:
        raise ValueError("Specify an ordered Thursday release window")
    releases = [args.pilot] if args.pilot else [
        args.start + timedelta(weeks=i) for i in range((args.end - args.start).days // 7 + 1)
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    forecasts, outcomes, excluded = [], [], {}
    with httpx.Client(timeout=30) as client:
        for release in releases:
            row, outcome, reason = capture(client, release, prospective=args.pilot is not None)
            if row is None:
                excluded[release.isoformat()] = reason
                continue
            trace = args.output / row["event_id"] if args.native else None
            forecasts.append(await forecast(row, history, context=context, trace=trace))
            if outcome is not None:
                outcomes.append(outcome)
            print(f"{row['event_id']} forecast verified", flush=True)
    manifest = {"window": list(map(str, releases)), "weight": WEIGHT, "history_sha256": sha256_file(args.history),
                "training_vintage": args.vintage.isoformat(), "engine": "Prescience state-policy world",
                "platform": "oasis" if args.native else "memory", "forecasts": forecasts,
                "excluded": excluded, "timing": "prospective_pilot" if args.pilot else "historical_replay"}
    if context is not None:
        manifest["context_model"] = {"volatility_sha256": sha256_file(args.volatility),
                                     "training_weeks": context.training_weeks,
                                     "coefficients": context.coefficients, "center": context.center,
                                     "forecast_arms": "Same sources and schedule. The no-repost world sets share budgets to zero."}
    receipt = args.output / "forecasts.json"
    write_json(receipt, manifest)
    if outcomes:
        write_json(args.output / "outcomes.json", outcomes)
        report = score(forecasts, outcomes, manifest["window"])
        write_json(args.output / "report.json", {**report, "forecasts_sha256": sha256_file(receipt)})
        print(json.dumps({key: report[key] for key in ("events", "mean_brier", "comparisons")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=date.fromisoformat)
    parser.add_argument("--start", type=date.fromisoformat, default=HISTORY_START)
    parser.add_argument("--end", type=date.fromisoformat, default=HISTORY_END)
    parser.add_argument("--vintage", type=date.fromisoformat, default=VINTAGE)
    parser.add_argument("--volatility", type=Path, help="Cboe VIX daily closes for independent source estimates")
    parser.add_argument("--native", action="store_true", help="Run and audit each arm on native OASIS")
    asyncio.run(main(parser.parse_args()))
