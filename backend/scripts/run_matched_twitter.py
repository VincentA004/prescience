"""Run and audit matched stock, beta-zero, and Prescience Twitter simulations.

Offline: python scripts/run_matched_twitter.py --fixture --output-dir uploads/smoke
Live: python scripts/run_matched_twitter.py --config /path/to/simulation_config.json --output-dir uploads/matched
Rescore: python scripts/run_matched_twitter.py --report-only --output-dir uploads/matched

The live config needs a Prescience readout block, an explicit activation_schedule
(an array of actor ID arrays, one per round), and a sibling twitter_profiles.csv.
The output directory must be new. Each condition has its own database and logs.
An optional forecast object enables ballot measurement in every condition.
After resolution, place forecast_outcome.json in the output directory with
the saved question, settlement_rule, and an integer outcome (0 or 1).
"""

import argparse
import asyncio
import csv
import json
import os
import random
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

POLICIES = ("stock", "beta-zero", "prescience")
RANKED_POLICIES = ("text-only", "tribe-ranked", "tribe-shuffled")


def _has_forecast_update(settings: dict) -> bool:
    belief = settings.get("belief")
    return isinstance(belief, dict) and "forecast_update" in belief


def _write_json(path: Path, data) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            handle.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
            handle.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def _smoke_inputs() -> tuple[dict, str]:
    config = {
        "simulation_id": "matched-smoke",
        "activation_schedule": [[2, 3], [2, 3]],
        "forecast": {
            "question": "Will the transit board approve the two evening bus trips?",
            "settlement_rule": "Yes if the recorded board vote approves both trips at its next meeting.",
            "seed": 1904,
        },
        "event_config": {"initial_posts": [
            {"poster_agent_id": 0, "source_id": "schedule", "content":
             "The transit board scheduled a vote on adding two evening bus trips."},
            {"poster_agent_id": 1, "source_id": "cost", "content":
             "Staff submitted a separate operating cost estimate for the evening bus pilot."},
        ]},
        "prescience": {
            # The fixed seed puts one draw below 0.20 and one between 0.20 and
            # the elevated-state threshold, so the fixture exercises both gates.
            "seed": 1904,
            "baseline": [0.5] * 7,
            "source_readouts": {"schedule": [1.0] * 7, "cost": [0.0] * 7},
            "noise_scale": 0.0,
            "beta": 1.0,
        },
    }
    profiles = (
        "username,description,user_char\n"
        "reporter,Local reporter,Reports public meetings\n"
        "analyst,Budget analyst,Tracks public spending\n"
        "rider,Bus rider,Interested in evening service\n"
        "resident,Local resident,Interested in transit decisions\n"
    )
    return config, profiles


def _bayesian_smoke_inputs() -> tuple[dict, str]:
    from app.prescience.bayesian_belief import PEER_WEIGHTS

    config, profiles = _smoke_inputs()
    settings = config["prescience"]
    settings["evidence_ranking"] = {"neutral_scale": 0.04, "reposts_per_actor": 1}
    settings["belief"] = {
        "strength": 0.5, "max_log_odds_shift": 2.0, "neural_weight": 0.0,
        "sources": {
            "schedule": {"claim": "vote", "origin": "board", "log_odds_shift": 1.5, "confidence": 1, "latent": [1]},
            "cost": {"claim": "cost", "origin": "staff", "log_odds_shift": -1, "confidence": 1, "latent": [0]},
            "advice": {"claim": "service", "origin": "rider", "log_odds_shift": 1, "confidence": 1, "latent": [0]},
        },
        "bayesian": {
            "reference_peer_weight": 0.5,
            "source_channels": {"schedule": "direct", "cost": "direct", "advice": "peer"},
            "actor_profiles": {
                str(actor): [0.5 if index in (actor * 10, actor * 10 + 20) else 0.0
                             for index in range(len(PEER_WEIGHTS))]
                for actor in range(4)
            },
        },
    }
    settings["source_readouts"]["advice"] = [0.55] * 7
    config["activation_schedule"] = [[0, 1, 2, 3]] * 2
    config["event_config"]["initial_posts"].append({
        "poster_agent_id": 2, "source_id": "advice",
        "content": "As a regular rider, I think the board is more likely to approve the pilot after the neighborhood turnout.",
    })
    return config, profiles


def _actor_encoder_smoke_inputs() -> tuple[dict, str]:
    config, profiles = _bayesian_smoke_inputs()
    weights = Path(__file__).resolve().parents[1] / "fixtures" / "actor_encoder" / "fmri-encoder.json"
    config["prescience"]["belief"]["bayesian"]["encoder"] = {
        "checkpoint": json.loads(weights.read_bytes()),
        "histories": {
            str(actor): {"rider": [
                {"high_stake": 1, "investment": 0.5, "reciprocated": int(actor < 2)}
                for _ in range(5)
            ]} for actor in range(4)
        },
    }
    return config, profiles


def _validate_inputs(config: dict, profiles: str, policies: tuple[str, ...] = POLICIES) -> None:
    settings = config.get("prescience")
    if not isinstance(settings, dict) or type(settings.get("seed")) is not int:
        raise ValueError("The matched config requires a prescience block with an integer seed")
    has_forecast_update = _has_forecast_update(settings)
    if "prescience" in policies and settings.get("beta", 1.0) == 0 and not has_forecast_update:
        raise ValueError("Set a nonzero beta for the Prescience condition")
    if has_forecast_update and (not isinstance(settings.get("evidence_ranking"), dict)
                                or "forecast" not in config or set(policies) & set(RANKED_POLICIES)):
        raise ValueError("The Prescience forecaster needs ranked evidence and forecast ballots in the matched run")
    if set(policies) & set(RANKED_POLICIES) and not isinstance(settings.get("evidence_ranking"), dict):
        raise ValueError("Ranked conditions require prescience.evidence_ranking settings")
    schedule = config.get("activation_schedule")
    if not isinstance(schedule, list) or not schedule or not any(schedule):
        raise ValueError("activation_schedule must contain at least one active round")
    actor_count = len(list(csv.DictReader(profiles.splitlines())))
    if "fixture_starting_probabilities" in config:
        priors = config["fixture_starting_probabilities"]
        if not isinstance(priors, list) or len(priors) != actor_count:
            raise ValueError("Fixture starting probabilities must cover every simulation actor")
    for round_number, actors in enumerate(schedule):
        if not isinstance(actors, list) or any(
            type(actor) is not int or not 0 <= actor < actor_count for actor in actors
        ) or len(set(actors)) != len(actors):
            raise ValueError(f"Invalid actors in activation_schedule round {round_number}")
    initial_posts = config.get("event_config", {}).get("initial_posts", [])
    posters = [post.get("poster_agent_id", 0) for post in initial_posts]
    if any(type(actor) is not int or not 0 <= actor < actor_count for actor in posters):
        raise ValueError("An initial post uses an unknown actor ID")
    if len(set(posters)) != len(posters):
        raise ValueError("The Twitter runner takes one initial post per actor")
    time_config = config.get("time_config", {})
    rounds = time_config.get("total_simulation_hours", 72) * 60 // time_config.get("minutes_per_round", 30)
    if len(schedule) > rounds:
        raise ValueError("activation_schedule exceeds the rounds available in time_config")


def _forecast_deadline(config: dict, router, fixture: bool, *, paid_ranked_pilot: bool = False,
                       local_model: str | None = None) -> datetime | None:
    from app.prescience.kalshi_benchmark import benchmark_source_hashes, utc_time

    prospective = config.get("prospective_benchmark")
    retrospective = config.get("retrospective_benchmark")
    if prospective is not None and retrospective is not None:
        raise ValueError("Choose one benchmark design")
    benchmark = prospective if prospective is not None else retrospective
    if benchmark is None:
        return None
    if benchmark_source_hashes(config, source_count=benchmark.get("source_count", 4)) != benchmark["source_sha256"]:
        raise ValueError("Initial posts differ from the frozen benchmark evidence")
    if fixture:
        return None
    if local_model is not None:
        if local_model != benchmark["model"]:
            design = "prospective" if prospective is not None else "retrospective"
            raise ValueError(f"Local validation requires the frozen {design} model")
    elif not paid_ranked_pilot and (router is None or router.model != benchmark["model"]):
        raise ValueError("Live benchmark runs require the frozen OpenRouter model")
    deadline = utc_time(benchmark["forecast_deadline_at"])
    if retrospective is not None:
        if "source_cutoff_at" in retrospective and utc_time(retrospective["source_cutoff_at"]) > deadline:
            raise ValueError("Retrospective evidence cutoff must be at or before the forecast deadline")
        if datetime.now(timezone.utc) <= deadline:
            raise ValueError("Retrospective benchmarks require a past evidence cutoff")
        return None
    now = datetime.now(timezone.utc)
    if now >= deadline:
        raise ValueError("The prospective forecast deadline has passed")
    if "source_cutoff_at" in prospective and utc_time(prospective["source_cutoff_at"]) > now:
        raise ValueError("The prospective evidence cutoff must be at or before the run time")
    return deadline


def _install_fixture(runner) -> None:
    """Use fixed recommendations and a scripted CAMEL model with real tools."""
    from camel.models.stub_model import StubModel
    from camel.types import ModelType
    from oasis import Platform
    from openai.types.chat import ChatCompletionMessageToolCall
    from app.prescience.forecast import _ballot_seed

    prior_values = runner.config.get("fixture_starting_probabilities", [])
    if not isinstance(prior_values, list) or any(
        type(value) not in (int, float) or not 0 <= value <= 1 for value in prior_values
    ):
        raise ValueError("Fixture starting probabilities must be an array of Yes probabilities")
    archived_ballots = {}
    if prior_values:
        seed = runner.config["forecast"]["seed"]
        archived_ballots = {_ballot_seed(seed, "pre_discussion", actor, attempt): value
                            for actor, value in enumerate(prior_values) for attempt in range(2)}

    class FixtureModel(StubModel):
        def __init__(self):
            super().__init__(ModelType.STUB)
            self.stock_reposted = False
            self.quoted = False

        async def _arun(self, messages, response_format=None, tools=None):
            response = await super()._arun(messages, response_format, tools)
            if messages[-1]["role"] != "user":
                return response
            content = messages[-1]["content"]
            marker = "After refreshing, you see some posts "
            if marker not in content:
                return response
            posts, _ = json.JSONDecoder().raw_decode(content.split(marker, 1)[1])
            available = {tool["function"]["name"] for tool in tools or []}
            name, args = "do_nothing", {}
            if posts and "repost" in available and not self.stock_reposted:
                name, args = "repost", {"post_id": posts[0]["post_id"]}
                self.stock_reposted = True
            elif posts and "quote_post" in available and not self.quoted:
                name = "quote_post"
                args = {"post_id": posts[0]["post_id"], "quote_content": "The vote is still pending."}
                self.quoted = True
            choice = response.choices[0]
            choice.finish_reason = "tool_calls"
            choice.message.content = None
            choice.message.tool_calls = [ChatCompletionMessageToolCall(
                id=f"fixture-{name}", type="function",
                function={"name": name, "arguments": json.dumps(args)},
            )]
            return response

    class FixtureForecastClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            pass

        async def create(self, *, model, messages, seed, **token_limit):
            if set(token_limit) not in ({"max_tokens"}, {"max_completion_tokens"}):
                raise ValueError("Fixture ballots must use tool-free completions with an output limit")
            context = json.loads(messages[1]["content"])
            citations = [post["observation_id"] for post in context["observed_sources"]]
            raw = json.dumps({
                "probability_yes": archived_ballots.get(seed, 0.75 if citations else 0.25),
                "supporting_observation_ids": citations,
            })
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))])

    seeded = runner.config.get("event_config", {}).get("initial_posts", [])

    async def update_recommendations(platform):
        db = platform.db
        db.execute("DELETE FROM rec")
        if len(seeded) > 2:
            sources = [
                (post_id, actor) for item in seeded
                for post_id, actor in db.execute(
                    "SELECT post_id, user_id FROM post WHERE original_post_id IS NULL AND user_id = ? AND content = ?",
                    (item.get("poster_agent_id", 0), item.get("content", "")),
                )
            ]
            db.executemany("INSERT INTO rec (user_id, post_id) VALUES (?, ?)", [
                (viewer, post_id) for viewer, _ in runner.agent_graph.get_agents()
                for post_id, author in sources if viewer != author
            ])
            db.commit()
            return
        source = db.execute("SELECT post_id FROM post WHERE user_id = 0 AND original_post_id IS NULL").fetchone()
        if source:
            copies = dict(db.execute(
                "SELECT user_id, post_id FROM post WHERE original_post_id = ? AND quote_content IS NULL",
                source,
            ))
            db.executemany("INSERT INTO rec (user_id, post_id) VALUES (?, ?)", [
                (2, copies.get(3, source[0])), (3, copies.get(2, source[0])),
            ])
        db.commit()

    runner._create_model = FixtureModel
    runner._create_forecast_client = FixtureForecastClient
    Platform.update_rec_table = update_recommendations


async def _run_case(run_dir: Path, seed: int, fixture: bool, shared_pre_discussion: Path | None = None) -> None:
    from run_twitter_simulation import TwitterSimulationRunner, setup_oasis_logging

    class ScheduledTwitterRunner(TwitterSimulationRunner):
        def __init__(self):
            super().__init__(
                str(run_dir / "simulation_config.json"), wait_for_commands=False,
                shared_pre_discussion=shared_pre_discussion,
            )
            self.activations = []

        def _get_active_agents_for_round(self, env, current_hour, round_num):
            actor_ids = self.config["activation_schedule"][round_num]
            self.activations.append({
                "round_number": round_num, "step": env.platform.sandbox_clock.time_step,
                "actor_ids": actor_ids,
            })
            return [(actor_id, env.agent_graph.get_agent(actor_id)) for actor_id in actor_ids]

    random.seed(seed)
    setup_oasis_logging(str(run_dir / "log"))
    runner = ScheduledTwitterRunner()
    if any(key in runner.config for key in ("prospective_benchmark", "retrospective_benchmark")) and not fixture:
        from huggingface_hub import snapshot_download

        from app.prescience.kalshi_benchmark import RECOMMENDER_MODEL, RECOMMENDER_REVISION
        from app.prescience.oasis_compat import use_recommender_snapshot

        snapshot = snapshot_download(RECOMMENDER_MODEL, revision=RECOMMENDER_REVISION, local_files_only=True)
        use_recommender_snapshot(Path(snapshot))
    if fixture:
        _install_fixture(runner)
    try:
        await runner.run(max_rounds=len(runner.config["activation_schedule"]))
    finally:
        _write_json(run_dir / "activations.json", runner.activations)


def _audit_case(output_dir: Path, name: str, run_config: dict, exit_code: int = 0) -> dict:
    from app.prescience.forecast import ForecastConfig
    from app.prescience.forecast_report import OUTCOME_FILE, binary_brier, score_forecast
    from app.prescience.twitter_audit import audit_run

    run_dir = output_dir / name
    try:
        if exit_code:
            raise RuntimeError(f"Runner exited {exit_code}; see {run_dir / 'runner.log'}")
        counts = audit_run(run_dir, run_config)
        if "forecast" in counts:
            settings = ForecastConfig.from_simulation_config(run_config)
            forecast = score_forecast({
                "status": "completed", "question": settings.question,
                "settlement_rule": settings.settlement_rule, "phases": counts["forecast"],
            }, output_dir / OUTCOME_FILE)
            counts["forecast"] = {**forecast["phases"], "resolution": forecast["resolution"]}
            if forecast["resolution"]["status"] == "resolved":
                outcome = forecast["resolution"]["outcome"]
                for key in ("belief_forecast", "bayesian_forecast", "actor_encoder_forecast", "dynamic_trust_forecast"):
                    if key in counts:
                        belief = counts[key]
                        belief["brier_before"] = binary_brier(belief["pre_discussion"], outcome)
                        belief["brier_after"] = binary_brier(belief["post_discussion"], outcome)
                        if "calibrated_pre_discussion" in belief:
                            belief["brier_calibrated_before"] = binary_brier(belief["calibrated_pre_discussion"], outcome)
        print(f"{name}: {counts['activations']} activations, {counts['observed_reposts']} observed native reposts")
        return {"passed": True, **counts}
    except (RuntimeError, ValueError, OSError, KeyError, sqlite3.Error) as error:
        print(f"{name}: {error}", file=sys.stderr)
        return {"passed": False, "error": str(error)}


def _export_pre_discussion(run_dir: Path, target: Path, *, condition: str = "stock") -> None:
    from app.prescience.forecast import BALLOT_FILE

    report = json.loads((run_dir / BALLOT_FILE).read_bytes())
    metadata = ("question", "settlement_rule", "seed", "as_of")
    _write_json(target, {
        **{key: report.get(key) for key in metadata},
        "ballot_format_version": report.get("ballot_format_version", 1),
        "pre_discussion": report["phases"]["pre_discussion"],
        **({"condition": condition} if condition != "stock" else {}),
    })


def _validate_stock_reference(root: Path, config: dict, profiles: str, report: dict) -> None:
    from app.prescience.forecast import ForecastConfig

    source_report = json.loads((root / "report.json").read_bytes())
    if (
        source_report["input_mode"] != report["input_mode"]
        or source_report.get("llm") != report.get("llm")
        or source_report["seed"] != report["seed"]
        or source_report["conditions"].get("stock", {}).get("passed") is not True
    ):
        raise ValueError("Shared starting ballots require an audited stock run with the same model and seed")
    stock_dir = root / "stock"
    stock_config = json.loads((stock_dir / "simulation_config.json").read_bytes())
    if (
        ForecastConfig.from_simulation_config(stock_config) != ForecastConfig.from_simulation_config(config)
        or (stock_dir / "twitter_profiles.csv").read_text(encoding="utf-8") != profiles
    ):
        raise ValueError("Shared starting ballots require the same stock question, sources, and profiles")
    if not _audit_case(root, "stock", stock_config)["passed"]:
        raise ValueError("Shared starting ballots failed the stock run audit")


def _run_matched(
    output_dir: Path, config: dict, profiles: str, fixture: bool, *,
    config_dir: Path, policies: tuple[str, ...] = POLICIES, stock_reference: Path | None = None,
    paid_ranked_pilot: bool = False, local_ranked_validation: bool = False, bayesian_comparison: bool = False,
) -> bool:
    from app.prescience.belief import BeliefSettings
    from app.prescience.evidence_ranking import RANKING_ARMS
    from app.prescience.forecast import SHARED_BALLOT_FILE
    from app.openrouter import OpenRouterSettings, openrouter_enabled
    from app import ollama
    from app.prescience.multimodal import CACHE_FILE, load_clip_readouts

    _validate_inputs(config, profiles, policies)
    if "fixture_starting_probabilities" in config and not fixture:
        raise ValueError("Archived fixture starting probabilities require a scripted fixture run")
    ranked_policies = set(policies).intersection(RANKED_POLICIES)
    comparison = None
    if bayesian_comparison:
        belief = config["prescience"].get("belief")
        if ("tribe-ranked" not in ranked_policies or "forecast" not in config
                or not isinstance(belief, dict) or "bayesian" not in belief):
            raise ValueError("Bayesian comparison needs tribe-ranked, a forecast, and prescience.belief.bayesian")
        comparison = belief["bayesian"]
        sources = {post["source_id"] for post in config["event_config"]["initial_posts"] if "source_id" in post}
        policy = BeliefSettings.from_config(belief, sources).bayesian
        if policy.actor_profiles.keys() != set(range(len(list(csv.DictReader(profiles.splitlines()))))):
            raise ValueError("Bayesian profiles must cover the actors in twitter_profiles.csv")
    own_ranked_ballots = paid_ranked_pilot or local_ranked_validation
    if ranked_policies and "stock" not in policies and stock_reference is None and not own_ranked_ballots:
        raise ValueError("Ranked conditions require stock or an audited --stock-reference")
    if ranked_policies and not fixture and "multimodal_readouts" not in config:
        raise ValueError("Live ranked conditions require cached TRIBE readouts")
    local_digest = None
    if local_ranked_validation:
        if (fixture or paid_ranked_pilot or "retrospective_benchmark" not in config or "forecast" not in config
                or policies != RANKED_POLICIES or stock_reference is not None
                or "forecast_scores" not in config["prescience"]["evidence_ranking"]):
            raise ValueError("Local ranked validation requires all three learned ranking arms on a live retrospective config")
    benchmark_model = next((config[key]["model"] for key in ("prospective_benchmark", "retrospective_benchmark")
                            if key in config), None)
    local_run = not fixture and (local_ranked_validation or (
        ollama.ollama_enabled() and (_has_forecast_update(config["prescience"]) or benchmark_model == ollama.MODEL)
    ))
    router = OpenRouterSettings.from_env() if not fixture and not local_run and openrouter_enabled() else None
    if paid_ranked_pilot and (
        router is None or router.paid_provider is None or "retrospective_benchmark" not in config
        or "forecast" not in config or policies != RANKED_POLICIES or stock_reference is not None
    ):
        raise ValueError("A paid ranked pilot requires a live retrospective config, a pinned paid route, and all three ranked conditions")
    deadline = _forecast_deadline(config, router, fixture, paid_ranked_pilot=paid_ranked_pilot,
                                  local_model=ollama.MODEL if local_run else None)
    if local_run:
        local_digest = ollama.verify_local_model()
    benchmark_design = next((key for key in ("prospective", "retrospective") if f"{key}_benchmark" in config), None)
    recommender = None
    if benchmark_design is not None and not fixture:
        from huggingface_hub import snapshot_download

        from app.prescience.kalshi_benchmark import (
            RECOMMENDER_AS_OF, RECOMMENDER_EVIDENCE, RECOMMENDER_MODEL, RECOMMENDER_REVISION,
        )

        snapshot = Path(snapshot_download(RECOMMENDER_MODEL, revision=RECOMMENDER_REVISION, local_files_only=True))
        revision = snapshot.name
        if revision != RECOMMENDER_REVISION:
            raise ValueError(f"Cache {RECOMMENDER_MODEL} at the frozen revision {RECOMMENDER_REVISION}")
        recommender = {"id": RECOMMENDER_MODEL, "revision": revision,
                       "available_by": RECOMMENDER_AS_OF, "evidence": RECOMMENDER_EVIDENCE}
    clip_readouts = load_clip_readouts(config, config_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    if clip_readouts is not None:
        (output_dir / CACHE_FILE).write_bytes(clip_readouts.raw)
        config = {**config, "multimodal_readouts": {
            "file": f"../{CACHE_FILE}", "variant": clip_readouts.variant, "sha256": clip_readouts.sha256,
        }}
    shared = {key: value for key, value in config.items() if key != "prescience"}
    settings = {key: value for key, value in config["prescience"].items() if key != "evidence_ranking"}
    if comparison is not None:
        settings["belief"] = {key: value for key, value in settings["belief"].items() if key != "bayesian"}
    unranked = {key: value for key, value in settings.items() if key != "belief"}
    conditions = {
        "stock": shared,
        "beta-zero": {**shared, "prescience": {**unranked, "beta": 0.0}},
        "prescience": {**shared, "prescience": unranked},
    }
    if _has_forecast_update(config["prescience"]):
        conditions["prescience"]["prescience"] = {
            **settings, "evidence_ranking": {**config["prescience"]["evidence_ranking"], "variant": "text"},
        }
    for policy in ranked_policies:
        conditions[policy] = {**shared, "prescience": {
            **settings, "evidence_ranking": {
                **config["prescience"]["evidence_ranking"], "variant": RANKING_ARMS[policy],
            },
        }}
    if comparison is not None:
        conditions["tribe-ranked"]["prescience"]["bayesian_comparison"] = comparison
    report = {
        "input_mode": "offline_fixture" if fixture else "live",
        "seed": settings["seed"],
        "activation_schedule": config["activation_schedule"],
        "conditions": {},
    }
    if router is not None:
        report["llm"] = {"provider": "openrouter", "model": router.model}
        if router.paid_provider is not None:
            report["llm"]["provider_endpoint"] = router.paid_provider
    if local_digest is not None:
        report["llm"] = {"provider": "ollama", "model": ollama.MODEL, "model_digest": local_digest,
                         "action_context_tokens": ollama.ACTION_CONTEXT_TOKENS, "output_tokens": ollama.OUTPUT_TOKENS}
    if recommender is not None:
        report["recommender"] = recommender
    if benchmark_design == "prospective":
        report["benchmark_design"] = benchmark_design
    elif benchmark_design == "retrospective":
        report["benchmark_design"] = ("retrospective_ranked_validation" if local_ranked_validation else
                                      "retrospective_ranked_pilot" if paid_ranked_pilot else benchmark_design)
    if clip_readouts is not None:
        report["multimodal_readouts"] = {**config["multimodal_readouts"], "file": CACHE_FILE}
    shared_pre_discussion = output_dir / SHARED_BALLOT_FILE
    if stock_reference is not None:
        if "forecast" not in config or "stock" in policies:
            raise ValueError("Use a stock reference for a forecast run without a new stock arm")
        _validate_stock_reference(stock_reference, config, profiles, report)
        _export_pre_discussion(stock_reference / "stock", shared_pre_discussion)
    if "stock" in policies:
        policies = ("stock", *(name for name in policies if name != "stock"))
    ballot_origin = "text-only" if own_ranked_ballots else "stock"
    for name in policies:
        run_config = conditions[name]
        started_at = datetime.now(timezone.utc)
        if deadline is not None and started_at >= deadline:
            report["conditions"][name] = {"passed": False, "error": "Forecast deadline passed before this condition"}
            continue
        if (name != ballot_origin and "forecast" in config and ballot_origin in policies
                and not shared_pre_discussion.is_file()):
            report["conditions"][name] = {"passed": False, "error": f"The {ballot_origin} starting ballots are unavailable"}
            continue
        run_dir = output_dir / name
        run_dir.mkdir()
        _write_json(run_dir / "simulation_config.json", run_config)
        (run_dir / "twitter_profiles.csv").write_text(profiles, encoding="utf-8")
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--output-dir", str(run_dir),
                   "--seed", str(settings["seed"])]
        if fixture:
            command.append("--fixture")
        if name != ballot_origin and shared_pre_discussion.is_file():
            command.extend(["--shared-pre-discussion", str(shared_pre_discussion)])
        env = {**os.environ, "OASIS_DB_PATH": str(run_dir / "twitter_simulation.db")}
        if local_run:
            env["LLM_PROVIDER"] = "ollama"
        if recommender is not None:
            env["HF_HUB_OFFLINE"] = "1"
        with (run_dir / "runner.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        finished_at = datetime.now(timezone.utc)
        if deadline is not None and finished_at >= deadline:
            audit = {"passed": False, "error": "Forecast deadline passed before this condition completed"}
        else:
            audit = _audit_case(output_dir, name, run_config, result.returncode)
        if benchmark_design is not None and not fixture:
            audit.update({"started_at": started_at.isoformat(), "finished_at": finished_at.isoformat()})
        report["conditions"][name] = audit
        if name == ballot_origin and audit["passed"] and "forecast" in config and len(policies) > 1:
            _export_pre_discussion(run_dir, shared_pre_discussion, condition=ballot_origin)
    if shared_pre_discussion.is_file():
        report["shared_pre_discussion"] = {"condition": ballot_origin, "file": SHARED_BALLOT_FILE}
    if local_run and ollama.verify_local_model() != local_digest:
        report["model_validated"] = False
        _write_json(output_dir / "report.json", report)
        raise ValueError("The local model tag changed during matched validation")
    _write_json(output_dir / "report.json", report)
    return all(case["passed"] for case in report["conditions"].values())


def _report_saved(output_dir: Path) -> bool:
    path = output_dir / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    for name, case in report["conditions"].items():
        if case["passed"]:
            config = output_dir / name / "simulation_config.json"
            refreshed = _audit_case(output_dir, name, json.loads(config.read_text(encoding="utf-8")))
            report["conditions"][name] = {
                **refreshed, **{key: case[key] for key in ("started_at", "finished_at") if key in case},
            }
    _write_json(path, report)
    return all(case["passed"] for case in report["conditions"].values())


def main() -> int:
    from dotenv import load_dotenv

    backend_dir = Path(__file__).resolve().parents[1]
    project_env = backend_dir.parent / ".env"
    load_dotenv(project_env if project_env.is_file() else backend_dir / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, type=Path)
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument("--fixture", action="store_true", help="Use an offline fixture with synthetic readouts")
    input_mode.add_argument("--fixture-config", type=Path, help="Run a config offline with scripted model responses")
    input_mode.add_argument("--config", type=Path, help="Run live with this config and its sibling Twitter profiles")
    input_mode.add_argument("--report-only", action="store_true", help="Score an existing run using its outcome record")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--shared-pre-discussion", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stock-reference", type=Path, help="Reuse starting ballots from this audited stock repeat")
    parser.add_argument("--conditions", nargs="+", choices=(*POLICIES, *RANKED_POLICIES))
    parser.add_argument("--bayesian-comparison", action="store_true",
                        help="Report Bayesian beliefs from the same audited tribe-ranked feeds")
    parser.add_argument("--actor-encoder-demo", action="store_true",
                        help="Add the trained actor encoder and scripted peer histories to the offline fixture")
    ranked_mode = parser.add_mutually_exclusive_group()
    ranked_mode.add_argument("--paid-ranked-pilot", action="store_true", help="Run the three ranked arms on an opted-in paid route")
    ranked_mode.add_argument("--local-ranked-validation", action="store_true", help="Run the three learned ranked arms using local Ollama")
    args = parser.parse_args()
    if args.actor_encoder_demo:
        if not args.fixture or args.worker:
            parser.error("--actor-encoder-demo requires --fixture")
        args.bayesian_comparison = True
    ranked_validation = args.paid_ranked_pilot or args.local_ranked_validation
    if ranked_validation and (args.config is None or args.conditions is not None or args.stock_reference is not None):
        parser.error("Ranked pilot modes require --config and select their own matched conditions and starting ballots")
    output_dir = args.output_dir.resolve()
    if args.worker:
        asyncio.run(_run_case(output_dir, args.seed, args.fixture, args.shared_pre_discussion))
        return 0
    sys.path.insert(0, str(backend_dir))
    if args.report_only:
        return 0 if _report_saved(output_dir) else 1
    config_path = args.config or args.fixture_config
    if args.fixture:
        make_fixture = _smoke_inputs
        if args.bayesian_comparison:
            make_fixture = _actor_encoder_smoke_inputs if args.actor_encoder_demo else _bayesian_smoke_inputs
        config, profiles = make_fixture()
    elif config_path:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        profiles = config_path.with_name("twitter_profiles.csv").read_text(encoding="utf-8")
    else:
        parser.error("choose --fixture, --fixture-config, --config, or --report-only")
    config_dir = config_path.resolve().parent if config_path else Path.cwd()
    settings = config.get("prescience", {})
    defaults = (("stock", *RANKED_POLICIES)
                if "evidence_ranking" in settings and not _has_forecast_update(settings) else POLICIES)
    if args.fixture and args.bayesian_comparison:
        defaults = ("stock", "tribe-ranked")
    policies = RANKED_POLICIES if ranked_validation else tuple(args.conditions or defaults)
    if len(set(policies)) != len(policies):
        parser.error("Choose unique conditions")
    stock_reference = args.stock_reference.resolve() if args.stock_reference is not None else None
    return 0 if _run_matched(output_dir, config, profiles, args.fixture or args.fixture_config is not None, config_dir=config_dir,
                             policies=policies, stock_reference=stock_reference, paid_ranked_pilot=args.paid_ranked_pilot,
                             local_ranked_validation=args.local_ranked_validation,
                             bayesian_comparison=args.bayesian_comparison) else 1


if __name__ == "__main__":
    raise SystemExit(main())
