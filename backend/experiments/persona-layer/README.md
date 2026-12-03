# Persona priors experiment

The persona layer is opt-in through the world scenario. Each actor has a synthetic role, background, city and time zone, and a starting belief. The official forecast uses the historical joint-release model and only the measurements the designated forecaster has read.

## Recorded prior judgments

The frozen judgments use the local Ollama model and digest recorded in `judgments.json`. Each prompt receives a contract family and strike without a reference month, along with the same historical base rate. The model elicits a probability, rationale and a signal to watch for. It sees either each agent's role or their full profile. The three families share 96 judgments across their corresponding events. The watch-for text is available for inspection. The simulation consumes the elicited probability.

The engine shifts each actor's target distribution so its threshold probability matches their starting belief. Then it uses that distribution to calculate their forecast and expected information gain from evidence they have yet to read. Recipient information gain guides reposts. A report's effect on an actor's own forecast can affect whether they repost it. Each future varies repost delay, sharing propensity, exploration and affect intensity through independently seeded draws. Local work hours can add a reading slot. Those mechanics are shared across the three persona-enabled arms.

To configure a custom starting world, edit the scenario's actor priors, persona fields, profiles, initial release schedule and follower graph before creating its checkpoint. An actor's optional `repost_delay` pins an exact number of ticks. Reuse the same future seeds to compare an edited world. Mid-run source interventions continue to use the existing fork mechanism.

## Benchmark

The frozen 24 contracts comprise eight months each of headline CPI, core PCE and unemployment. The original arm retains the archived inputs and information-gain policy. The three matched persona arms hold the roster, evidence, recipients and future seeds fixed and vary the starting belief source.

| Arm | Actor prior |
| --- | --- |
| Original | Archived scenario and information-gain policy |
| Shared prior | Common historically calibrated probability |
| Role only | LLM judgment from role and historical base rate |
| Full profile | LLM judgment from biography, city, role and historical base rate |

Each persona future uses 16 agents and eight distinct pre-cutoff reports. Three original measured inputs use the frozen calibrated features. The other five are a Beige Book and four distinct G.17 editions, including the latest eligible edition and three sampled from the six preceding editions. They serve as reading context. Each contract's Brier uses the mean probability across 16 futures. The paired uncertainty interval resamples the eight reference months.

From `backend`, replay the archived judgments without making another model call.

```sh
.venv/bin/python -m scripts.benchmark_persona_layer \
  --judgments experiments/persona-layer/judgments.json \
  --output /tmp/prescience-persona-layer-validation.json
```

Run the same runner with `--event KXPCECORE-26JUN-T0.2 --platform oasis` for the platform cross-check. To elicit another roster or replicate the prompts using the installed local model, run `scripts.elicit_persona_judgments` with a new output path.

## Observed result

| Contract family | Original | Shared prior | Role only | Full profile |
| --- | ---: | ---: | ---: | ---: |
| All 24 | 0.2782 | 0.2760 | 0.2760 | 0.2760 |
| Headline CPI | 0.2170 | 0.2148 | 0.2148 | 0.2148 |
| Core PCE | 0.3283 | 0.3294 | 0.3294 | 0.3294 |
| Unemployment | 0.2893 | 0.2838 | 0.2838 | 0.2838 |

The full profile changed 38 of 48 role-only starting judgments. It changed two share traces compared with role only, and the final forecaster saw the same measured evidence in all 384 pairs. The expanded world improved Brier by 0.0022 relative to the archived scenario across all three persona arms. Its paired 95% interval was −0.0097 to +0.0136. That comparison combines changes to the network, timing, evidence context and reading policy. There is zero observed Brier difference attributable to the profile-derived priors in this benchmark.

OASIS reproduced the June core PCE probabilities and action traces in all 64 runs across the four arms. A separate illustration replays June future 1 with one edit. Pinning the statistical methods reviewer's repost delay to three ticks moved the June PPI report beyond the deadline. The final probability moved from 0.77% to 1.18% with the same seed. This illustration was selected after the benchmark.

## Expanded roster

New runs default to roster version 2. A full roster samples one of four original fictional variants in each of the 16 roles. Each variant has its own stable profile ID, city, time zone and background. A smaller roster always includes the release editor. Variant draws are independent of role selection and future seeds, so a role keeps the same profile under a master seed even when the roster size changes. Coordinates and source-access preferences are not part of this version.

The archived judgments in this directory use roster version 1. Historical benchmarks can replay them as before. To elicit judgments for an expanded roster, use a new output file.

```sh
.venv/bin/python -m scripts.elicit_persona_judgments \
  --master-seed 1306 --agents 16 --output /tmp/prescience-roster-v2-1306.json
```

## Experimental evidence interpretation

The local LLM reads one report at a time for a contract family and strike, without the realized outcome or other reports. It returns four professional readings with a direction, a sharing priority and a follow-up topic, plus a short model-generated note about the report. The frozen roster maps its 16 agents to those four lenses. The cache keys include the report text, family and interpretation protocol. An agent uses a reading only after it attends to that report.

New readings update the agent's qualitative direction and follow-up topic. Reaction intensity controls the size of that update. The state persists across ticks and checkpoints. Coordinated information gain still ranks searches and reposts. A matching follow-up topic gives a search candidate a bounded boost, and sharing priority affects both repost selection and willingness to share. The joint-release model continues to compute the contract probability from the calibrated reports read by the designated forecaster. The experiment measures whether qualitative judgment improves the route by which that evidence arrives.

From `backend`, regenerate the cache with the installed local Ollama model, or use the included readings for deterministic replay.

```sh
.venv/bin/python -m scripts.elicit_evidence_interpretations \
  --output experiments/persona-layer/evidence-interpretations-qwen9b.json
.venv/bin/python -m scripts.benchmark_evidence_interpretation \
  --readings experiments/persona-layer/evidence-interpretations-qwen9b.json \
  --output /tmp/prescience-evidence-interpretation-validation.json
```

Both arms use the frozen 24 contracts, 16 futures per contract, and eight sources and 16 agents per future. Every future pair uses the same seed. The runner verifies both sets of traces, checks the original journal hashes, and scores each tick by averaging the 16 forecasts per contract before computing Brier.

For a live run, add `--event KXPCECORE-26JUN-T0.2 --future 1` to the elicitation command. A fresh output path calls Ollama when each report is first read. An existing matching cache reuses the saved judgments.

### Observed results

| Tick | Original Brier | Interpretation Brier | Futures with changed forecasts |
| --- | ---: | ---: | ---: |
| 1 | 0.270368 | 0.270368 | 0 of 384 |
| 2 | 0.268554 | 0.268554 | 0 of 384 |
| 3 | 0.278977 | 0.279004 | 27 of 384 |

Closing Brier gain was −0.000027 (original minus interpretation), with a paired 95% interval of −0.001809 to +0.001535 across reference months. Forecasts changed for nine contracts. The layer changed archive requests in 239 futures at tick 2. For June core PCE, it changed tick-2 requests in 10 futures and the closing forecast stayed the same in all 16. The local Qwen 3.5 9B run used 143 distinct report prompts. Its notes are model output and can misidentify a release, as happened for June core CPI in the June core PCE replay.

## Protected forecaster requests

The experimental live runner enables `investigation.protect_forecast_route` under coordinated search. The designated forecaster can spend its one archive request independently of current reading slots. The engine estimates the marginal information gain from reports it can read by close. It considers committed arrivals, remaining reading slots, and relay delays, and integrates over unread report values. It allocates direct requests before planning relay requests. An investigation world also stops updating the official forecast at its declared close, and archive search never schedules delivery on or after settlement.

The four-arm benchmark logs the forecaster's requests, unique arrivals, duplicate delivery attempts, deferred reads and calibrated evidence per tick. The same seeds and historical calibration are used throughout.

```sh
.venv/bin/python -m scripts.benchmark_forecast_routing \
  --readings experiments/persona-layer/evidence-interpretations-qwen9b.json \
  --output /tmp/prescience-forecast-routing.json
```

| Arm | Futures with all three reports at close | Closing Brier |
| --- | ---: | ---: |
| Original coordinated search | 68 of 384 | 0.278977 |
| Interpretation | 69 of 384 | 0.279004 |
| Protected routing | 384 of 384 | 0.279021 |
| Protected routing with interpretation | 384 of 384 | 0.279021 |

Both protected arms fetch one report at tick 1 in every future and reach the same forecast at each tick for every pair. The tick-2 Brier is 0.278216 for both protected arms, versus 0.268554 without protection. The full-evidence control independently matches the protected closing score. These are retrospective comparisons on the same 24 contracts.
