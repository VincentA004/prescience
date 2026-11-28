# Prescience

Prescience is a replayable forecasting simulator built on [MiroFish](https://github.com/666ghj/MiroFish) and [OASIS](https://github.com/camel-ai/oasis). Actors form beliefs from dated evidence, share what they have seen, and make decisions. You can fork a saved world, change an intervention, and audit what happened in each branch.

## 1. Liquidity fork demo

Six depositors face different cash needs and incentives. Fork the world after tick zero and disclose the bank's reserve statement to two connected depositors. Each pair of futures shares its random stream, so the two runs differ by the disclosure. OASIS records native reposts, and a separate ledger settles withdrawals and liquidity failures. [Scenario](backend/fixtures/world_simulation/liquidity-run.json)

Run from the repository root with Python 3.11 or 3.12 and `uv`. The demo uses the actor-state policy and needs no model API key.

```bash
cd backend
uv sync --locked
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/liquidity-demo.XXXXXX")

uv run python scripts/run_world_simulation.py run \
  --scenario fixtures/world_simulation/liquidity-run.json \
  --through 0 --output "$RUN/parent"

uv run python scripts/run_world_ensemble.py run --from-run "$RUN/parent" \
  --at 0 --through 4 --pairs 64 --intervene reserve-disclosure \
  --audience contact-leads --workers 4 --output "$RUN/futures"
```

Open `$RUN/futures/report.json` for the failure rate in each arm, paired outcomes, and representative replay paths. Pass a representative directory to `run_world_simulation.py trace --run … --actor broker` to inspect one depositor's decisions, or use `run_world_ensemble.py replay --output "$RUN/futures" --job JOB_ID` to materialize a particular future. If the coordinator is interrupted, use `run_world_ensemble.py resume --output "$RUN/futures"`.

The recorded capacity run used four local worker processes and verified **2,048 futures in about 73 seconds**. In that synthetic scenario, **1,024 of 1,024** baseline futures and **12 of 1,024** disclosure futures ended in a liquidity failure. These frequencies describe the scenario's rules and assumptions. [Recorded results](docs/results.json)

## 2. Matched Kalshi benchmark

The retrospective set contains 24 resolved headline CPI, core PCE, and unemployment contracts from January through August 2026. The three arms used the same pre-cutoff evidence and starting ballots. Stock MiroFish and β=0 used one pinned hosted Qwen endpoint. The Prescience forecast averages 16 audited OASIS futures per contract. [Frozen questions and sources](backend/fixtures/macro_ensemble_validation/events.json) · [Separate outcomes and quotes](backend/fixtures/macro_ensemble_validation/comparisons.json)

| Event family | Stock MiroFish | β=0 | Prescience |
| --- | ---: | ---: | ---: |
| Headline CPI | 0.345 | 0.362 | **0.221** |
| Core PCE | **0.341** | 0.352 | 0.401 |
| Unemployment | 0.189 | 0.173 | **0.136** |
| **All 24 events** | 0.292 | 0.296 | **0.253** |

Lower Brier is better. A flat 50% forecast scored 0.250. On the 19 contracts with usable pre-cutoff quotes, Kalshi scored 0.132 and Prescience scored 0.256. In this benchmark each event had one scored release. Prescience's numerical forecast and all its futures agreed. [Per-event and aggregate results](docs/results.json)

### Reproduce the forecasts

From `backend`, run the frozen Prescience benchmark using the bundled evidence and separate outcomes. This step requires no inference provider.

```bash
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/macro-validation.XXXXXX")
MACRO_SET=fixtures/macro_ensemble_validation

uv run python scripts/benchmark_macro_ensemble.py --events "$MACRO_SET/events.json" \
  --comparisons "$MACRO_SET/comparisons.json" --futures 16 --workers 4 \
  --output "$RUN/prescience"
```

For the matched controls, cache the stock recommender at its pinned revision.

```bash
uv run python -c 'from huggingface_hub import snapshot_download; snapshot_download("Twitter/twhin-bert-base", revision="82ac392ce81f94560c391311ee2ddd024c5ac1fc")'
```

The recorded comparison used OpenRouter and incurred about $0.18 in inference charges. Supply `OPENROUTER_API_KEY` through the environment before running the hosted controls.

```bash
export OPENROUTER_ALLOW_PAID=1
export OPENROUTER_MODEL=qwen/qwen3.5-9b-20260310
export OPENROUTER_PAID_PROVIDER=deepinfra/bf16

uv run python scripts/benchmark_macro_controls.py prepare --provider openrouter --root "$RUN/controls"
uv run python scripts/benchmark_macro_controls.py run --root "$RUN/controls"
uv run python scripts/benchmark_macro_controls.py score --root "$RUN/controls" \
  --prescience "$RUN/prescience/report.json"
```

The scorer audits both control traces and reruns Prescience with their shared starting ballots. It writes `$RUN/controls/comparison.json`. To make a local comparison, serve `qwen3.5:9b` in Ollama and run `prepare` with its default provider in a fresh output directory. The local result records its own model digest.

### Compare attention policies on June core PCE

The June attention experiment uses the same real Kalshi contract and a joint forecast fitted to [126 historical first-release months](backend/fixtures/world_simulation/june-core-pce-first-releases.csv). The reporter reads June CPI first. Two native OASIS reposts deliver June PPI and May core PCE at the final tick, when the reporter has one reading slot. Each pair shares a checkpoint, seed, and numerical model. The two reports have equal engagement scores, so the current policy uses its source-ID tie-breaker. The information-gain policy ranks unread reports by the expected reduction in settlement uncertainty, measured in bits given evidence already read.

| Attention policy | Final report read | Yes probability | Brier score |
| --- | --- | ---: | ---: |
| Current engagement ranking | May core PCE | 1.44% | 0.000209 |
| Expected information gain | June PPI | 0.77% | 0.000059 |

The contract resolved No with a first-published value of 0.1%. The comparison covers one retrospective event and 16 matched OASIS pairs. [Recorded results](docs/results.json) · [June PPI release](https://www.bls.gov/news.release/archives/ppi_07152026.htm) · [May PCE release](https://www.bea.gov/news/2026/personal-income-and-outlays-may-2026)

From `backend`, reproduce it with the bundled release history and no provider credentials.

```bash
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/june-attention.XXXXXX")
uv run python -m scripts.compare_june_attention --output "$RUN/run"
```

Open `$RUN/run/comparison.json` for both decisions, scores, and replay paths. Use the world runner's `trace` command with either replay path and `--actor reporter` to inspect the attention scores and forecast inputs. The runner saves `forecasts.json` before loading the settlement record.

### Run the attention comparison on all 24 contracts

The cohort comparison uses the same one-slot protocol on eight contracts per event family. Each joint model uses 126 earlier first-release months. Core PCE uses same-month core CPI as its starting evidence, then offers same-month PPI and prior core PCE. Headline CPI starts with the prior CPI release and offers prior PPI and unemployment. Unemployment starts with the prior unemployment release and offers prior CPI and PPI. Each candidate's first-release date precedes the frozen contract cutoff. [Training data](backend/fixtures/macro_ensemble_validation/attention-training.csv) · [Candidate evidence](backend/fixtures/macro_ensemble_validation/attention-evidence.csv)

```bash
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/macro-attention.XXXXXX")
uv run python -m scripts.compare_macro_attention --output "$RUN/run"
```

The report scores once per contract after averaging the futures within each policy. It includes paired policy changes, the archived engine, the joint model before the final reading slot, and Kalshi midpoints on the quoted subset. Both candidate reports have equal engagement in this experiment, so current attention uses its source-ID tie-breaker.

Across 24 contracts, information gain scored 0.278 Brier, current attention scored 0.289, and the archived engine scored 0.253. The paired gain of 0.011 had an approximate 95% interval of −0.032 to +0.060 after resampling by reference month. Excluding the largest individual gain, the average change favored current attention by 0.009. [Recorded results](docs/results.json)

## How Prescience works

- **Actors and evidence.** Each actor tracks what it has observed, its private belief, limited attention, source trust, and decaying affect. The original external repost gate also supports a β=0 control.
- **World and replay.** Evidence arrives on a world clock. Native OASIS actions generate evidence receipts. A hash-linked journal records each checkpoint, and a local worker queue runs and verifies isolated continuations.
- **Forecasts and evaluation.** The matched runner collects private before-and-after ballots and checks citations against each actor's actual observations. The world runner revises probabilities from attended evidence. Both save forecasts separately from outcomes for scoring.

## Research and validation

The [original proposal](docs/proposal.pdf) tests whether TRIBE estimates can support emotion-conditioned sharing. The held-out text readout reached 9 of 18 expected target directions and 5 of 18 expected neutral directions. The proposal required 12 in each category. The [research guide](docs/research-and-validation.md) preserves the neural readout, actor-state, and forecasting experiments. The [weekly claims follow-up](docs/claims-signal-validation.md) compares additional evidence against the numerical and no-repost controls.

## Web app and baseline

The inherited MiroFish web app displays saved forecast ballots and Brier scores. The liquidity and ensemble workflows run from the CLI. To launch the web app from the repository root, copy `.env.example` to `.env`, configure the LLM and Zep credentials, then run `npm run setup:all` and `npm run dev`. The frontend uses port 3000 and the backend uses port 5001. Docker and additional setup details are in the [upstream documentation](https://github.com/666ghj/MiroFish/blob/7657031ac01184afe2cb220f5ee3545573b5e843/README.md).

The `start` tag preserves the file tree of [upstream MiroFish commit `7657031`](https://github.com/666ghj/MiroFish/commit/7657031ac01184afe2cb220f5ee3545573b5e843). Prescience builds on the work of the MiroFish and CAMEL-AI OASIS contributors. [License](LICENSE)
