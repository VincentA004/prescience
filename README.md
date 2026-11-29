# Prescience

Prescience is a **universe simulator for replayable forecasts and controlled what-if experiments**. It builds on [MiroFish](https://github.com/666ghj/MiroFish) and [OASIS](https://github.com/camel-ai/oasis). Actors see dated evidence, decide what to read or share, and update a forecast before a deadline.

## Quick check

With Python 3.11 or 3.12 and `uv`, run `uv sync --locked --project backend` once, then run `./check.sh` from the repository root. The check runs the fast Prescience pytest suite offline against bundled fixtures. The `start` baseline predates the Prescience engine and its tests.

## Two ways to use the engine

- **Simulate many futures.** Start from one saved world and sample continuations under the same rules. Aggregate outcomes or probabilities across the runs and inspect the path behind any result.
- **Replay and fork a forecast.** Reconstruct a saved run, return to a checkpoint, and change one rule. Schedule a disclosure to selected actors or switch the forecaster's attention policy. Run the original and alternate branches with matched seeds to see where their decisions and forecasts diverge.

OASIS executes the social actions. Prescience controls the world clock, actor access to evidence, forecast calculation, and branch verification. Each committed tick records the world and actors' state in a hash-linked journal. The verifier reruns deterministic continuations from the checkpoint and checks the transition and state hashes. This makes the forecast traceable to the reports that actors actually attended.

## The real forecasting example

**Will June 2026 core PCE inflation exceed 0.2%?** Open **Simulation** and replay three releases across 16 audited futures. The joint model starts at **36.81% Yes**, moves to **1.18%** when the reporter reads core CPI, and closes at **0.77%** after reading producer prices. May core PCE reaches the reporter and is deferred under the one-slot attention rule. Select **Ensemble** in the forecast inspector to see the mean across all 16 futures. **Validation** shows the first-published reading of **0.1%**, which resolved the contract **No**. [Frozen contract and evidence](backend/fixtures/macro_ensemble_validation/events.json) · [Settlement record](backend/fixtures/macro_ensemble_validation/comparisons.json)

In **Timeline rewrite**, reschedule any of the three reports and run the joint model on the same 16 seeds. Scheduling core CPI after close raises the closing estimate to **22.42% Yes**. The original CPI-only replay and recipient and repost experiments are at `/forecasts`.

In **Simulation**, switch between **Actor gain** and **Current engine** at the same future and tick. Actor gain computes each actor's forecast from the reports they have read and chooses a repost by mean expected information gain across followers. The policy assumes senders can see follower read receipts for reports the senders have read. Both policies produced **0.77% Yes** and a **0.000059** Brier score in the 16-pair June replay. Each specialist had one eligible report to share before close, and both policies routed those same reports. The comparison verifies 32 OASIS runs from the same pre-release checkpoint and keeps the reporter's information-gain reading policy fixed. [Recorded replay](frontend/src/replays/june-sharing-comparison.json)

**Timeline experiments** in the studio also compares attention policies. Both branches start from the same checkpoint with the same fitted model, evidence, and one remaining reading slot. Both receive May core PCE and June producer prices. The engagement policy breaks a tie by source ID and reads May core PCE. Information gain ranks reports by how much they are expected to reduce uncertainty about settlement, given the evidence already read. It selects June producer prices.

| Attention policy | Final report read | Yes probability | Brier score |
| --- | --- | ---: | ---: |
| Engagement | May core PCE | 1.44% | 0.000209 |
| Information gain | June producer prices | 0.77% | 0.000059 |

### 24-contract Kalshi benchmark

All three columns score the same 24 retrospective contracts. Stock MiroFish and β=0 are archived control runs. The current Prescience baseline uses information-gain attention, a joint release model, and additional pre-cutoff reports. Lower mean Brier is better.

| Event family | Stock MiroFish | β=0 | Prescience (information gain) |
| --- | ---: | ---: | ---: |
| Headline CPI | 0.345 | 0.362 | **0.217** |
| Core PCE | 0.341 | 0.352 | **0.328** |
| Unemployment | 0.189 | **0.173** | 0.289 |
| **All 24 events** | 0.292 | 0.296 | **0.278** |

A flat 50% forecast scored **0.250**. On the 19 contracts with usable pre-cutoff quotes, Kalshi scored **0.132** and information-gain Prescience scored **0.289**. [Archived control protocol and reproduction commands](docs/research-and-validation.md#reproduce-the-24-contract-kalshi-benchmark)

The matched attention test held the model and reports fixed and verified **768 futures**. Information gain scored **0.278** Brier against **0.289** for engagement, with an approximate 95% interval of **−0.032 to +0.060** for the paired gain. The average gain was sensitive to the largest individual win. [Recorded results](docs/results.json)

The matched sharing test kept information-gain attention for the Reporter in both arms. Actor gain tied the current engine on all **24 contracts** with a mean Brier score of **0.278216**. Across **384 matched pairs**, the policies delivered the same reposts before close and the Reporter read the same evidence. Actor gain changed the reposts scheduled for after close in all 384 pairs. Before close, every sender had at most one candidate repost at a time. [Recorded results](docs/results.json)

### Run the forecast experiment

Use Python 3.11 or 3.12 and `uv`. From the repository root:

```bash
cd backend
uv sync --locked
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/prescience-attention.XXXXXX")

uv run python -m scripts.compare_macro_attention \
  --event KXPCECORE-26JUN-T0.2 --output "$RUN/june"

uv run python -m scripts.compare_macro_attention --output "$RUN/cohort"

uv run python -m scripts.demo_forecast_server --export-sharing "$RUN/june-sharing.json"

uv run python -m scripts.compare_macro_sharing --output "$RUN/cohort-sharing"
```

Open `comparison.json` in either output directory for forecasts, scores, and replay paths. Run `uv run python scripts/run_world_simulation.py trace --run REPLAY_DIR --actor reporter` to inspect the attention scores and forecast inputs from a replay. The experiment saves `forecasts.json` before loading settlements and requires no model API keys.

## An illustrative bank fork

Six depositors hear a rumor about a fictional bank. Fork after tick zero and give two connected depositors a verified reserve statement in one branch. OASIS records reposts, and the cash ledger records withdrawals and failed payments. In the recorded synthetic scenario, **1,024 of 1,024** baseline futures and **12 of 1,024** early-disclosure futures had a liquidity failure. These rates depend on the scenario's assumed beliefs, incentives, and payment rules. [Bank scenario](backend/fixtures/world_simulation/liquidity-run.json) · [Recorded results](docs/results.json)

From `backend`:

```bash
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/liquidity-demo.XXXXXX")

uv run python scripts/run_world_simulation.py run \
  --scenario fixtures/world_simulation/liquidity-run.json \
  --through 0 --output "$RUN/parent"

uv run python scripts/run_world_ensemble.py run --from-run "$RUN/parent" \
  --at 0 --through 4 --pairs 64 --intervene reserve-disclosure \
  --audience contact-leads --workers 4 --output "$RUN/futures"
```

The ensemble's `report.json` lists branch outcomes and representative replays. Materialize any saved future with `uv run python scripts/run_world_ensemble.py replay --output "$RUN/futures" --job JOB_ID`. Resume an interrupted ensemble with `uv run python scripts/run_world_ensemble.py resume --output "$RUN/futures"`.

## Browser demo and research

Use Node.js 20.19+ within the Node 20 series, or Node.js 22.12+, along with `uv` and Python 3.11 or 3.12. From the repository root, run `npm run setup:all` once, then `npm run demo`. The React and Tailwind workspace opens at [localhost:3000](http://localhost:3000/). The Prescience demo runs with bundled evidence and models and requires no API credentials.

In **Simulation**, select a future in the sidebar, step through the actor network, and switch the forecast inspector to **Ensemble** to see the aggregate. **Timeline rewrite** reruns the same seeds after a release-time edit. **Validation** shows the benchmark scores and individual contracts. Use **Space** to play or pause, the arrow keys to step, and **F** for fullscreen where supported. The attention-policy comparison is at `/forecasts?tab=fork`, the bank example is at `/bank`, and upstream MiroFish is at `/mirofish`. To use the upstream simulation and graph workflows, copy `.env.example` to `.env`, configure the LLM and Zep credentials, and use `npm run dev`. [Upstream setup and Docker instructions](https://github.com/666ghj/MiroFish/blob/7657031ac01184afe2cb220f5ee3545573b5e843/README.md)

The original proposal tested whether TRIBE estimates support emotion-conditioned sharing. The held-out text readout reached 9 of 18 target directions and 5 of 18 neutral directions, against a required 12 in each category. The research notes preserve those experiments and subsequent forecasting and weekly claims tests. [Original proposal](docs/proposal.pdf) · [Research and validation](docs/research-and-validation.md) · [Weekly claims ablation](docs/claims-signal-validation.md)

The `start` tag preserves the file tree of [upstream MiroFish commit `7657031`](https://github.com/666ghj/MiroFish/commit/7657031ac01184afe2cb220f5ee3545573b5e843). [License](LICENSE)

## Credits / Agent Assistance

- Vincent Allam led the project, designed the experiments, and reviewed the results.
- Codex assisted with implementation, testing, and documentation.
