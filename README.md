# Prescience

Prescience is an engine for simulating, replaying, and forking forecasts. Start from one world, run many possible futures, and combine their predictions. Pick any run to see how its forecast changed, or rewind to a checkpoint and create a new future by changing when a report arrives, who sees it, or which rule the actors follow.

## How the project changed

I started with a question about social forecasting. Could predicted brain responses to news help simulated actors decide what to repost, and would that make the group better at forecasting? The proposal used TRIBE v2 to estimate cortical responses to articles and used their similarity to published emotion patterns to drive a repost controller in MiroFish.

The held-out text test got **9 of 18** target comparisons and **5 of 18** neutral comparisons in the expected direction. The proposal required at least 12 of 18 in each category. I shifted the project toward a problem the original experiment exposed. To tell whether a sharing rule helps, I needed to know exactly what each actor saw, what changed in the forecast, and what would have happened under a different rule from the same starting point. That became the engine. [Original proposal](docs/proposal.pdf) · [Research notes](docs/research-and-validation.md)

## Run the demo

Use Python 3.11 or 3.12, `uv`, and Node.js 20.19 or later in the 20.x series, or 22.12 or later. Install the dependencies and start the demo from the repository root.

```bash
npm run setup:all
npm run demo
```

Open [localhost:3000](http://localhost:3000/) to run the React and Tailwind demo with bundled evidence and models. It needs no API credentials. Use Space to play or pause, the arrow keys to step, and F for fullscreen where supported.

### Quick check

Run `./check.sh` from the repository root after setup. For the Python-only setup, use `uv sync --locked --project backend` first. The check runs the fast Prescience pytest suite offline against bundled fixtures. The `start` tag preserves the upstream baseline from before the Prescience engine and its tests. [Upstream MiroFish baseline](https://github.com/666ghj/MiroFish/commit/7657031ac01184afe2cb220f5ee3545573b5e843)

## What the engine does

- **Simulate many futures.** Run one saved world under multiple seeds. Actors carry their own evidence history and have limits on what they can read and repost. Each future produces a forecast, and the ensemble shows the mean and the range across futures.
- **Replay and create a custom future.** Restore a checkpoint before a planned change, edit the release timing, audience, or policy, and run both branches with matched seeds. Compare the same tick in each branch to see how the edit changed the evidence and forecasts.

OASIS executes the social actions. Prescience controls the clock, who can receive each source, what actors read, and how forecasts are calculated. At every committed tick it saves world and actor state in a hash-linked journal. Deterministic replay runs the saved continuation again with the same checkpoint and seed and verifies the transition and state hashes. You can trace a probability back to the reports the actor actually read. [MiroFish](https://github.com/666ghj/MiroFish) · [OASIS](https://github.com/camel-ai/oasis)

## Walk through a real Kalshi contract

The demo asks whether **June 2026 core PCE inflation would exceed 0.2%**. The first published reading was **0.1%**, and the contract settled **No**. This is a retrospective replay with dated evidence and a separate settlement record. [Contract and evidence](backend/fixtures/macro_ensemble_validation/events.json) · [Settlements](backend/fixtures/macro_ensemble_validation/comparisons.json)

1. **Simulation.** Pick one of the 16 futures and follow the reports through the actor network. The forecast starts at **36.81% Yes**, falls to **1.18%** when the Reporter reads core CPI, and closes at **0.77%** after the Reporter reads producer prices. The Reporter has one reading slot left and chooses the report with the largest expected reduction in uncertainty. Select **Ensemble** to see the aggregate. The delivery order varied across futures, and all 16 ended with the same forecast because the Reporter read the same evidence.
2. **Timeline rewrite.** Move core CPI to after close and rerun the same seeds. The ensemble closes at **22.42% Yes**. Switch between the recorded and alternate timelines at the same tick to see how the forecast changes when CPI arrives too late.
3. **Actor gain.** At T2, inspect the Researcher and Analyst to see their separate forecasts from the reports they read. Actor gain ranks reposts by expected information gain across followers, using simulated read receipts for reports the sender has also read. Switch to **Current engine** to compare the same future and tick. In June, each specialist had one report to share before close, so both policies delivered the same evidence and closed at **0.77% Yes**. [Verified paired replay](frontend/src/replays/june-sharing-comparison.json)

## Validation on 24 contracts

The validation set has one contract from each of three families for every reference month from **January through August 2026**.

- **8 headline CPI contracts** ask whether the monthly increase exceeds **0.2%**.
- **8 core PCE contracts** ask whether the monthly increase exceeds **0.2%**. The June demo is one of these eight.
- **8 unemployment contracts** ask whether the seasonally adjusted U-3 rate exceeds **4.2%**.

These events fit the engine because they have explicit Yes/No settlement rules, dated public reports, and a cutoff for what the simulation can see. Core PCE lets us test how other releases, such as CPI and producer prices, reach the Reporter before PCE is published. The CPI and unemployment cases use previously released indicators to test the same evidence and attention rules on different economic targets. The frozen contract list records the cutoff and settlement rule for every case. [Validation set](backend/fixtures/macro_ensemble_validation/events.json) · [Dated candidate reports](backend/fixtures/macro_ensemble_validation/attention-evidence.csv)

The table reports mean Brier scores on the same 24 retrospective contracts. Lower is better. Stock MiroFish and β=0 are archived controls. The latest Prescience variant uses the joint release model, additional pre-cutoff reports, information-gain attention, and Actor gain sharing.

| Event family | Stock MiroFish | β=0 control | Prescience (Actor gain) |
| --- | ---: | ---: | ---: |
| Headline CPI | 0.345 | 0.362 | **0.217** |
| Core PCE | 0.341 | 0.352 | **0.328** |
| Unemployment | 0.189 | **0.173** | 0.289 |
| **All 24 contracts** | 0.292 | 0.296 | **0.278** |

A flat 50% forecast scored **0.250** across all 24. On the 19 contracts with usable pre-cutoff quotes, the Kalshi midpoint scored **0.132** and Prescience scored **0.289**. [Archived control protocol](docs/research-and-validation.md#reproduce-the-24-contract-kalshi-benchmark) · [Recorded results](docs/results.json)

In the paired attention test, information gain lowered mean Brier by **0.011** compared with engagement, with a 95% interval of **−0.032 to +0.060**. The paired sharing test kept information-gain attention fixed and verified **768 futures** across **384 matched pairs**. Actor gain tied the current engine on all 24 contracts. It changed reposts scheduled for after close, while every sender had at most one candidate at a time before close. The benchmark leaves open whether Actor gain helps when several reports compete for a repost before the deadline. [Paired attention and sharing results](docs/results.json)

### Reproduce the forecasting runs

Run these commands from the repository root after setup.

```bash
cd backend
mkdir -p uploads
RUN=$(mktemp -d "$PWD/uploads/prescience-attention.XXXXXX")

uv run python -m scripts.compare_macro_attention \
  --event KXPCECORE-26JUN-T0.2 --output "$RUN/june"
uv run python -m scripts.compare_macro_attention --output "$RUN/cohort"
uv run python -m scripts.demo_forecast_server --export-sharing "$RUN/june-sharing.json"
uv run python -m scripts.compare_macro_sharing --output "$RUN/cohort-sharing"
```

The benchmark commands write `comparison.json` with forecasts and scores. The June export writes the paired frames used in the browser. The detailed protocols and earlier experiments are in the research guide. [Research and validation](docs/research-and-validation.md)

## An illustrative bank fork

In a fictional bank run, six depositors hear a rumor. Fork after tick zero and give two connected depositors a verified reserve statement in one branch. OASIS records who reposts it, and a cash ledger records withdrawals and failed payments. In the saved synthetic scenario, **1,024 of 1,024** baseline futures and **12 of 1,024** early-disclosure futures had a liquidity failure. The rates reflect the scenario's assumptions about depositor beliefs, incentives, and payment rules. Open `/bank` in the demo to inspect a matched pair. [Scenario](backend/fixtures/world_simulation/liquidity-run.json) · [Recorded results](docs/results.json)

Run these commands from `backend` to reproduce a smaller bank ensemble.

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

The ensemble's `report.json` lists outcomes and representative replays. Run `uv run python -m scripts.run_world_ensemble replay --output "$RUN/futures" --job JOB_ID` to open a saved future, or `uv run python -m scripts.run_world_ensemble resume --output "$RUN/futures"` to resume an interrupted ensemble. [Export a bank replay](docs/research-and-validation.md#refresh-the-browser-bank-replay)

## Other project resources

The CPI-only replay is at `/forecasts`, and the matched attention-policy experiment is at `/forecasts?tab=fork`. The upstream MiroFish workspace is at `/mirofish`. For its simulation and graph workflows, copy `.env.example` to `.env`, configure LLM and Zep credentials, and run `npm run dev`. [Upstream setup](https://github.com/666ghj/MiroFish/blob/7657031ac01184afe2cb220f5ee3545573b5e843/README.md) · [Weekly claims ablation](docs/claims-signal-validation.md) · [License](LICENSE)

## Credits / Agent Assistance

- Vincent Allam led the project, designed the experiments, and reviewed the results.
- Codex assisted with implementation, testing, and documentation.
