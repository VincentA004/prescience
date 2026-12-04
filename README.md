# Prescience

**Prescience is a simulation engine for forecasting economic events through peer-to-peer information exchange.** Agents read economic releases, search for evidence, and pass reports to one another. Prescience runs the same starting world across many slightly different futures and averages their closing probabilities into one forecast.

The browser studio runs on Prescience's own simulation runtime. It schedules reports and reposts, tracks what each agent knows, and computes the forecast at each tick. OASIS was part of the original research plan and remains available for separate command-line experiments.

Every forecast has a replay. Scrub through a future to see who knew what, when they learned it, and how their beliefs and actions changed. Fork the world, change a report's delivery or an agent's behavior, and rerun on the same seeds to see where the two timelines diverge.

## Run the demo

Use Python 3.11 or 3.12, `uv`, and Node.js 20.19 or later in the 20.x series, or 22.12 or later. Install the dependencies and start the demo from the repository root.

```bash
npm run setup:all
npm run demo
```

Choose a contract and a future, then use the timeline to step through the run. The demo uses bundled evidence and recorded LLM judgments and runs without API credentials. [Open the local demo](http://localhost:3000/)

### Quick check

Run `./check.sh` from the repository root after setup. For the Python-only setup, use `uv sync --locked --project backend` first. The check runs the fast Prescience pytest suite offline against bundled fixtures. The `start` tag preserves the upstream baseline from before the Prescience engine and its tests. [Upstream MiroFish baseline](https://github.com/666ghj/MiroFish/commit/7657031ac01184afe2cb220f5ee3545573b5e843)

## Walk through a real Kalshi contract

The demo asks whether **June 2026 core PCE inflation would exceed 0.2%**. The first published reading was **0.1%**, and the contract settled **No**. This is a retrospective replay with dated evidence and a separate settlement record. [Contract and evidence](backend/fixtures/macro_ensemble_validation/events.json) · [Settlements](backend/fixtures/macro_ensemble_validation/comparisons.json)

1. **Replay.** Open `/forecasts`, select June Core PCE and Future 01, then go to T1. The forecast falls from **36.81% to 1.18% Yes** when Maya Chen reads June core CPI. Click the forecast change to open the report.
2. **Inspect an agent.** Select Maya and advance to T2. The sidebar shows her belief before and after the tick, the report she read, and her recorded LLM interpretation.
3. **Compare.** Move the scheduled June Core CPI delivery to T4 and run the 16 matched futures. At T1, the fork still shows **36.81% Yes** while the original shows **1.18% Yes**. The archive can deliver the report before the scheduled push, so scrub forward to see when it reaches Maya.

Compare saves each fork to the local SQLite queue. The editor shows how many futures have been verified. After a refresh or server restart, open Compare again to recover the latest fork for that contract. Completed futures stay saved, and interrupted futures resume from their checkpoints after their worker leases expire. The default database is `backend/uploads/investigation-runs.sqlite3`.

## Why model information flow?

Fama's efficient-market hypothesis treats prices as reflecting available information. Grossman and Stiglitz showed why perfect informational efficiency breaks down when gathering information is costly. In a randomized experiment on a social network, Bakshy and colleagues found that exposure to friends' posts made people more likely to share the same information and to share it sooner. Prescience asks which evidence reaches the forecast before close when agents have limited attention and different access. [Fama, 1970](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1970.tb00518.x) · [Grossman and Stiglitz, 1980](https://www.pims.math.ca/files/Grossman_Stiglitz1980.pdf) · [Bakshy et al., 2012](https://arxiv.org/abs/1201.4145)

## How the Prescience engine works

### Persona judgments and seeded behavior

A **master seed** selects fictional agents with occupations, biographies, cities, and time zones. An LLM uses the profile and a historical base rate to set each agent's starting judgment. Geography also matters during the run. Local work hours can change how many reports an agent can read.

A **future seed** varies intrinsic traits such as exploration, willingness to share, reaction intensity, and repost delay. When an agent reads a new report, a recorded LLM interpretation supplies a stance on the event, a follow-up topic, and a sharing priority. The demo uses four professional perspectives for these interpretations. Seeded rules combine those signals with the agent's traits and the state of the network to decide what happens next. Each contract runs 16 futures with 16 agents and eight reports per future. [Persona layer and experiments](backend/experiments/persona-layer/README.md)

### Calibrated forecasts and information gain

The engine fits a joint Gaussian over the economic release $Y$ and related economic measurements. For a set of reports $S$ the forecaster has read, it conditions on their measured values $x_S$. The resulting conditional mean $\mu_{Y\mid S}$ and standard deviation $\sigma_{Y\mid S}$ give the probability that $Y$ exceeds the contract's settlement boundary $\tau$.

$$
p(S) = \Pr(Y > \tau \mid x_S)
     = 1 - \Phi\!\left(\frac{\tau - \mu_{Y\mid S}}{\sigma_{Y\mid S}}\right).
$$

Agents have personal beliefs that reflect their starting judgments and reading histories. The official forecast uses the calibrated reports read by the designated forecaster. To rank an unread report $r$, the engine uses the expected reduction in binary entropy $h_2$, measured in bits and averaged over the report's possible values.

$$
\operatorname{IG}(r \mid S)
= h_2\!\left(p(S)\right)
- \mathbb{E}_{X_r \mid x_S}\!\left[h_2\!\left(\Pr(Y > \tau \mid x_S, X_r)\right)\right].
$$

Coordinated search considers evidence already scheduled to arrive, remaining reading slots, and whether a repost can reach the forecaster before close. The ensemble forecast averages the closing probabilities across the seeded futures. [Shannon, 1948](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) · [Forecast and information-gain implementation](backend/app/prescience/information_forecast.py)

### Replay and fork

Each tick saves report deliveries, reading decisions, agent state, archive requests, reposts, and forecasts in a hash-linked journal. A replay recomputes the same transitions from the saved checkpoint and seed and verifies the hashes. Compare pairs an original future with a custom fork on the same seed. The studio exposes report timing and agent traits. World scenarios can also specify initial beliefs, evidence, audiences, and the follower graph. [World simulation](backend/app/prescience/world_simulation.py) · [Verified replay tooling](backend/scripts/world_future.py) · [OASIS](https://github.com/camel-ai/oasis)

### Tech stack

- **Studio.** React and Vite power Replay and Compare. D3 and Canvas draw the globe and report paths. A Flask API serves the tick traces and runs custom forks. [Studio](frontend/src/studio/investigation/Investigation.jsx) · [Demo API](backend/scripts/demo_investigation.py)
- **Simulation.** The Prescience Python runtime advances each active future in memory, and NumPy computes forecasts and information gain. The studio uses saved judgments generated by Qwen 3.5 via Ollama. [World simulation](backend/app/prescience/world_simulation.py) · [Interpretation runner](backend/scripts/elicit_evidence_interpretations.py)
- **Durable batch execution.** Independent future jobs run in parallel Python workers backed by a SQLite queue. Expired leases can be reclaimed, completed jobs survive a restart, and retrying the same result does not create a duplicate completion. The runner independently replays each result and verifies its hashes before aggregation. A separate HTTP coordinator allows policy-fork workers to run on other machines on a trusted network. [Batch runner](backend/scripts/run_world_ensemble.py) · [Job queue](backend/app/prescience/fork_queue.py) · [Policy-fork coordinator](backend/scripts/prescience_fork_service.py)

## Where Prescience started

I started by asking whether predicted brain responses to news could help simulated actors decide what to repost. The original experiments used MiroFish and OASIS for the social simulation and TRIBE v2 to estimate cortical responses to articles. The held-out text test reached **9 of 18** target comparisons and **5 of 18** neutral comparisons in the expected direction, below the gate of 12 of 18 in each category. [MiroFish](https://github.com/666ghj/MiroFish) · [OASIS](https://github.com/camel-ai/oasis)

That experiment made the next problem clear. To test whether a sharing rule helped, I needed a record of exactly what each actor saw and a way to replay the same world with a different rule. That became the foundation for Prescience. [Original proposal](docs/proposal.pdf) · [Research notes](docs/research-and-validation.md)

## Validation on 24 contracts

The validation set has one contract from each of three families for every reference month from **January through August 2026**.

- **8 headline CPI contracts** ask whether the monthly increase exceeds **0.2%**.
- **8 core PCE contracts** ask whether the monthly increase exceeds **0.2%**. The June demo is one of these eight.
- **8 unemployment contracts** ask whether the seasonally adjusted U-3 rate exceeds **4.2%**.

These events fit the engine because they have explicit Yes/No settlement rules, dated public reports, and a cutoff for what the simulation can see. Core PCE lets us test how other releases, such as CPI and producer prices, reach the Reporter before PCE is published. The CPI and unemployment cases use previously released indicators to test the same evidence and attention rules on different economic targets. The frozen contract list records the cutoff and settlement rule for every case. [Validation set](backend/fixtures/macro_ensemble_validation/events.json) · [Dated candidate reports](backend/fixtures/macro_ensemble_validation/attention-evidence.csv)

The table reports mean Brier scores on the same 24 retrospective Kalshi contracts. Lower is better. Neutral (β=0) and Stock MiroFish are archived controls. Current Prescience uses frozen LLM interpretations and protected forecast routing. For each contract, it averages the 16 closing forecasts before scoring. [Current studio validation](backend/experiments/persona-layer/README.md#protected-forecaster-requests)

| Event family | Neutral (β=0) | Stock MiroFish | Current Prescience |
| --- | ---: | ---: | ---: |
| Headline CPI | 0.3621 | 0.3453 | **0.2193** |
| Core PCE | 0.3521 | 0.3412 | **0.3361** |
| Unemployment | **0.1729** | 0.1894 | 0.2817 |
| **All 24 contracts** | 0.2957 | 0.2919 | **0.2790** |

A flat 50% forecast scored **0.2500** across all 24. On the 19 contracts with usable pre-cutoff quotes, the Kalshi midpoint scored **0.1315** and current Prescience scored **0.2852**. [Archived control protocol](docs/research-and-validation.md#reproduce-the-24-contract-kalshi-benchmark) · [Recorded control results](docs/results.json)

In the paired attention test, information gain lowered mean Brier by **0.011** compared with engagement, with a 95% interval of **−0.032 to +0.060**. The paired sharing test kept information-gain attention fixed and verified **768 futures** across **384 matched pairs**. Actor gain tied its matched baseline on all 24 contracts. It changed reposts scheduled for after close, while every sender had at most one candidate at a time before close. The benchmark leaves open whether Actor gain helps when several reports compete for a repost before the deadline. [Paired attention and sharing results](docs/results.json)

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

## Engine capacity and limits

| Scope | Current configuration |
| --- | --- |
| Studio and Kalshi validation | 24 contracts, with 16 futures per contract per arm, 16 agents per future, and eight reports over three ticks. |
| Seeded persona generator | 2–16 agents per world. It has 16 roles with four fictional profiles per role, for 64 possible profiles. |
| Batch size | The command-line runner can queue up to 1,024 futures per arm. A matched batch can pair 1,024 original futures with 1,024 forks. |
| Concurrent execution | The command-line runner supports up to 32 local workers. The studio runs the 16 futures in each arm sequentially. |

The studio assigns its personas to four professional perspectives for LLM report interpretation. Three of the eight reports per future supply calibrated measurements for the official forecast. The rest can change what agents read, search for, or share. The 24-contract validation used the studio configuration. [Persona and validation setup](backend/experiments/persona-layer/README.md) · [Batch size limit](backend/app/prescience/world_ensemble.py) · [Worker limit](backend/scripts/run_world_ensemble.py)

## Other project resources

The investigation studio opens on June core PCE at `/forecasts`. Choose a contract, then open Compare to edit a fork and replay it against the original on the same 16 coordinated-search seeds. The globe uses Natural Earth public-domain land and coastline geometry. The upstream MiroFish workspace is at `/mirofish`. For its simulation and graph workflows, copy `.env.example` to `.env`, configure LLM and Zep credentials, and run `npm run dev`. [Upstream setup](https://github.com/666ghj/MiroFish/blob/7657031ac01184afe2cb220f5ee3545573b5e843/README.md) · [Weekly claims ablation](docs/claims-signal-validation.md) · [License](LICENSE)

## Credits / Agent Assistance

- Vincent Allam led the project, designed the experiments, and reviewed the results.
- Codex assisted with implementation, testing, and documentation.
