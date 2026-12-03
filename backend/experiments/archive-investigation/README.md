# Active archive investigation

An opt-in `investigation` block on a world scenario contains a `policy`, a `through_tick` deadline, and a `catalog` that maps evidence IDs to publication timestamps. The engine rejects missing catalog evidence and publication timestamps at or after the forecast cutoff. Only currently available evidence can be selected. An agent can spend one spare reading slot on a single request across the run, with a private delivery on the next tick. A requested report goes through the usual inbox, attention and repost path. The journal records request candidates, the chosen source, expected gain when used, and the matching delivery ID.

The benchmark branches all three policies from the same checkpoint with the same minor seed. It freezes published persona judgments, followers, pushed releases, and eight pre-cutoff sources per future. The archive opens at tick 1 while existing push deliveries retain their original dispatch ticks. Search never sees unread numeric values when ranking a report. Random search samples uniformly from available unseen sources. Information-gain search conditions on what the agent has read and their starting belief. Equal gains are resolved by the same seeded selection rule.

Each of the 24 contracts has 16 matched futures with 16 agents. Three of the eight reports contribute measurements to the frozen forecast model. The other five are contextual material. Brier is scored on each contract's average forecast. Uncertainty estimates resample the eight reference months. The raw result includes searches, deliveries, read order, social shares, and probability paths.

From `backend`:

```sh
.venv/bin/python -m scripts.benchmark_archive_investigation \
  --output /tmp/prescience-archive-validation.json
.venv/bin/python -m scripts.benchmark_archive_investigation \
  --platform oasis --event KXPCECORE-26JUN-T0.2 \
  --output /tmp/prescience-archive-oasis-june.json
```

## Observed result

| Policy | Mean Brier | Calibrated reports read by the forecaster per future | Futures reading all three |
| --- | ---: | ---: | ---: |
| Push only | 0.2760 | 1.90 | 0 |
| Random search | 0.2781 | 2.11 | 43 |
| Information-gain search | 0.2790 | 2.04 | 16 |

Both search arms made 5,449 requests. Information-gain search requested a calibrated report every time, but the most-requested report in each future drew an average of 13.19 requests. Under random search the most-requested calibrated report averaged 2.85. Each agent ranks sources based on its own observations, so many agents can query the same report before learning what others requested.

Push only reproduced all 24 forecasts from the prior full-profile persona run. The point estimates favor push only. The paired 95% Brier-gain intervals were −0.0105 to +0.0070 for random versus push only and −0.0134 to +0.0073 for information gain versus push only. This retrospective cohort does not establish a reliable ranking.

In June core PCE future 10, the forecaster used its spare slot to request the June PPI report. Archive delivery and reading occurred at tick 3. Under push only, the available relays would have delivered it at tick 4. The official forecast moved from 1.18% to 0.77% at the deadline. This example was selected from the completed benchmark.

## Coordinated information gain

The `coordinated_gain` policy adds a shared reservation count per report. Relays still compute their own expected information gain. Each existing reservation halves a report's ranking score for the next relay. Request order rotates deterministically with the future seed and tick. Reservations include pending and delivered archive requests. The ledger exposes request counts, while agents still need a private delivery or a repost to read the report. A report can be requested more than once when the remaining expected gain is high. The designated forecaster uses undiscounted gain when making a direct request, since another agent's reservation does not guarantee a timely repost.

The benchmark command now includes coordinated gain as a fourth arm. It uses the same scenario, materialized checkpoint, persona profiles, source draws, push schedule, deadline and seeds as the first three arms. It also reports how many distinct calibrated reports were requested, how concentrated the requests were, and how many of the calibrated reports reached the forecaster in time.

On the frozen 24 events, coordination spread requests across all three calibrated reports in every future. The most-requested calibrated report averaged 6.46 requests, down from 13.19 with independent information gain. The forecaster read all three calibrated reports in 68 of 384 futures, up from 16 with independent search and 43 with random search. Brier was 0.278977 versus 0.278973 with independent information gain. The paired 95% gain interval crossed zero (−0.00135 to +0.00141). Push only retained the lowest Brier point estimate, 0.275999. The three control arms reproduced their previous traces exactly.

## Full-evidence baseline

The full-evidence run guarantees that the designated forecaster receives all three calibrated reports on their existing simulated push ticks and has enough reading slots to finish by tick 2. It uses the same 24 events, 16 agents, 16 future seeds per contract, eight-report draws, and historical joint-release model. Archive search is disabled in this arm. The five contextual reports do not directly enter the probability calculation.

The comparison recreates and verifies each archived control checkpoint and independently recomputes both controls' forecasts from their actually read source subsets. It runs and verifies the full-evidence world on every matched seed. The two diagnostics answer different questions. Leave-one-out evaluates the full model with one predictor removed. The source-addition attribution starts from the reports each control actually read, adds the missing reports in every possible order, and averages each report's contribution to the change in contract Brier. These contributions sum to the full-versus-control difference. All results are retrospective.

After running the four-arm investigation benchmark above, run this from `backend`:

```sh
.venv/bin/python -m scripts.benchmark_full_evidence \
  --controls /tmp/prescience-archive-validation.json \
  --output /tmp/prescience-full-evidence.json
```

| Contract family | Push only | Coordinated search | Full evidence |
| --- | ---: | ---: | ---: |
| All 24 | 0.2760 | 0.2790 | 0.2790 |
| Headline CPI | 0.2148 | 0.2197 | 0.2193 |
| Core PCE | 0.3294 | 0.3300 | 0.3361 |
| Unemployment | 0.2838 | 0.2873 | 0.2817 |

Full evidence improved nine contracts and worsened 15 against push only. The paired 95% interval for its average Brier increase was −0.0029 to +0.0091. Full evidence and coordinated search differed by 0.000044 overall. Their separate family results show how the cohort averages can hide offsetting changes.

Versus coordinated search, only two newly read features changed cohort Brier. Adding prior core PCE raised Brier by 0.002033 and adding prior core PPI lowered it by 0.001989, for a net increase of 0.000044. Versus push only, prior core PCE and prior headline CPI made the largest positive contributions to Brier loss. Prior core PPI made the largest negative contribution. These are cohort-specific effects of adding reports to actual reading histories, averaged across all possible source-addition orders.
