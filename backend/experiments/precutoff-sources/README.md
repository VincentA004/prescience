# Pre-cutoff evidence experiment

This experiment adds two Federal Reserve releases to every contract in the frozen 24-event macro validation set. The source pack contains 48 assignments from 15 distinct documents. Each case uses the latest release of each kind strictly before its original cutoff.

- The [Beige Book archive](https://www.federalreserve.gov/monetarypolicy/publications/beige-book-default.htm) supplies national labor and price context. The source records contain a short paraphrase of each edition. The Fed calendar gives the 2 p.m. Eastern release time. [Example release calendar](https://www.federalreserve.gov/newsevents/2026-september.htm)
- The [G.17 archive](https://www.federalreserve.gov/releases/g17/default.htm) supplies the seasonally adjusted monthly change in total industrial production, as printed in the original release’s summary table. Each frozen vintage records the release URL, UTC timestamp, and digest of the fetched HTML. The monthly releases are scheduled for 9:15 a.m. Eastern. [Example original release](https://www.federalreserve.gov/releases/g17/20260116/default.htm)

The experiment keeps the original outcomes, macro measurements, information-gain attention, persona seed, and random future seeds fixed across three arms.

| Arm | Added evidence |
| --- | --- |
| Original | Frozen validation inputs |
| Added context | Beige Book to the editor and observer at tick 1. G.17 to the reporter at tick 2. |
| Added predictor | Same inboxes. G.17 also becomes one calibrated predictor in the joint-release model. |

The model fits the extra feature against the existing historical training rows only (126 per family). For each row it uses the last archived industrial-production release before midnight UTC on the historical target release day. The original features, training rows, and covariance shrinkage are identical across models. The Beige Book remains social context in both expanded arms.

From `backend`:

```sh
.venv/bin/python -m scripts.experiment_precutoff_evidence \
  --output /tmp/prescience-expanded-sources.json
.venv/bin/python -m scripts.experiment_precutoff_evidence \
  --platform oasis --pairs 2 --output /tmp/prescience-expanded-sources-oasis.json
```

The default runs 16 matched seeds per event and arm in memory and independently verifies the committed replays. The report records every score and replay digest. It also reports Brier improvements versus the original by family and a paired interval that resamples the eight reference months.

## Observed result

| Contract family | Original Brier | Added context | Added predictor |
| --- | ---: | ---: | ---: |
| All 24 | 0.2782 | 0.2782 | 0.2678 |
| Headline CPI | 0.2170 | 0.2170 | 0.2128 |
| Core PCE | 0.3283 | 0.3283 | 0.3319 |
| Unemployment | 0.2893 | 0.2893 | 0.2587 |

The predictor won 12 and lost 12 paired contracts. Its overall Brier gain was 0.0104, with a paired month-bootstrap 95% interval of −0.0061 to +0.0303. This is a retrospective test with eight month clusters. The OASIS cross-check reproduced the cohort scores using two matched seeds per arm.
