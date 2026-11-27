# Does Prescience add signal on weekly jobless claims?

## Cohort and inputs

Use Kalshi's binary contracts on the U.S. Department of Labor's advance weekly initial jobless claims. Weekly claims are the primary family. Monthly unemployment is a separate replication because it has different inputs and fewer releases. This test evaluates one forecast per economic release.

At 24 hours before the normal market close, use the prior week's first published claims figure. Select the listed inclusive threshold nearest that figure, breaking ties toward the lower threshold. The selected contract must already be open. Use the latest two-sided hourly quote ending within the previous 24 hours. Require a midpoint from 0.20 to 0.80 and a spread no wider than 0.20. Record unavailable and ineligible releases without replacing them. Keep the contract, cutoff, quote, evidence vintages, model version, and predictions in the timestamped forecast record. Store the settlement separately.

The January 15 through September 24, 2026 archival screen is exploratory and comes from a different window than the earlier claims runs. The December 3 live pilot checks the mechanics using a live quote snapshot at an earlier forecast cutoff. For confirmation, lock the candidate and rules before the first of 60 consecutive release weeks. Require at least 40 eligible releases and score once after the window ends.

## Matched forecasts

Use the same quote and cutoff for every arm. The quote is a comparison forecast and a shared initial actor belief. Every blended arm uses the same fixed 25% candidate weight.

| Arm | Probability |
| --- | --- |
| Market | Pre-cutoff Kalshi midpoint |
| Market plus numerical model | 75% market and 25% standalone reference-class estimate |
| Market plus Prescience | 75% market and 25% Prescience world forecast |
| Market plus no relay | 75% market and 25% forecast from the same world with follower links removed |

The reference class uses weekly changes from the fixed December 31, 2025 ALFRED vintage. In the archival screen the prior official release supplies the only scored input. All three engine estimates can therefore agree exactly even when actors repost. A candidate for the social-layer test needs additional dated evidence with independently scored forecasts. Freeze the source rules and forecast mapping before enrollment and give the relay arms identical inputs and initial audiences.

## Mathematical test

For release `i`, let `y_i` be the binary outcome and `p_i` the predicted Yes probability. The loss is `(p_i - y_i)^2`. Subtract Prescience's loss from the comparison loss on the same contract. A positive mean difference favors Prescience.

- **Additional forecast signal** requires the market-plus-Prescience blend to improve mean Brier by at least 0.005 over the market, with the lower endpoint of its paired 95% interval above zero.
- **Additional simulation signal** requires the same evidence of improvement against both the market-plus-numerical and market-plus-no-relay controls. This distinguishes a successful direct model from a contribution by actor interactions.

Use a paired stationary bootstrap with 10,000 draws, a fixed seed, and an average block length of four consecutive release weeks. Resample the same calendar weeks within each pair, including gaps from ineligible weeks. This keeps related releases together. Report the number of eligible weeks, all mean losses, the paired intervals, and every documented exclusion. The interval is approximate and a passing result supplies evidence for this cohort and setup.

The runner replays historical forecasts and can save a live pilot before settlement. It uses the Prescience state-policy world with in-memory platform execution by default and supports audited native OASIS runs.

```bash
mkdir -p backend/uploads/joint-forecast-validation/data
curl -fsSL 'https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=ICSA&vintage_date=2025-12-31&cosd=2015-01-03&coed=2025-12-31' \
  -o backend/uploads/joint-forecast-validation/data/ICSA-2025-12-31.csv

uv run --project backend python backend/scripts/validate_claims_signal.py \
  --history backend/uploads/joint-forecast-validation/data/ICSA-2025-12-31.csv \
  --output backend/uploads/claims-signal-screen
```

[Kalshi weekly claims terms](https://assets.kalshi.com/contract_terms/JOBLESS.pdf) · [ALFRED vintage data](https://alfred.stlouisfed.org/help/downloaddata) · [Politis and Romano, The Stationary Bootstrap](https://doi.org/10.1080/01621459.1994.10476870)

## Independent-evidence follow-up

The observer gets the change in the last eligible Cboe VIX closes for the target and prior observation weeks. The reader gets the federal holiday flags for the same two workweeks. The reporter gets the prior claims release. The VIX input excludes scheduled exchange closures and same-day closes at the forecast cutoff. The calendar and volatility retain separate source IDs and forecasts even when their estimates happen to agree. [Cboe daily VIX data](https://www.cboe.com/tradable-products/vix/vix-historical-data/) · [Cboe holiday hours](https://www.cboe.com/about/hours/) · [Federal holiday calendar](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/)

A single regularized model estimates the incremental weekly claims changes from these inputs using the December 31, 2024 ALFRED vintage. Each actor receives the probability adjustment for its own evidence group. The numerical comparator takes both adjustments together using the same inputs and training. Both world arms keep the same followers, source delivery, and starting beliefs. Setting the actors' share budgets to zero disables native reposts in the ablation.

The new historical window screens weekly release dates from May 22 through December 25, 2025 using the same quote and strike rules. The report compares the fixed 25% blends with Kalshi, the original standalone reference class, the numerical model with both inputs, and the no-repost arm. The December 3, 2026 pilot is recorded separately before settlement.

```bash
mkdir -p backend/uploads/claims-independent-data
curl -fsSL 'https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=ICSA&vintage_date=2024-12-31&cosd=2010-01-01&coed=2024-12-31' \
  -o backend/uploads/claims-independent-data/claims.csv
curl -fsSL 'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv' \
  -o backend/uploads/claims-independent-data/VIX.csv

uv run --project backend python backend/scripts/validate_claims_signal.py \
  --history backend/uploads/claims-independent-data/claims.csv \
  --volatility backend/uploads/claims-independent-data/VIX.csv --vintage 2024-12-31 \
  --start 2025-05-22 --end 2025-12-25 --native --output backend/uploads/claims-context-replay
```
