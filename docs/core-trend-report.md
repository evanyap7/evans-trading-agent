# Core with trend-gated equity: result

Run on 2026-12-23. Rules and pass bar: [pre-registration](core-trend-preregistration.md). Code:
`src/trading_agent/quant/core_trend.py` and `montecarlo.py`. Command:
`uv run trading-agent quant-research --strategy core-trend --end 2026-12-22`.

## Verdict

**Fail. Hold the static core; do not add the trend filter.** The strategy passed three of five pre-registered criteria
and needed all five.

The filter did what trend filters do: it cut the worst drawdown from 32% to 18%. But almost all of that came from one
event (2008), it cost 1.5 points a year in the 17 years since against an allowed 1.0, and its timing was not
distinguishable from luck at the registered level (p = 0.11 against a bar of 0.10).

## The two portfolios

Static core: 60% US equity, 15% intermediate Treasuries, 15% gold, 10% T-bills. The strategy is the same core with 30 of
the 60 equity points switched to T-bills by two slow trend votes (12-month moving average with a 3% band, and 12-month
return against T-bills), read by two monthly tranches.

Primary sample, 2004-11-19 to 2026-12-21 (5,556 trading days), 10 bps per dollar traded. Sharpe is on returns above
T-bills.

| Portfolio | CAGR | Volatility | Max drawdown | Sharpe |
|---|---|---|---|---|
| Strategy (core with trend filter) | 8.5% | 9.6% | -18.2% | 0.71 |
| **Static core** | **9.1%** | 11.7% | -32.3% | 0.65 |
| Static core at the strategy's average equity (54.8%) | 8.7% | 10.7% | -29.4% | 0.66 |
| SPY | 10.6% | 18.9% | -55.2% | 0.53 |
| 60/40 SPY/IEF | 8.1% | 10.9% | -31.4% | 0.61 |

The filter was fully on 76% of days and fully off 12%, changed weight about 3 times a year and turned over 54% of the
portfolio a year.

## The pass bar

| # | Criterion | Needed | Got | Result |
|---|---|---|---|---|
| 1 | Max drawdown shallower than the static core | 3 points | 14.1 points | Pass |
| 2 | Shallower than the exposure-matched core, CAGR close to it | any; within 0.25 points | 11.2 points; 0.19 behind | Pass |
| 3 | Cost bounded: CAGR gap, Sharpe gap, CAGR gap from 2009-07 | within 1.0; within 0.05; within 1.0 | -0.64; +0.06; **-1.50** | **Fail** |
| 4 | Holds across 189 lookback and rebalance-day variants | 75% shallower; median Sharpe gap above -0.05 | 100%; +0.05 | Pass |
| 5 | Timing beats time-shifted copies of itself (1986 to 2026 sleeve) | p < 0.10 | **p = 0.112** | **Fail** |

Criterion 3 failed on its third leg. From July 2009 the strategy made 9.4% a year against the static core's 10.9%.

Criterion 5: the timed sleeve's Sharpe was 0.55 against an average of 0.44 for shifted copies and 0.62 at their 95th
percentile. The same test on the full portfolio gave p = 0.092, which is reported but was not the registered criterion.

## One event carries it

| Episode | Strategy | Static core |
|---|---|---|
| 2007 to 2009 | -18.2% | -32.3% |
| 2011 | -8.6% | -9.0% |
| 2015 to 2016 | -9.3% | -7.9% |
| Late 2018 | -9.3% | -10.8% |
| 2020 crash | -17.9% | -20.9% |
| 2022 | -16.0% | -18.3% |
| 2025 | -11.0% | -11.0% |

By calendar year the strategy beat the static core by 10.2 points in 2008. In the 18 years since it was behind in 11,
level in 5 and ahead in 2 (by 0.2 and 0.7 points). The worst years for the filter were the rebounds: 2009 (-5.4), 2020
(-5.2), 2016 (-3.6), 2019 (-3.4). In 2022, the slow bear market this design is meant for, it saved 0.7 points.

Across the 189 variants the typical drawdown gain was 11.4 points, not 14.1: for most single-tranche variants the worst
fall became the 2020 crash, where the filter was fully on and gave no help. The registered two-tranche spec happened to
cut one tranche mid-crash. That is the rebalance timing luck the tranches were meant to reduce.

## Monte Carlo

**Paired bootstrap against the static core** (5,000 resamples, blocks averaging 21 days):

| Metric | Strategy minus core | 95% interval |
|---|---|---|
| Sharpe | +0.06 | -0.06 to +0.18 |
| CAGR | -0.64 points | -2.04 to +0.81 |
| Max drawdown | 14.1 points shallower | 0.05 to 14.5 |

Only the drawdown gap clears zero, and only just. Against the exposure-matched core the drawdown interval includes zero
(-1.5 to +11.7 points). The active return (strategy minus core) has a Sharpe of -0.22 and a deflated Sharpe of 0.001 at
trial 42: there is no alpha here, which was never the claim.

**Ten years ahead** (10,000 resampled paths, growth of $1):

| | Strategy | Static core | SPY | 60/40 |
|---|---|---|---|---|
| Median outcome | $2.28 | $2.43 | $2.84 | $2.23 |
| Bad outcome (5th percentile) | $1.48 | $1.44 | $1.17 | $1.35 |
| Chance of ending with a loss | 0.1% | 0.4% | 2.7% | 0.5% |
| Median worst drawdown | -15.4% | -20.5% | -33.6% | -19.2% |
| Chance of a drawdown past 30% | 1.0% | 8.8% | 61.5% | 7.0% |

The strategy ended ahead of the static core in 25% of paths and ahead of SPY in 24%. The static core ended ahead of SPY
in 26%. With 2 points a year taken off every portfolio the ordering is unchanged and the chance of a ten-year loss rises
to 0.8%, 1.8% and 5.9% for the strategy, the core and SPY. Over 5 years the medians are $1.51, $1.56 and $1.67.

These paths resample the returns each portfolio actually earned, so they inherit a sample in which US equity made 10.6% a
year and gold had a strong run. They describe spread, not a forecast of the centre.

**Scrambled worlds** (the rules rerun on 500 histories with the same daily returns in shuffled blocks, so year-long
trends do not persist): the drawdown gain shrank to a median of 3.9 points (5th to 95th percentile: 0.0 to 11.8), the
filter cost a median 0.89 points a year, and it ended with the higher CAGR in 3.8% of worlds. In a world without
persistent trends the filter is a small, reliable drag that buys little.

**Longest history, the timed sleeve alone on VFINX** (1986-01-09 to 2026-12-21):

| | CAGR | Volatility | Max drawdown | Sharpe |
|---|---|---|---|---|
| Timed sleeve | 10.1% | 13.8% | -33.1% | 0.55 |
| Buy and hold | 11.1% | 18.3% | -55.3% | 0.50 |
| Constant 79.7% equity (same average exposure) | 9.7% | 14.6% | -46.2% | 0.50 |

Better on paper than its exposure-matched mix in every column, and still not significant: the bootstrap interval for the
Sharpe gap is -0.13 to +0.26 and for the drawdown gap -13 to +19 points.

## What this means

- The honest design for this account is the static core. Since late 2004 it gave up 1.5 points a year to SPY and took
  58% of SPY's worst drawdown. Its weights were chosen with hindsight (gold in particular), so its own numbers describe
  the past and are not a tested claim.
- A slow trend filter is drawdown insurance with a premium. Here the premium outside the one crisis was half as large
  again as the limit set in advance, so it is not bought.
- This matches the outside evidence gathered for the study: 11 published tactical models fell from an average Sharpe of
  1.10 before publication to 0.30 after, and long-only factor ETFs have mostly trailed SPY since launch.

## Deviations and limits

- The data ended on 2026-12-21, one trading day before the registered end date: no bar for 22 December was available for
  these series at run time.
- The pre-registration and code were uncommitted when the run happened, so the ordering is self-attested. SHA-256 of the
  pre-registration at run time: `45f4693152bfbcd56b789f23c1499c2e58bea48999f8eb299b30569ce3b5ea6c`.
- The pre-registration was amended once before the run, after a code audit on synthetic data: Sharpe is measured on
  returns above T-bills. Without that amendment criterion 3's Sharpe leg would have been easier to pass; it passed
  anyway and the criterion failed on its CAGR leg.
- ^IRX had no quote on 46 equity trading days (bond-market holidays); the last yield was carried forward. No price gaps
  in SPY, IEF, GLD or VFINX.
- Target weights are held exactly, so drift rebalancing is free in every portfolio. Whole shares, the broker's minimum
  fee and 30% withholding on US equity dividends are not modelled.
- Nothing here is out of sample. The parameters came from literature that had seen this history.

## Sources behind the design

- McLean and Pontiff (2016): anomaly returns fall 58% after publication.
- Novy-Marx and Velikov (2016, 2022): trading costs of anomalies; betting against beta after costs.
- Huang, Song and Xiang, "The Smart Beta Mirage": index returns before and after ETF listing.
- Faber (2007); Antonacci (2014); Keller and Keuning (2016 to 2023): the tactical models reviewed.
- Moreira and Muir (2017); Cederburg, O'Doherty, Wang and Yan (2020): volatility management and its out-of-sample record.
- Hoffstein, Sibears and Faber: rebalance timing luck. Zakamulin (2015): significance of market timing rules.
- Politis and Romano (1994): the stationary bootstrap. Bailey and Lopez de Prado (2014): the deflated Sharpe ratio.

## Next steps

1. If the static core is adopted, the only real test starts now: track it forward from 2026-12-23 against SPY.
2. Any new variant is trial 43 and must be written down before it is run.
3. Not tested and left open: a macro-gated switch (unemployment trend plus price trend), which trades far less often
   but has too few signals to test with any power.
