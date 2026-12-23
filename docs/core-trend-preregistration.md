# Core with trend-gated equity: pre-registration

Written 2026-12-23, before the strategy was run on any real price data. Self-attested; the git commit timestamp is the
only external stamp. Author: Evan Yap.

## Why this design

Four earlier studies in this repo found no return edge in liquid US stocks and ETFs. Two literature reviews done for this
study (equity factors; tactical allocation and timing) reached the same conclusion from outside evidence:

- Factor tilts: the plausible edge of a long-only tilt over a cap-weighted fund is 0 to 1% a year with 4 to 6% tracking
  error, which no backtest of this length can confirm. Most US factor ETFs have trailed SPY since launch.
- Tactical allocation: 11 published models averaged Sharpe 1.10 before publication and 0.30 after, against SPY at 0.70
  over the same post-publication windows. The one effect that keeps showing up is shallower drawdowns in slow bear
  markets, which is also what this repo's trend study found.

So the question is no longer "does this beat the market". It is: **does a slow trend filter on part of the equity cut
drawdowns by more than simply holding less equity would, at a cost small enough to accept?**

## The default: a static core

If the test below fails, the answer is to hold this and do nothing else.

| Sleeve | Weight | Research series | Tradable equivalent |
|---|---|---|---|
| US equity | 60% | SPY | SPYM |
| Intermediate Treasuries | 15% | IEF | IEF |
| Gold | 15% | GLD | GLDM |
| T-bills | 10% | 13-week T-bill yield (^IRX) | SGOV |

## The strategy under test

The same core, with 30 of the 60 equity points under a trend filter. The other 30 are always held.

- **Vote A, moving average with a band.** On when the equity close is more than 3% above its 252-day simple average, off
  when it is more than 3% below, unchanged in between. Starts on.
- **Vote B, absolute momentum.** On when the 252-day total return of equity exceeds the 252-day T-bill return.
- Each vote controls 15 points. Points that are off sit in T-bills, never in bonds (the 2022 lesson).
- **Two tranches.** Each tranche reads the votes every 21 trading days, one at offset 0 and one at offset 10 (trading days
  counted from the first row of the equity series), and holds until its next date. The timed weight is their average.
- **Execution.** Signal at the close of day t, trade at the close of day t+1, so a new weight first earns on day t+2.
- **Costs.** 10 bps on every dollar traded, both legs (selling equity and buying T-bills each pay).
- Prices are split- and dividend-adjusted daily closes. T-bill return on a day is the prior day's ^IRX yield / 252.

Every number above is fixed here. Nothing is tuned after results are seen.

## Samples

- **Primary:** the full portfolio on SPY, IEF, GLD and ^IRX from the first day all exist (late November 2004) through
  2026-12-22.
- **Sleeve:** the timed part alone (the timed weight in VFINX, the rest in T-bills) from early 1986 through 2026-12-22,
  against VFINX buy-and-hold. This is the longest free history and covers 1987, 2000 to 2002, 2008, 2020 and 2022.

## Comparators

- **C**, the static core above.
- **M**, the exposure-matched core: the static core with equity fixed at the strategy's own average equity weight and the
  rest in T-bills. If the strategy does not beat M, the trend filter adds nothing beyond holding less equity.
- Reported for context only: SPY and 60/40 SPY/IEF.

## Pass bar (all five, no tuning)

The strategy S replaces the static core only if all of these hold. Drawdowns are on daily data.

1. **Material protection.** In the primary sample the maximum drawdown of S is at least 3 points shallower than C's.
2. **Better than holding less.** In the primary sample S has a shallower maximum drawdown than M, and a CAGR no more than
   0.25 points below M's.
3. **Bounded cost.** In the primary sample S's CAGR is within 1.0 point of C's and its Sharpe is no more than 0.05 below.
   From 2009-07-01 on (the 2008 crisis excluded) S's CAGR is also within 1.0 point of C's.
4. **Not a parameter accident.** Across the 189 single-tranche variants made of lookbacks of 8 to 16 months (21 trading
   days each) and all 21 rebalance offsets, at least 75% have a shallower maximum drawdown than C, and the median Sharpe
   gap to C is no worse than -0.05. The variants are reported as a distribution; none is selected.
5. **Timing carries information.** In the sleeve sample, the Sharpe of the timed sleeve ranks in the top 10% of 2,000
   copies of its own weight history shifted in time by at least 63 trading days (p < 0.10). A shifted copy keeps the
   average exposure and turnover and loses only the alignment with returns.

Any other outcome is a fail and the recommendation is the static core.

## Reported but not part of the verdict

- Paired stationary bootstrap (mean block 21 days, 5,000 resamples) of S minus C and S minus M: Sharpe, CAGR, drawdown.
- Deflated Sharpe of the active return S minus C, counted as trial 42 (see below).
- Monte Carlo over 5 and 10 years (10,000 resampled paths, same days drawn for every portfolio): terminal wealth
  percentiles, chance of a loss, drawdown distribution, and how often S ends behind C and behind SPY. Repeated with 2
  points a year taken off every portfolio.
- Scrambled worlds: the rules rerun on 500 histories built by resampling the joint daily returns of the four assets in
  blocks averaging 21 days. This keeps the return distribution and destroys year-long trends, so it prices the filter in
  a world where trends do not persist.
- The same time-shift test on the full portfolio.

## Trial count

36 strategy variants were tried in the earlier grids (24 cross-sectional, 6 + 6 trend). The equity-factor review for this
study ran 5 informal tests (sector-momentum rotation, factor-ETF rotation, three static factor blends). That makes 41.
This design is trial 42.

## What this test cannot show

- The parameters came from a literature review that included other people's backtests on the same S&P history (one found
  12 to 16 month lookbacks better than 10 and a 3% band helpful). No part of the history is out of sample for those
  choices. The only true out-of-sample period starts on 2026-12-23.
- The primary sample holds one deep slow bear market (2008). Criterion 3 bounds the cost outside it; nothing can make
  one event into several.
- Target weights are held exactly, which assumes free rebalancing of drift in both S and C. Whole-share rounding at a
  $2,000 account, the broker's minimum fee and the 30% withholding on US equity dividends are not modelled. They hit S
  and C almost equally, and S slightly less because it holds less equity.
- Resampling realised returns cannot show how the rules would react to a history that never happened; the scrambled
  worlds test is the partial answer to that.

## Amendments on 2026-12-23, before the registered run

An independent audit of the code was done on synthetic data only; no real result had been seen. It found no lookahead
and confirmed the accounting. These points were settled as a result:

1. **Sharpe is on returns above the T-bill return** wherever this document compares Sharpe (criteria 3, 4 and 5, the
   bootstrap and the scrambled worlds). The original text did not say. A raw Sharpe credits S for the T-bill yield on its
   extra cash, worth about 0.03 to 0.05 in trendless synthetic worlds, which is most of the 0.05 tolerance. CAGR and
   drawdown stay on total returns. Raw Sharpe is still printed beside the excess figure.
2. **Criterion 5 is necessary, not sufficient.** A filter that cuts exposure when volatility is high also aligns its
   weights with returns. In synthetic worlds with volatility clustering and no predictable returns, the audit saw the
   time-shift test pass about 20% of the time at the 10% level. A pass therefore does not prove returns are predictable.
   The threshold is unchanged.
3. **Data handling.** A missing bond or gold price inside the sample is forward-filled and counted in the report, so a
   single missing print cannot delete a day from every portfolio. The run stops if any series has a hole longer than 10
   calendar days or if the series end on different days. The registered run does not use `--start`.
4. The p-value in criterion 5 is compared unrounded.

## How it is run

`uv run trading-agent quant-research --strategy core-trend --end 2026-12-22`, which writes
`state/quant/core_trend_report.json` including the verdict on each criterion.
