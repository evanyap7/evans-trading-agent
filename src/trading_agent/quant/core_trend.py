"""A static diversified core with half the equity under a slow trend filter.

The rules, samples and pass bar are fixed in docs/core-trend-preregistration.md and mirrored by the constants
below. The claim under test is not a higher return: it is that the filter cuts drawdowns by more than holding
less equity would, at a bounded cost. The default if it fails is the static core.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .montecarlo import paired_bootstrap, simulate_paths, stationary_indices, timing_null
from .research import stats_row
from .stats import cagr, deflated_sharpe, max_drawdown, sharpe

SYMBOLS = {"equity": "SPY", "bonds": "IEF", "gold": "GLD", "tbill": "^IRX", "sleeve": "VFINX"}
DATA_START = date(1986, 3, 1)  # load_bars prepends ~420 days, which reaches the start of the free VFINX history
CORE = {"equity": 0.60, "bonds": 0.15, "gold": 0.15}  # the remaining 0.10 is T-bills
TIMED = 0.30          # equity points under the filter; the rest of the equity is always held
LOOKBACK = 252
BAND = 0.03
REBALANCE = 21
TRANCHES = (0, 10)
LAG = 2               # signal at close t, trade at close t+1, first earns on t+2
COST_BPS = 10.0       # per dollar traded, both legs
PERIODS = 252
PRIOR_TRIALS = 41     # 36 in the earlier grids + 5 informal tests in the factor review
GRID_LOOKBACKS = tuple(21 * m for m in range(8, 17))
EX_CRISIS_START = "2009-07-01"
MAX_GAP_DAYS = 10     # longest calendar gap a healthy daily series has had is 7 (September 2001)


def cash_returns(tbill_yield_pct: pd.Series) -> pd.Series:
    """Daily T-bill return: the prior day's annualised yield (in percent) over 252."""
    return (tbill_yield_pct.ffill().shift(1) / 100 / PERIODS).fillna(0.0)


def trend_votes(equity: pd.Series, cash: pd.Series, lookback: int = LOOKBACK, band: float = BAND) -> pd.Series:
    """Share of the two votes that are on at each close (0, 0.5 or 1), from data up to that close only."""
    sma = equity.rolling(lookback).mean()
    raw = np.where(equity > sma * (1 + band), 1.0, np.where(equity < sma * (1 - band), 0.0, np.nan))
    sma_vote = pd.Series(raw, index=equity.index).ffill().fillna(1.0)  # inside the band: keep the last state
    cash_index = (1 + cash.reindex(equity.index).fillna(0.0)).cumprod()
    excess = equity / equity.shift(lookback) - cash_index / cash_index.shift(lookback)
    mom_vote = (excess > 0).astype(float).where(excess.notna(), 1.0)
    return (sma_vote + mom_vote) / 2


def timed_fraction(votes: pd.Series, rebalance: int = REBALANCE, offsets: tuple[int, ...] = TRANCHES) -> pd.Series:
    """Each tranche reads the votes every `rebalance` rows at its own offset and holds until its next date."""
    pos = np.arange(len(votes))
    parts = [votes.where(pos % rebalance == o % rebalance).ffill().fillna(1.0) for o in offsets]
    return pd.concat(parts, axis=1).mean(axis=1)


def weights(fraction: pd.Series) -> pd.DataFrame:
    """Target weights decided at each close. `fraction` is the share of the timed equity that is on."""
    w = pd.DataFrame({"equity": CORE["equity"] - TIMED + TIMED * fraction, "bonds": CORE["bonds"],
                      "gold": CORE["gold"]}, index=fraction.index)
    w["cash"] = 1 - w.sum(axis=1)
    return w


def held(w: pd.DataFrame, lag: int = LAG) -> pd.DataFrame:
    """Weights actually held during each day: the target decided `lag` closes earlier."""
    return w.shift(lag).bfill()


def portfolio_returns(w: pd.DataFrame, rets: pd.DataFrame, cost_bps: float = COST_BPS, lag: int = LAG) -> pd.Series:
    """Daily net return of holding the lagged targets. Every column of `w`, cash included, needs a return column."""
    h = held(w, lag)
    turnover = h.diff().abs().sum(axis=1).fillna(0.0)
    return (h * rets[w.columns]).sum(axis=1) - turnover * cost_bps / 1e4


def check_data(closes: pd.DataFrame) -> dict:
    """Stop on truncated or holed downloads, and count the gaps that will be forward-filled."""
    out: dict[str, dict] = {}
    for col in closes.columns:
        s = closes[col].dropna()
        if s.empty:
            raise ValueError(f"{col}: no data")
        inside = closes[col].loc[s.index[0]:s.index[-1]]
        gap = int(s.index.to_series().diff().dt.days.max())
        out[str(col)] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date()), "rows": len(s),
                         "missing_days_filled": int(inside.isna().sum()), "max_gap_calendar_days": gap}
        if gap > MAX_GAP_DAYS:
            raise ValueError(f"{col}: a {gap}-day hole in the price history")
    lasts = {v["last"] for v in out.values()}
    if len(lasts) > 1:
        raise ValueError(f"series end on different days: { {k: v['last'] for k, v in out.items()} }")
    return out


def criteria(*, dd_s: float, dd_c: float, dd_m: float, cagr_s: float, cagr_c: float, cagr_m: float, sharpe_s: float,
             sharpe_c: float, cagr_s_ex: float, cagr_c_ex: float, grid_share: float, grid_sharpe_gap: float,
             sleeve_p: float) -> dict[str, bool]:
    """The pre-registered pass bar. Fractions, not percent; drawdowns negative; Sharpe on returns above T-bills."""
    return {
        "1_material_protection": bool(dd_s - dd_c >= 0.03),
        "2_better_than_holding_less": bool(dd_s > dd_m and cagr_s >= cagr_m - 0.0025),
        "3_bounded_cost": bool(cagr_s >= cagr_c - 0.01 and sharpe_s >= sharpe_c - 0.05 and cagr_s_ex >= cagr_c_ex - 0.01),
        "4_not_a_parameter_accident": bool(grid_share >= 0.75 and grid_sharpe_gap >= -0.05),
        "5_timing_carries_information": bool(sleeve_p < 0.10),
    }


def _row(r: pd.Series, cash: pd.Series) -> dict:
    """stats_row plus the Sharpe on returns above T-bills, which is the one every comparison uses."""
    row = stats_row(r)
    row["sharpe_excess"] = round(sharpe(r - cash.reindex(r.index)), 2)
    return row


def scrambled_worlds(rets: pd.DataFrame, *, n_worlds: int = 500, mean_block: float = 21, seed: int = 0) -> dict:
    """Rerun the rules on resampled histories: same joint return distribution, year-long trends destroyed."""
    x = rets[["equity", "bonds", "gold", "cash"]].to_numpy()
    n, warm = len(x), max(GRID_LOOKBACKS)
    idx = stationary_indices(n, n_worlds, n + warm, mean_block, np.random.default_rng(seed))
    index = pd.RangeIndex(n + warm)
    dd, cg, sh = [], [], []
    for row in idx:
        world = pd.DataFrame(x[row], index=index, columns=["equity", "bonds", "gold", "cash"])
        price = (1 + world["equity"]).cumprod()
        frac = timed_fraction(trend_votes(price, world["cash"]))
        s = portfolio_returns(weights(frac), world).iloc[warm:]
        c = portfolio_returns(weights(pd.Series(1.0, index=index)), world).iloc[warm:]
        dd.append(max_drawdown(s) - max_drawdown(c))
        cg.append(cagr(s) - cagr(c))
        sh.append(sharpe(s - world["cash"].iloc[warm:]) - sharpe(c - world["cash"].iloc[warm:]))

    def spread(v: list[float], scale: float = 1.0) -> dict[str, float]:
        p5, p50, p95 = np.percentile(np.array(v) * scale, [5, 50, 95])
        return {"p5": round(float(p5), 2), "median": round(float(p50), 2), "p95": round(float(p95), 2)}

    return {"worlds": n_worlds, "mean_block_days": mean_block,
            "max_drawdown_gain_pts": spread(dd, 100), "cagr_gap_pts": spread(cg, 100), "sharpe_gap": spread(sh),
            "share_shallower_drawdown": round(float(np.mean(np.array(dd) > 0)), 3),
            "share_higher_cagr": round(float(np.mean(np.array(cg) > 0)), 3)}


def _round(d: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {k: {m: round(x, 4) for m, x in v.items()} for k, v in d.items()}


def sleeve_report(equity: pd.Series, cash: pd.Series, *, n_boot: int = 5000, n_shifts: int = 2000) -> dict:
    """The timed part alone on the longest history: timed weight in equity, the rest in T-bills."""
    equity = equity.dropna()
    cash = cash.reindex(equity.index).fillna(0.0)
    frac = timed_fraction(trend_votes(equity, cash))
    rets = pd.DataFrame({"equity": equity.pct_change(fill_method=None), "cash": cash})
    w = pd.DataFrame({"equity": frac, "cash": 1 - frac})
    live = slice(LOOKBACK + LAG, None)
    s = portfolio_returns(w, rets).iloc[live]
    hold, rf = rets["equity"].iloc[live], rets["cash"].iloc[live]
    avg = float(held(w)["equity"].iloc[live].mean())
    mix = avg * hold + (1 - avg) * rf
    # ranked on excess Sharpe: the equity leg earns its return above T-bills and idle weight earns nothing
    null = timing_null(held(w)[["equity"]].iloc[live], (hold - rf).to_frame("equity"), cost_bps=2 * COST_BPS,
                       n_shifts=n_shifts)
    return {"start": str(s.index[0].date()), "end": str(s.index[-1].date()), "average_equity_weight": round(avg, 3),
            "timed_sleeve": _row(s, rf), "buy_and_hold": _row(hold, rf), "exposure_matched_mix": _row(mix, rf),
            "time_shift_null": null,
            "paired_bootstrap_vs_matched_mix": _round(paired_bootstrap(s, mix, risk_free=rf, n_boot=n_boot))}


def core_trend_report(closes: pd.DataFrame, tbill_yield_pct: pd.Series, sleeve_equity: pd.Series, *,
                      n_worlds: int = 500, n_boot: int = 5000, n_paths: int = 10000, n_shifts: int = 2000) -> dict:
    """`closes` has columns equity, bonds, gold (equity may start earlier: its history warms up the votes)."""
    data = check_data(pd.concat([closes, tbill_yield_pct.rename("tbill"), sleeve_equity.rename("sleeve")], axis=1))
    equity = closes["equity"].dropna()
    cash = cash_returns(tbill_yield_pct.reindex(equity.index.union(tbill_yield_pct.index))).reindex(equity.index)
    prices = closes.reindex(equity.index).ffill()  # a missing bond or gold print must not delete the day for everyone
    rets = prices.pct_change(fill_method=None)
    rets["cash"] = cash
    sample = rets.dropna().index
    sample = sample[sample >= equity.index[LOOKBACK + LAG]]

    def run(fraction: pd.Series) -> pd.Series:
        return portfolio_returns(weights(fraction), rets).loc[sample]

    ones = pd.Series(1.0, index=equity.index)
    frac = timed_fraction(trend_votes(equity, cash))
    w = weights(frac)
    s, c = run(frac), run(ones)
    avg_frac = float(held(w)["equity"].loc[sample].sub(CORE["equity"] - TIMED).div(TIMED).mean())
    m = run(ones * avg_frac)
    spy, rf = rets["equity"].loc[sample], cash.loc[sample]
    sixty_forty = 0.6 * spy + 0.4 * rets["bonds"].loc[sample]

    grid = []
    for lb in GRID_LOOKBACKS:
        votes = trend_votes(equity, cash, lookback=lb)
        for o in range(REBALANCE):
            v = run(timed_fraction(votes, offsets=(o,)))
            grid.append({"lookback": lb, "offset": o, "dd_gain": max_drawdown(v) - max_drawdown(c),
                         "sharpe_gap": sharpe(v - rf) - sharpe(c - rf), "cagr_gap": cagr(v) - cagr(c)})
    g = pd.DataFrame(grid)

    def q(col: str, scale: float = 1.0) -> dict[str, float]:
        p5, p50, p95 = np.percentile(g[col] * scale, [5, 50, 95])
        return {"min": round(float(g[col].min() * scale), 2), "p5": round(float(p5), 2), "median": round(float(p50), 2),
                "p95": round(float(p95), 2), "max": round(float(g[col].max() * scale), 2)}

    ex = slice(EX_CRISIS_START, None)
    sleeve = sleeve_report(sleeve_equity, cash_returns(tbill_yield_pct.reindex(
        sleeve_equity.dropna().index.union(tbill_yield_pct.index))), n_boot=n_boot, n_shifts=n_shifts)
    grid_share = float((g["dd_gain"] > 0).mean())
    verdict = criteria(dd_s=max_drawdown(s), dd_c=max_drawdown(c), dd_m=max_drawdown(m), cagr_s=cagr(s), cagr_c=cagr(c),
                       cagr_m=cagr(m), sharpe_s=sharpe(s - rf), sharpe_c=sharpe(c - rf), cagr_s_ex=cagr(s.loc[ex]),
                       cagr_c_ex=cagr(c.loc[ex]), grid_share=grid_share, grid_sharpe_gap=float(g["sharpe_gap"].median()),
                       sleeve_p=sleeve["time_shift_null"]["p_value"])
    paths = pd.DataFrame({"static_core": c, "strategy": s, "exposure_matched": m, "spy": spy, "sixty_forty": sixty_forty})
    vs_spy = paths[["spy", "strategy", "static_core"]]
    active = s - c
    h = held(w).loc[sample]
    return {
        "data": data,
        "sample": {"start": str(sample[0].date()), "end": str(sample[-1].date()), "days": len(sample)},
        "rules": {"core": {**CORE, "cash": round(1 - sum(CORE.values()), 2)}, "timed_equity": TIMED, "lookback": LOOKBACK,
                  "band": BAND, "rebalance_days": REBALANCE, "tranche_offsets": list(TRANCHES), "lag_days": LAG,
                  "cost_bps_per_dollar_traded": COST_BPS},
        "stats": {"strategy": _row(s, rf), "static_core": _row(c, rf), "exposure_matched_core": _row(m, rf),
                  "spy": _row(spy, rf), "sixty_forty": _row(sixty_forty, rf)},
        "strategy_behaviour": {"average_equity_weight": round(float(h["equity"].mean()), 3),
                               "exposure_matched_equity_weight": round(CORE["equity"] - TIMED + TIMED * avg_frac, 3),
                               "share_of_days_fully_on": round(float((h["equity"] >= CORE["equity"] - 1e-9).mean()), 3),
                               "share_of_days_fully_off": round(float((h["equity"] <= CORE["equity"] - TIMED + 1e-9).mean()), 3),
                               "turnover_per_year": round(float(h.diff().abs().sum(axis=1).sum() / len(h) * PERIODS), 3)},
        "ex_crisis_from_2009_07": {"strategy": _row(s.loc[ex], rf), "static_core": _row(c.loc[ex], rf)},
        "robustness_grid": {"variants": len(g), "share_with_shallower_drawdown_than_core": round(grid_share, 3),
                            "max_drawdown_gain_pts": q("dd_gain", 100), "sharpe_gap": q("sharpe_gap"),
                            "cagr_gap_pts": q("cagr_gap", 100)},
        "paired_bootstrap_vs_static_core": _round(paired_bootstrap(s, c, risk_free=rf, n_boot=n_boot)),
        "paired_bootstrap_vs_exposure_matched": _round(paired_bootstrap(s, m, risk_free=rf, n_boot=n_boot)),
        "active_return": {"sharpe": round(sharpe(active), 3), "trial_number": PRIOR_TRIALS + 1,
                          "deflated_sharpe": round(deflated_sharpe(active, PRIOR_TRIALS + 1), 3)},
        "time_shift_null_full_portfolio": timing_null(
            h, rets.loc[sample, list(h.columns)].sub(rf, axis=0), cost_bps=COST_BPS, n_shifts=n_shifts),
        "sleeve_1986": sleeve,
        "monte_carlo": {
            "years_5": _round(simulate_paths(paths, years=5, n_paths=n_paths)),
            "years_10": _round(simulate_paths(paths, years=10, n_paths=n_paths)),
            "years_10_minus_2pts_a_year": _round(simulate_paths(paths, years=10, n_paths=n_paths, drag_annual=0.02)),
            "years_5_vs_spy": _round(simulate_paths(vs_spy, years=5, n_paths=n_paths)),
            "years_10_vs_spy": _round(simulate_paths(vs_spy, years=10, n_paths=n_paths)),
        },
        "scrambled_worlds": scrambled_worlds(rets.loc[sample], n_worlds=n_worlds),
        "criteria": verdict,
        "verdict": "PASS: adopt the trend filter" if all(verdict.values()) else "FAIL: hold the static core",
        "caveats": [
            "parameters came from a literature review that included backtests on this same history: nothing here is out of sample",
            "one deep slow bear market (2008) in the primary sample",
            "target weights are held exactly (free drift rebalancing in every portfolio); whole shares, minimum fees and "
            "dividend withholding are not modelled",
        ],
    }
