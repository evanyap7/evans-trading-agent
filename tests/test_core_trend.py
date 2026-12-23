"""Core-trend strategy and Monte Carlo tools: no lookahead, exact costs, and noise is not mistaken for skill."""

import numpy as np
import pandas as pd
import pytest

from trading_agent.quant import core_trend as ct
from trading_agent.quant.montecarlo import paired_bootstrap, simulate_paths, stationary_indices, timing_null
from trading_agent.quant.stats import max_drawdown


def prices(n=3000, seed=0, drift=0.0004, vol=0.01):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.cumprod(1 + rng.normal(drift, vol, n)), index=pd.bdate_range("2000-01-03", periods=n))


def trending(n=8000, seed=0):
    """Long bull legs and shorter bear legs of random length with little noise: the world a trend filter is built for."""
    rng = np.random.default_rng(seed)
    legs: list[int] = []
    while sum(legs) < n:
        legs.append(int(rng.integers(150, 350) if len(legs) % 2 else rng.integers(300, 900)))
    drift = np.concatenate([np.full(k, -0.0020 if i % 2 else 0.0010) for i, k in enumerate(legs)])[:n]
    return pd.Series(100 * np.cumprod(1 + drift + rng.normal(0, 0.006, n)), index=pd.bdate_range("1990-01-01", periods=n))


def world(equity):
    cash = pd.Series(0.0001, index=equity.index)
    rets = pd.DataFrame({"equity": equity.pct_change().fillna(0.0), "bonds": 0.0, "gold": 0.0, "cash": cash})
    frac = ct.timed_fraction(ct.trend_votes(equity, cash))
    return ct.portfolio_returns(ct.weights(frac), rets), ct.portfolio_returns(ct.weights(frac * 0 + 1), rets), frac, rets


def test_signals_and_held_weights_never_see_the_future():
    p, k = prices(), 2000
    cash = pd.Series(0.0001, index=p.index)
    q = p.copy()
    q.iloc[k + 1:] *= np.linspace(1, 0.3, len(p) - k - 1)  # a crash that starts the day after k
    a, b = (ct.timed_fraction(ct.trend_votes(x, cash)) for x in (p, q))
    assert a.iloc[:k + 1].equals(b.iloc[:k + 1]) and not a.equals(b)
    ha, hb = ct.held(ct.weights(a)), ct.held(ct.weights(b))
    assert ha.iloc[:k + 3].equals(hb.iloc[:k + 3])            # day t holds what was decided at the close of t - 2
    assert not ha.equals(hb)                                   # and the crash does reach the weights later


def test_registered_constants_and_cash_return():
    assert (ct.LAG, ct.COST_BPS, ct.LOOKBACK, ct.BAND, ct.REBALANCE, ct.TRANCHES, ct.TIMED) == (2, 10.0, 252, 0.03, 21, (0, 10), 0.30)
    assert ct.CORE == {"equity": 0.60, "bonds": 0.15, "gold": 0.15} and ct.PRIOR_TRIALS == 41
    r = ct.cash_returns(pd.Series([5.04, 2.52, 0.0]))
    assert list(r) == pytest.approx([0.0, 0.0002, 0.0001])   # yesterday's yield in percent, over 252 days


def test_band_keeps_the_last_state_and_votes_split_the_timed_equity():
    idx = pd.bdate_range("2000-01-03", periods=700)
    p = pd.Series(np.linspace(100.0, 101.0, 700), index=idx)   # a slow rise: both votes on
    p.iloc[300:] = 98.5   # about 2% under the average: inside the band, so only the momentum vote turns off
    p.iloc[400:] = 90.0   # well under: both off
    v = ct.trend_votes(p, pd.Series(0.0, index=idx))
    assert (v.iloc[299], v.iloc[350], v.iloc[410]) == (1.0, 0.5, 0.0)
    w = ct.weights(pd.Series([1.0, 0.5, 0.0]))
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose(w["equity"], [0.60, 0.45, 0.30]) and np.allclose(w["cash"], [0.10, 0.25, 0.40])
    assert (w["bonds"] == 0.15).all() and (w["gold"] == 0.15).all()


def test_tranches_read_the_votes_on_their_own_days_only():
    votes = pd.Series(1.0, index=pd.RangeIndex(63))
    votes.iloc[5:] = 0.0
    f = ct.timed_fraction(votes, rebalance=21, offsets=(0, 10))
    assert f.iloc[9] == 1.0 and f.iloc[10] == 0.5 and f.iloc[20] == 0.5 and f.iloc[21] == 0.0


def test_switching_off_charges_both_legs_once_after_the_lag():
    idx = pd.RangeIndex(12)
    f = pd.Series(1.0, index=idx)
    f.iloc[3:] = 0.0
    r = ct.portfolio_returns(ct.weights(f), pd.DataFrame(0.0, index=idx, columns=["equity", "bonds", "gold", "cash"]))
    assert r.iloc[5] == pytest.approx(-0.0006) and r.sum() == pytest.approx(-0.0006)   # 2 legs x 30 points x 10 bps


def test_filter_protects_in_a_trending_world_and_shows_no_skill_on_noise():
    s, c, frac, rets = world(trending())
    assert max_drawdown(s) > max_drawdown(c) + 0.03
    skill = timing_null(ct.held(pd.DataFrame({"equity": frac})), rets[["equity"]], cash=rets["cash"], n_shifts=300)
    assert skill["p_value"] < 0.10   # the registered bar; copies shifted to lead the signal keep p off zero
    _, _, frac, rets = world(prices(n=4000, seed=3))
    noise = timing_null(ct.held(pd.DataFrame({"equity": frac})), rets[["equity"]], cash=rets["cash"], n_shifts=300)
    assert noise["p_value"] > 0.10


def test_stationary_indices_are_valid_blocks():
    idx = stationary_indices(1000, 50, 2000, 20, np.random.default_rng(0))
    assert idx.shape == (50, 2000) and idx.min() >= 0 and idx.max() < 1000
    runs = (np.diff(idx, axis=1) % 1000 == 1).mean()   # a step inside a block moves one row forward
    assert 0.93 < runs < 0.97                          # 1 - 1/20 of the steps


def test_paired_bootstrap_separates_a_real_gap_from_none():
    rng = np.random.default_rng(1)
    bench = pd.Series(rng.normal(0.0003, 0.01, 2000))
    same = paired_bootstrap(bench, bench, n_boot=300)
    assert same["sharpe"]["diff"] == 0 and same["sharpe"]["p_not_better"] == 1.0
    better = paired_bootstrap(bench + 0.0005, bench, n_boot=300)
    assert better["cagr"]["ci_lo"] > 0 and better["sharpe"]["p_not_better"] < 0.01
    noisy = paired_bootstrap(bench + pd.Series(rng.normal(0, 0.01, 2000)), bench, n_boot=300)
    assert noisy["sharpe"]["ci_lo"] < 0 < noisy["sharpe"]["ci_hi"]


def test_simulated_paths_rank_portfolios_and_respect_the_drag():
    rng = np.random.default_rng(2)
    base = rng.normal(0.0003, 0.01, 3000)
    df = pd.DataFrame({"base": base, "better": base + 0.0002, "calmer": base * 0.5})
    sim = simulate_paths(df, years=5, n_paths=600)
    assert sim["better"]["p_beats_first_column"] == 1.0 and sim["base"]["p_beats_first_column"] == 0.0
    assert sim["calmer"]["max_drawdown_median"] > sim["base"]["max_drawdown_median"]
    poorer = simulate_paths(df, years=5, n_paths=600, drag_annual=0.05)
    assert poorer["base"]["terminal_median"] < sim["base"]["terminal_median"]
    assert poorer["base"]["p_loss"] > sim["base"]["p_loss"]


PASSING = dict(dd_s=-0.20, dd_c=-0.30, dd_m=-0.28, cagr_s=0.070, cagr_c=0.075, cagr_m=0.070, sharpe_s=0.60, sharpe_c=0.60,
               cagr_s_ex=0.08, cagr_c_ex=0.085, grid_share=0.80, grid_sharpe_gap=0.0, sleeve_p=0.05)


@pytest.mark.parametrize("change, broken", [
    ({}, None),
    ({"dd_s": -0.271}, "1_material_protection"),          # 2.9 points shallower than the core: not enough
    ({"dd_m": -0.19}, "2_better_than_holding_less"),      # holding less equity had the shallower fall
    ({"cagr_m": 0.0726}, "2_better_than_holding_less"),   # 0.26 points behind the matched mix
    ({"cagr_c": 0.0801}, "3_bounded_cost"),               # 1.01 points behind the core
    ({"sharpe_c": 0.651}, "3_bounded_cost"),
    ({"cagr_c_ex": 0.0901}, "3_bounded_cost"),            # the cost outside 2008 is too high
    ({"grid_share": 0.749}, "4_not_a_parameter_accident"),
    ({"grid_sharpe_gap": -0.051}, "4_not_a_parameter_accident"),
    ({"sleeve_p": 0.10}, "5_timing_carries_information"),
])
def test_each_criterion_fails_just_past_its_threshold(change, broken):
    verdict = ct.criteria(**{**PASSING, **change})
    assert [k for k, ok in verdict.items() if not ok] == ([broken] if broken else [])


def test_criteria_pass_just_inside_the_thresholds():
    edge = {**PASSING, "dd_s": -0.2699, "cagr_m": 0.0724, "cagr_c": 0.0799, "sharpe_c": 0.649, "cagr_c_ex": 0.0899,
            "grid_share": 0.75, "grid_sharpe_gap": -0.049, "sleeve_p": 0.0999}
    assert all(ct.criteria(**edge).values())


def synthetic_closes(n=2600, seed=5):
    rng = np.random.default_rng(seed)
    equity = prices(n=n, seed=seed)
    closes = pd.DataFrame({"equity": equity, "bonds": 100 * np.cumprod(1 + rng.normal(0.0001, 0.003, n)),
                           "gold": 100 * np.cumprod(1 + rng.normal(0.0002, 0.009, n))}, index=equity.index)
    closes.iloc[:400, 1:] = np.nan   # bonds and gold list later than equity, as in the real data
    return closes


def test_bad_data_stops_the_run_and_a_missing_print_does_not_delete_the_day():
    closes = synthetic_closes()
    ok = ct.check_data(closes)
    assert ok["bonds"]["missing_days_filled"] == 0 and ok["bonds"]["first"] == str(closes.index[400].date())
    holed = closes.copy()
    holed.iloc[1000:1010, 2] = np.nan   # two missing weeks of gold
    with pytest.raises(ValueError, match="hole"):
        ct.check_data(holed)
    short = closes.copy()
    short.iloc[-3:, 1] = np.nan         # bonds stop three days early
    with pytest.raises(ValueError, match="different days"):
        ct.check_data(short)
    tbill = pd.Series(2.0, index=closes.index)
    kw = dict(n_worlds=2, n_boot=50, n_paths=50, n_shifts=50)
    whole = ct.core_trend_report(closes, tbill, closes["equity"], **kw)
    gappy = closes.copy()
    gappy.iloc[1500, 1] = np.nan        # one bond print missing on an ordinary day
    filled = ct.core_trend_report(gappy, tbill, closes["equity"], **kw)
    assert filled["sample"] == whole["sample"] and filled["data"]["bonds"]["missing_days_filled"] == 1
    assert filled["stats"]["spy"] == whole["stats"]["spy"]


def test_report_runs_end_to_end_and_fails_the_bar_on_noise():
    closes = synthetic_closes()
    equity = closes["equity"]
    tbill = pd.Series(2.0, index=equity.index)
    rep = ct.core_trend_report(closes, tbill, equity, n_worlds=5, n_boot=100, n_paths=200, n_shifts=100)
    assert rep["sample"]["start"] == str(equity.index[401].date())   # first day every asset has a return
    assert set(rep["criteria"]) == {"1_material_protection", "2_better_than_holding_less", "3_bounded_cost",
                                    "4_not_a_parameter_accident", "5_timing_carries_information"}
    assert rep["robustness_grid"]["variants"] == 189
    assert rep["verdict"].startswith("FAIL")   # a random walk has no trend to exploit
    beh = rep["strategy_behaviour"]
    assert 0.30 < beh["average_equity_weight"] < 0.60
    assert beh["exposure_matched_equity_weight"] == beh["average_equity_weight"]   # M really holds S's average exposure
    assert rep["stats"]["exposure_matched_core"]["ann_vol_pct"] < rep["stats"]["static_core"]["ann_vol_pct"]
    assert rep["ex_crisis_from_2009_07"]["strategy"]["days"] == int((equity.index[401:] >= "2009-07-01").sum())
    raw, excess = rep["stats"]["static_core"]["sharpe"], rep["stats"]["static_core"]["sharpe_excess"]
    assert excess < raw                        # a 2% T-bill rate comes off before the Sharpe is taken
