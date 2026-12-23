"""Monte Carlo tools for judging a strategy against a benchmark it must beat.

Three questions, three resampling schemes:
- `paired_bootstrap`: is the gap to the benchmark (Sharpe, CAGR, drawdown) distinguishable from sampling noise?
  Both series are resampled with the same stationary-bootstrap indices (Politis & Romano 1994), so their
  correlation and short-run autocorrelation survive.
- `timing_null`: does the timing of the weights matter? The weight history is shifted in time against the
  returns, which keeps average exposure and turnover and destroys only the alignment.
- `simulate_paths`: what range of outcomes should be expected over a horizon, for the strategy and the benchmark
  in the same simulated worlds?

Resampling realised strategy returns keeps the strategy's behaviour as it was; it cannot show how the rules would
react to a market history that never happened.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .stats import cagr, max_drawdown, sharpe


def stationary_indices(n: int, n_paths: int, length: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """(n_paths, length) row indices into a series of n: blocks of geometric length, wrapping at the end."""
    jump = rng.random((n_paths, length)) < 1.0 / mean_block
    jump[:, 0] = True
    pos = np.arange(length)
    last_jump = np.maximum.accumulate(np.where(jump, pos, 0), axis=1)
    starts = rng.integers(0, n, size=(n_paths, length))
    return (np.take_along_axis(starts, last_jump, axis=1) + pos - last_jump) % n


def _sharpes(x: np.ndarray, periods: int = 252) -> np.ndarray:
    sd = x.std(axis=-1, ddof=1)
    return np.where(sd > 0, x.mean(axis=-1) / np.where(sd > 0, sd, 1) * math.sqrt(periods), 0.0)


def _growth(x: np.ndarray, periods: int = 252) -> tuple[np.ndarray, np.ndarray]:
    """CAGR and max drawdown along the last axis of an array of simple returns."""
    curve = np.cumprod(1 + x, axis=-1)
    peak = np.maximum.accumulate(curve, axis=-1)
    return np.maximum(curve[..., -1], 1e-12) ** (periods / x.shape[-1]) - 1, (curve / peak - 1).min(axis=-1)


def _batches(n: int, n_paths: int, length: int, mean_block: float, seed: int, size: int = 500):
    """Index arrays in batches, so ten thousand decade-long paths never sit in memory at once."""
    rng = np.random.default_rng(seed)
    for start in range(0, n_paths, size):
        yield stationary_indices(n, min(size, n_paths - start), length, mean_block, rng)


def paired_bootstrap(strategy: pd.Series, benchmark: pd.Series, *, risk_free: pd.Series | None = None,
                     n_boot: int = 5000, mean_block: float = 21, seed: int = 0) -> dict[str, dict[str, float]]:
    """Per metric: strategy minus benchmark, its 95% interval, and the share of resamples where it is <= 0.

    Sharpe is on returns above `risk_free` when it is given; CAGR and drawdown are always on total returns.
    A positive drawdown difference means the strategy's worst fall was shallower.
    """
    rf = pd.Series(0.0, index=strategy.index) if risk_free is None else risk_free
    x = pd.concat([strategy, benchmark, rf], axis=1).dropna().to_numpy()
    diffs: dict[str, list[np.ndarray]] = {"sharpe": [], "cagr": [], "max_drawdown": []}
    for idx in _batches(len(x), n_boot, len(x), mean_block, seed):
        s, b, f = x[idx, 0], x[idx, 1], x[idx, 2]
        (cagr_s, dd_s), (cagr_b, dd_b) = _growth(s), _growth(b)
        diffs["sharpe"].append(_sharpes(s - f) - _sharpes(b - f))
        diffs["cagr"].append(cagr_s - cagr_b)
        diffs["max_drawdown"].append(dd_s - dd_b)
    actual = {"sharpe": sharpe(x[:, 0] - x[:, 2]) - sharpe(x[:, 1] - x[:, 2]), "cagr": cagr(x[:, 0]) - cagr(x[:, 1]),
              "max_drawdown": max_drawdown(x[:, 0]) - max_drawdown(x[:, 1])}
    out: dict[str, dict[str, float]] = {}
    for k, a in actual.items():
        d = np.concatenate(diffs[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[k] = {"diff": float(a), "ci_lo": float(lo), "ci_hi": float(hi), "p_not_better": float((d <= 0).mean())}
    return out


def timing_null(weights: pd.DataFrame, asset_returns: pd.DataFrame, *, cost_bps: float = 0.0, cash: pd.Series | None = None,
                min_shift: int = 63, n_shifts: int = 2000, seed: int = 0) -> dict[str, float]:
    """Rank the actual Sharpe among copies of the same weight history shifted in time (circularly).

    `weights` are the weights held during each day (already lagged). Uninvested weight earns `cash` if given.
    p_value is the share of shifted copies that did at least as well: small means the timing carried information.
    A lagging signal is beaten by copies of itself shifted to lead, so p never reaches zero even for real skill:
    its floor is roughly the width of that lead window over the sample length. A small p does not prove returns
    are predictable: cutting exposure when volatility is high also aligns weights with returns and lifts Sharpe.
    Pass returns above the risk-free rate (and no `cash`) to rank on excess Sharpe.
    """
    w = weights.to_numpy(dtype=float)
    r = asset_returns.reindex(index=weights.index, columns=weights.columns).fillna(0.0).to_numpy()
    c = np.zeros(len(w)) if cash is None else cash.reindex(weights.index).fillna(0.0).to_numpy()
    n = len(w)

    def run(shift: int) -> float:
        ws = np.roll(w, shift, axis=0)
        turnover = np.abs(np.diff(ws, axis=0, prepend=ws[:1])).sum(axis=1)
        return sharpe((ws * r).sum(axis=1) + (1 - ws.sum(axis=1)) * c - turnover * cost_bps / 1e4)

    actual = run(0)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, n - min_shift, size=n_shifts) if n > 2 * min_shift else np.array([], dtype=int)
    null = np.array([run(int(k)) for k in shifts])
    return {"sharpe": actual, "null_mean": float(null.mean()) if len(null) else math.nan,
            "null_p95": float(np.percentile(null, 95)) if len(null) else math.nan,
            "p_value": float(((null >= actual).sum() + 1) / (len(null) + 1)) if len(null) else math.nan}


def simulate_paths(returns: pd.DataFrame, *, years: float = 10, n_paths: int = 10000, mean_block: float = 21,
                   seed: int = 0, drag_annual: float = 0.0, periods: int = 252) -> dict[str, dict[str, float]]:
    """Resampled futures for every column at once (same days drawn for all, so columns stay comparable).

    `drag_annual` is subtracted from every column's yearly return: a blunt way to ask what happens if the
    future is poorer than the sample. Each column also reports how often it ended ahead of the first column.
    """
    x = returns.dropna().to_numpy() - drag_annual / periods
    cols = [str(c) for c in returns.columns]
    terminal: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    drawdown: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for idx in _batches(len(x), n_paths, int(years * periods), mean_block, seed):
        for j, name in enumerate(cols):
            curve = np.cumprod(1 + x[idx, j], axis=1)
            terminal[name].append(curve[:, -1])
            drawdown[name].append((curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1))
    base = np.concatenate(terminal[cols[0]])
    out: dict[str, dict[str, float]] = {}
    for name in cols:
        t, dd = np.concatenate(terminal[name]), np.concatenate(drawdown[name])
        q = np.percentile(t, [5, 25, 50, 75, 95])
        out[name] = {"terminal_p5": float(q[0]), "terminal_p25": float(q[1]), "terminal_median": float(q[2]),
                     "terminal_p75": float(q[3]), "terminal_p95": float(q[4]), "p_loss": float((t < 1).mean()),
                     "cagr_median": float(q[2] ** (1 / years) - 1),
                     "max_drawdown_median": float(np.median(dd)), "max_drawdown_p5": float(np.percentile(dd, 5)),
                     "p_drawdown_worse_than_30pct": float((dd < -0.30).mean()),
                     "p_beats_first_column": float((t > base).mean())}
    return out
