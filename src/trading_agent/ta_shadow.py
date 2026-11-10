"""Shadow run of TradingAgents, fixed by docs/tradingagents-preregistration.md. Places no orders: no broker is imported.

TradingAgents runs in its own environment (shadow/tradingagents) and is called as a subprocess that prints one JSON
line. Each rating is logged to a hash-chained ledger and scored later against SPY with the advisor's settle and
independence rules.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import advisor_score
from .ledger import Ledger
from .market_calendar import is_trading_day

UNIVERSE: list[str] = list((
    "AAPL MSFT NVDA AMD AVGO QCOM TSM INTC MU ARM PLTR SMCI CRM ORCL ADBE NOW PANW CRWD SNOW AMZN TSLA GOOGL NFLX "
    "META DIS NKE SBUX TGT HD COST WMT JPM V MA GS MS PYPL COIN BA CAT"
).split())
HORIZON = 20  # trading days
PER_RUN = 2  # symbols per daily run: ~10 a week, and the 40 symbols cycle roughly monthly
COOLDOWN_DAYS = 28  # 20 trading days in calendar days; a symbol is due only strictly after this, so windows never overlap
ARM = "tradingagents"
DIRECTION = {"Buy": "up", "Overweight": "up", "Underweight": "down", "Sell": "down"}  # Hold and REVIEW: unscored
TA_COMMIT = "9fa1196fffbcfd9de5146d2dd2869df84ab99838"
# Frozen at the first logged call. Changing any of it restarts the count under a new pre-registration.
CONFIG: dict[str, Any] = {
    "llm_provider": "anthropic",
    "deep_think_llm": "claude-sonnet-5-5",
    "quick_think_llm": "claude-haiku-5-5",
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
}
MIN_N, FUTILITY_N = advisor_score.MIN_N, 100
COST_BPS_ROUND_TRIP = 20.0  # 10 bps per side
RUNNER = Path(__file__).resolve().parents[2] / "shadow" / "tradingagents"

Runner = Callable[[str, str], dict[str, Any]]
Quote = Callable[[str, str], float]


def direction(rating: str) -> str | None:
    return DIRECTION.get(rating)


def due(ledger: Ledger, today: date, limit: int = PER_RUN) -> list[str]:
    """Symbols not called in the last COOLDOWN_DAYS, longest-waiting first, at most `limit`."""
    last: dict[str, str] = {}
    for r in ledger.events("ta_call", limit=1_000_000):
        p = json.loads(r["payload"])
        last[p["symbol"]] = max(last.get(p["symbol"], ""), p["date"])
    cutoff = (today - timedelta(days=COOLDOWN_DAYS)).isoformat()
    ready = [s for s in UNIVERSE if last.get(s, "") < cutoff]
    return sorted(ready, key=lambda s: (last.get(s, ""), s))[:limit]


def run_subprocess(symbol: str, day: str, state_dir: Path) -> dict[str, Any]:
    """Call the isolated TradingAgents environment. Raises on failure or on output without a RESULT line."""
    cfg = {**CONFIG, "memory_log_path": str(state_dir / "memory.md"), "results_dir": str(state_dir / "logs")}
    out = subprocess.run(
        ["uv", "run", "--project", str(RUNNER), "python", str(RUNNER / "runner.py"), symbol, day, json.dumps(cfg)],
        capture_output=True, text=True, check=True, env=os.environ, timeout=1800,
    ).stdout
    line = next(ln for ln in reversed(out.splitlines()) if ln.startswith("RESULT "))
    result: dict[str, Any] = json.loads(line[len("RESULT "):])
    return result


def yf_close(symbol: str, day: str) -> float:
    import yfinance as yf

    hist = yf.Ticker(symbol).history(period="7d", auto_adjust=False)["Close"].dropna()
    return float(hist[hist.index.strftime("%Y-%m-%d") <= day].iloc[-1])


def run_once(ledger: Ledger, today: date, runner: Runner, quote: Quote = yf_close, limit: int = PER_RUN) -> dict[str, int]:
    """Run every due symbol. A failure is logged as `ta_error` and the symbol is retried on the next run."""
    if not is_trading_day(today):
        return {"called": 0, "errors": 0, "skipped": 1}
    day, called, errors = today.isoformat(), 0, 0
    for sym in due(ledger, today, limit):
        try:
            res = runner(sym, day)
            ledger.append("ta_call", {
                "date": day, "arm": ARM, "symbol": sym, "rating": res["rating"], "direction": direction(res["rating"]),
                "horizon_days": HORIZON, "price": quote(sym, day), "spy_price": quote("SPY", day),
                "commit": TA_COMMIT, "config": CONFIG, "usage": {k: v for k, v in res.items() if k != "rating"},
            })
            called += 1
        except Exception as e:  # noqa: BLE001 - one bad symbol must not stop the rest; it is logged, not hidden
            ledger.append("ta_error", {"date": day, "symbol": sym, "error": f"{type(e).__name__}: {e}"[:500]})
            errors += 1
    return {"called": called, "errors": errors, "skipped": 0}


def load_calls(ledger: Ledger) -> list[dict[str, Any]]:
    rows = [json.loads(r["payload"]) for r in ledger.events("ta_call", limit=1_000_000)]
    return sorted(rows, key=lambda c: (c["date"], c["symbol"]))


def active_return(call: dict[str, Any], closes: pd.DataFrame) -> float:
    """Stock return net of round-trip costs minus SPY's, over the call's horizon (call must be settled)."""
    after = closes.loc[closes.index > pd.Timestamp(call["date"]), [call["symbol"], "SPY"]].dropna()
    end = after.iloc[call["horizon_days"] - 1]
    stock = end[call["symbol"]] / call["price"] - 1 - COST_BPS_ROUND_TRIP / 1e4
    return float(stock - (end["SPY"] / call["spy_price"] - 1))


def bootstrap_ci(values: list[float], blocks: list[str], seed: int = 0, boot: int = 5000) -> tuple[float, float]:
    """95% interval for the mean, resampling whole weeks (calls in the same week share market moves)."""
    groups: dict[str, list[float]] = {}
    for v, b in zip(values, blocks):
        groups.setdefault(b, []).append(v)
    arrs = list(groups.values())
    rng = np.random.default_rng(seed)
    means = [np.concatenate([arrs[i] for i in rng.integers(0, len(arrs), len(arrs))]).mean() for _ in range(boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(calls: list[dict[str, Any]], closes: pd.DataFrame) -> dict[str, Any]:
    """Pure: calls plus closes (columns = symbols incl. SPY) -> report dict. Verdict rules are the pre-registered ones."""
    scorable = [c for c in calls if c["direction"]]
    rows: list[dict[str, Any]] = []
    open_calls = 0
    for c in advisor_score.independent(scorable, closes):
        ok = advisor_score.settle(c, closes)
        if ok is None:
            open_calls += 1
        else:
            rows.append({**c, "correct": int(ok)})
    n, k = len(rows), sum(r["correct"] for r in rows)
    lo, hi = advisor_score.hit_interval(k, n) if n else (0.0, 1.0)
    ups = [r for r in rows if r["direction"] == "up"]
    act = [active_return(r, closes) for r in ups]
    nan = float("nan")
    alo, ahi = bootstrap_ci(act, [pd.Timestamp(r["date"]).strftime("%G-%V") for r in ups]) if len(ups) >= 2 else (nan, nan)
    if n >= FUTILITY_N and hi < 0.5:
        verdict = "FAIL (futility stop)"
    elif n >= MIN_N:
        verdict = "PASS" if lo > 0.5 and alo > 0 else "FAIL"
    else:
        verdict = "none yet"
    return {"n": n, "hit": k / n if n else nan, "lo": lo, "hi": hi, "up_n": len(ups),
            "active_mean": float(np.mean(act)) if act else nan, "active_lo": alo, "active_hi": ahi,
            "open": open_calls, "verdict": verdict}


def render(rep: dict[str, Any]) -> str:
    out = ["TRADINGAGENTS SHADOW TEST (pre-registered; see docs/tradingagents-preregistration.md)"]
    if rep["n"]:
        out.append(f"- scored independent calls n={rep['n']}: hit {rep['hit']:.1%} (95% {rep['lo']:.1%}-{rep['hi']:.1%})")
    else:
        out.append("- no settled independent calls yet")
    if rep["up_n"] >= 2:
        out.append(f"- paper portfolio of {rep['up_n']} 'up' calls, active return vs SPY net of costs: "
                   f"{rep['active_mean']:+.2%} (95% {rep['active_lo']:+.2%} to {rep['active_hi']:+.2%})")
    out.append(f"- still open (horizon not elapsed): {rep['open']}")
    v = rep["verdict"]
    out.append(f"VERDICT: {v}" if v != "none yet" else
               f"VERDICT: none yet. Needs {MIN_N} independent scored calls (futility check at {FUTILITY_N}); have {rep['n']}.")
    return "\n".join(out)


def run_score(ledger: Ledger, printer: Callable[[str], None] = print) -> dict[str, Any] | None:
    calls = load_calls(ledger)
    if not calls:
        printer("No TradingAgents calls logged yet. Run `trading-agent ta-shadow`.")
        return None
    rep = evaluate(calls, advisor_score.fetch_closes([c["symbol"] for c in calls], min(c["date"] for c in calls)))
    printer(render(rep))
    return rep
