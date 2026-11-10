"""TradingAgents shadow test: scheduling, logging and the pre-registered verdict rules (docs/tradingagents-preregistration.md)."""
import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_agent import ta_shadow
from trading_agent.ledger import Ledger

TUE, SAT = date(2025, 3, 4), date(2025, 3, 8)


def fake_runner(rating: str = "Buy"):  # type: ignore[no-untyped-def]
    return lambda sym, day: {"rating": rating, "input_tokens": 10, "output_tokens": 5, "llm_calls": 3, "seconds": 1.0}


def px(sym: str, day: str) -> float:
    return 100.0


def test_never_touches_a_broker() -> None:
    src = Path(ta_shadow.__file__).read_text()
    assert not re.search(r"^\s*(from|import)\s+.*(broker|webull|execution)", src, re.M)
    assert not re.search(r"place_order|preview_order|cancel_order|submit", src)


def test_rating_mapping_matches_the_pre_registration() -> None:
    assert [ta_shadow.direction(r) for r in ("Buy", "Overweight", "Underweight", "Sell")] == ["up", "up", "down", "down"]
    assert ta_shadow.direction("Hold") is None and ta_shadow.direction("REVIEW") is None


def test_universe_is_the_frozen_40_without_duplicates() -> None:
    assert len(ta_shadow.UNIVERSE) == 40 and len(set(ta_shadow.UNIVERSE)) == 40 and "GOOG" not in ta_shadow.UNIVERSE


def test_daily_runs_cover_all_40_in_a_month_and_never_overlap_a_symbols_horizon(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.db")
    assert ta_shadow.run_once(led, TUE, fake_runner(), px) == {"called": 2, "errors": 0, "skipped": 0}
    assert ta_shadow.run_once(led, TUE, fake_runner(), px)["called"] == 2  # same day again: the next 2, never a repeat
    for i in range(1, 120):
        ta_shadow.run_once(led, TUE + timedelta(days=i), fake_runner(), px)
    by_sym: dict[str, list[date]] = {}
    for c in ta_shadow.load_calls(led):
        by_sym.setdefault(c["symbol"], []).append(date.fromisoformat(c["date"]))
    assert set(by_sym) == set(ta_shadow.UNIVERSE)
    gaps = [(b - a).days for ds in by_sym.values() for a, b in zip(ds, ds[1:])]
    assert gaps and min(gaps) >= 29  # strictly beyond 20 trading days, so advisor_score.independent keeps every call
    assert led.verify_chain()


def test_weekend_is_skipped(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.db")
    assert ta_shadow.run_once(led, SAT, fake_runner(), px) == {"called": 0, "errors": 0, "skipped": 1}


def test_a_failing_symbol_is_logged_and_retried_not_hidden(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.db")

    def flaky(sym: str, day: str) -> dict[str, Any]:
        if sym == "AAPL":
            raise RuntimeError("boom")
        return fake_runner()(sym, day)

    res = ta_shadow.run_once(led, TUE, flaky, px)
    assert res == {"called": 1, "errors": 1, "skipped": 0}  # AAPL fails, MSFT (the other of the 2 due) still runs
    assert [json.loads(r["payload"])["symbol"] for r in led.events("ta_error")] == ["AAPL"]
    assert "AAPL" in ta_shadow.due(led, TUE)  # not logged as a call, so it is still due


def closes_for(calls: list[dict[str, Any]], stock_drift: float) -> pd.DataFrame:
    idx = pd.bdate_range("2025-01-01", periods=60)
    cols = {"SPY": np.full(len(idx), 100.0)}
    for c in calls:
        cols[c["symbol"]] = 100.0 * (1 + stock_drift) ** np.arange(len(idx))
    return pd.DataFrame(cols, index=idx)


def many_calls(n: int, direction: str) -> list[dict[str, Any]]:
    return [{"date": "2025-01-02", "arm": ta_shadow.ARM, "symbol": f"S{i}", "direction": direction,
             "horizon_days": 20, "price": 100.0, "spy_price": 100.0} for i in range(n)]


def test_no_verdict_before_the_minimum_and_open_calls_are_not_scored() -> None:
    calls = many_calls(50, "up") + [{**c, "date": "2025-03-20", "symbol": f"T{i}"} for i, c in enumerate(many_calls(5, "up"))]
    rep = ta_shadow.evaluate(calls, closes_for(many_calls(50, "up") + [{"symbol": f"T{i}"} for i in range(5)], 0.01))
    assert rep["n"] == 50 and rep["open"] == 5 and rep["verdict"] == "none yet"


def test_futility_stop_at_100_when_calls_are_clearly_wrong() -> None:
    calls = many_calls(100, "up")  # stocks fall while SPY is flat, so every 'up' call is wrong
    rep = ta_shadow.evaluate(calls, closes_for(calls, -0.01))
    assert rep["n"] == 100 and rep["hit"] == 0.0 and rep["verdict"] == "FAIL (futility stop)"


def test_pass_needs_both_the_hit_rate_and_net_active_return() -> None:
    calls = many_calls(300, "up")
    rep = ta_shadow.evaluate(calls, closes_for(calls, 0.01))  # every call right, +20% over the window vs flat SPY
    assert rep["n"] == 300 and rep["lo"] > 0.5 and rep["active_lo"] > 0 and rep["verdict"] == "PASS"
    rep_tiny = ta_shadow.evaluate(calls, closes_for(calls, 0.00001))  # right but gain (0.02%) is below the 20 bps cost
    assert rep_tiny["hit"] == 1.0 and rep_tiny["active_mean"] < 0 and rep_tiny["verdict"] == "FAIL"


def test_hold_calls_are_logged_but_never_scored(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.db")
    ta_shadow.run_once(led, TUE, fake_runner("Hold"), px, limit=3)
    calls = ta_shadow.load_calls(led)
    assert len(calls) == 3 and all(c["direction"] is None for c in calls)
    assert ta_shadow.evaluate(calls, closes_for(calls, 0.01))["n"] == 0
