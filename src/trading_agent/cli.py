"""Command-line entry point.

    trading-agent accounts                 list Webull accounts (find WEBULL_ACCOUNT_ID)
    trading-agent probe --symbol SPY       dump raw Webull responses to check field mappings
    trading-agent research                 post-close research cycle
    trading-agent execute                  in-session execution of queued proposals
    trading-agent monitor                  reconcile, circuit breakers, exits
    trading-agent tick                     scheduler entry: runs whichever of the above is due (US/Eastern)
    trading-agent status                   kill switch, open trades, orders, recent events
    trading-agent kill --reason "..."      operator stop: block new orders, cancel working entries
    trading-agent unkill
    trading-agent verify-ledger            check the audit hash chain
    trading-agent calibration              the agent's stated confidence vs actual results on closed trades
    trading-agent backtest --start 2024-01-01 [--end ...] [--cash 1500] [--sweep SPYM]
                                           replay history through the live pipeline

Add `--broker sim` to any cycle to run against synthetic data with no credentials.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import socket
import sys
from pathlib import Path

from .agents import BaselineMomentumAgent
from .config import TradingMode, load_events, load_risk_limits, load_settings, load_universe
from .killswitch import KillSwitch
from .ledger import Ledger
from .orchestrator import Orchestrator


def _sim_broker(universe):
    from .broker.simulated import SimulatedBroker

    b = SimulatedBroker(cash=10_000)
    for i, sym in enumerate(sorted(universe.symbols)):
        start = 50 + 10 * i
        b.set_trend_bars(sym, start=start, daily_pct=0.15 - 0.02 * (i % 10))
        last = b.bars[sym][-1].close
        b.set_quote(sym, bid=round(last * 0.9998, 2), ask=round(last * 1.0002, 2), last=last)
    return b


NETWORK_TIMEOUT_SECONDS = 60  # backstop for any library call that forgets its own timeout


@contextlib.contextmanager
def _single_instance(state_dir: Path):
    """Exclusive lock so a manual run can never overlap the scheduled tick and double-submit."""
    state_dir.mkdir(parents=True, exist_ok=True)
    with open(state_dir / "agent.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another trading-agent cycle is running; try again shortly")
        yield


def _run_cycle(args) -> None:
    orch = _build(args)
    print(f"{orch.now().isoformat(timespec='seconds')} mode={orch.settings.trading_mode.value} "
          f"env={orch.settings.webull_environment} broker={args.broker} agent={orch.agent.name}")
    if args.cmd == "morning-report":
        reports = [orch.morning_briefing()]
    elif args.cmd == "tick":
        reports = orch.tick()
    elif args.cmd == "trade-now":
        reports = [orch.research()]
        if orch.ledger.pending():
            reports.append(orch.execute())
        reports.append(orch.monitor())
    else:
        reports = [getattr(orch, args.cmd)()]
    for rep in reports:
        print(f" [{rep.kind}]")
        for n in rep.notes:
            print(f"  - {n}")


def _build(args) -> Orchestrator:
    settings = load_settings()
    limits, universe, events = load_risk_limits(), load_universe(), load_events()
    if os.environ.get("CASH_SWEEP_ENABLED", "").lower() in ("1", "true", "yes"):
        from .config import CashSweep
        sym = os.environ.get("CASH_SWEEP_SYMBOL", "SPYM")
        limits = limits.model_copy(update={"cash_sweep": CashSweep(enabled=True, symbol=sym, reserve_pct=5.0)})
    if args.broker == "sim":
        broker = _sim_broker(universe)
        settings = settings.model_copy(update={"state_dir": settings.state_dir / "sim"})
    else:
        from .broker.webull import WebullBroker

        if not settings.webull_account_id:
            sys.exit("WEBULL_ACCOUNT_ID is not set (run `trading-agent accounts`)")
        broker = WebullBroker(settings.webull_account_id, settings.webull_region, settings.webull_environment)
        if args.broker == "paper":
            from .broker.paper import PaperBroker

            # Real quotes, simulated fills: "sending" orders only ever reaches the paper book.
            os.environ["TRADING_AGENT_PAPER"] = "1"
            settings = settings.model_copy(update={"state_dir": settings.state_dir / "paper",
                                                   "trading_mode": TradingMode.BROKER, "webull_environment": "paper"})
            broker = PaperBroker(broker, settings.state_dir / "paper_broker.json")
    if settings.trading_mode == TradingMode.BROKER and settings.is_production and not limits.live_trading.enabled:
        print("NOTE: prod + broker mode but live_trading.enabled is false: every entry will be risk-rejected.")
    agent = BaselineMomentumAgent()
    ledger = Ledger(_ledger_path(settings))
    continuous = getattr(args, "continuous", None)
    return Orchestrator(settings=settings, limits=limits, universe=universe, events=events, broker=broker,
                        ledger=ledger, agent=agent, continuous_trading=continuous)


def _ledger_path(settings) -> Path:
    """Shadow runs get their own ledger so they never write into the one holding real orders. The first shadow
    run starts from a copy of the live ledger, so open trades carry over; after that the two diverge."""
    live = settings.state_dir / "ledger.db"
    if settings.trading_mode != TradingMode.SHADOW:
        return live
    shadow = settings.state_dir / "shadow" / "ledger.db"
    if not shadow.exists():
        shadow.parent.mkdir(parents=True, exist_ok=True)
        if live.exists():
            shutil.copy2(live, shadow)
    return shadow


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="trading-agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("research", "execute", "monitor", "tick", "morning-report", "trade-now"):
        c = sub.add_parser(name)
        c.add_argument("--broker", choices=["webull", "paper", "sim"], default="webull",
                       help="paper: live Webull prices, simulated fills, separate ledger in state/paper")
        c.add_argument("--agent", choices=["baseline"], default="baseline")
        if name == "tick":
            c.add_argument("--continuous", action="store_true", default=None,
                           help="Enable continuous intraday scans every SCAN_INTERVAL_MINUTES")
    sub.add_parser("accounts")
    ad = sub.add_parser("advise", help="read-only daily digest of the real holdings, sent to the advisor Telegram bot")
    ad.add_argument("--dry-run", action="store_true", help="print only: no Telegram, no ledger entry")
    ad.add_argument("--force", action="store_true", help="run again even if today's digest was already sent")
    sub.add_parser("advise-check", help="Telegram a warning if today's advisor digest was not sent (second launchd job)")
    sub.add_parser("advise-score", help="score the advisor prediction log against the pre-registered pass bar")
    ta = sub.add_parser("ta-shadow", help="shadow-run TradingAgents on the symbols due today; places no orders")
    ta.add_argument("--measure", metavar="SYMBOL", help="one real run to measure cost and latency; logs nothing")
    sub.add_parser("ta-score", help="score the TradingAgents shadow log against its pre-registered pass bar")
    pr = sub.add_parser("probe")
    pr.add_argument("--symbol", default="SPY")
    sub.add_parser("status")
    k = sub.add_parser("kill")
    k.add_argument("--reason", required=True)
    sub.add_parser("unkill")
    sub.add_parser("verify-ledger")
    sub.add_parser("calibration")
    bt = sub.add_parser("backtest", help="replay historical daily bars through the live decision pipeline")
    bt.add_argument("--start", required=True, type=_date, help="first trading day (YYYY-MM-DD)")
    bt.add_argument("--end", type=_date, default=None, help="last trading day (default: yesterday)")
    bt.add_argument("--agent", choices=["baseline"], default="baseline")
    bt.add_argument("--cash", type=float, default=1500.0, help="starting cash in USD")
    bt.add_argument("--no-trailing", action="store_true", help="disable the trailing stop (A/B comparison)")
    bt.add_argument("--no-halt", action="store_true",
                    help="keep trading after the drawdown kill switch would have tripped (it is still reported)")
    bt.add_argument("--ignore-earnings", action="store_true",
                    help="allow stocks with no known earnings date (live blocks them)")
    sweep = bt.add_mutually_exclusive_group()
    sweep.add_argument("--sweep", metavar="SYMBOL", default=None,
                       help="park idle cash in this ETF (e.g. SPYM, SGOV), overriding cash_sweep in the config")
    sweep.add_argument("--no-sweep", action="store_true", help="leave idle cash uninvested, whatever the config says")
    bt.add_argument("--out", type=Path, default=None, help="directory for summary.json, trades.csv, equity.csv")
    # Databento institutional market data commands
    db_p = sub.add_parser("databento", help="inspect Databento market data connection, datasets, and query costs")
    db_sub = db_p.add_subparsers(dest="db_cmd", required=True)
    db_sub.add_parser("probe", help="check Databento API key, connectivity, and dataset catalog")
    db_cost = db_sub.add_parser("cost", help="estimate query cost in USD before downloading")
    db_cost.add_argument("--symbols", required=True, help="comma-separated tickers, e.g. SPY,AAPL")
    db_cost.add_argument("--start", required=True, type=_date, help="start date YYYY-MM-DD")
    db_cost.add_argument("--end", default=None, type=_date, help="end date YYYY-MM-DD")
    db_cost.add_argument("--dataset", default=None, help="Databento dataset, default EQUS.SUMMARY")
    db_bars = db_sub.add_parser("bars", help="download and display historical bars from Databento")
    db_bars.add_argument("--symbols", required=True, help="comma-separated tickers, e.g. SPY,AAPL")
    db_bars.add_argument("--start", required=True, type=_date, help="start date YYYY-MM-DD")
    db_bars.add_argument("--end", default=None, type=_date, help="end date YYYY-MM-DD")
    db_bars.add_argument("--dataset", default=None, help="Databento dataset, default EQUS.SUMMARY")

    qr = sub.add_parser("quant-research", help="walk-forward test of the cross-sectional signals with luck-adjusted statistics")
    qr.add_argument("--strategy", choices=["cross-section", "trend", "core-trend"], default="cross-section",
                    help="cross-section: long/short stock ranking; trend: time-series momentum on the ETF set; "
                         "core-trend: the pre-registered static core with trend-gated equity")
    qr.add_argument("--diversified", action="store_true",
                    help="trend only: add the pre-registered bond/commodity/dollar/ex-US ETFs to the universe ETFs")
    qr.add_argument("--start", type=_date, default=None, help="first trading day (default: 6 years ago, 10 for trend)")
    qr.add_argument("--end", type=_date, default=None, help="last trading day (default: yesterday)")
    qr.add_argument("--out", type=Path, default=None, help="directory for quant_report.json")
    args = p.parse_args(argv)

    settings = load_settings()
    if args.cmd in ("accounts", "probe"):
        from .broker.webull import WebullBroker

        b = WebullBroker(settings.webull_account_id, settings.webull_region, settings.webull_environment)
        out = b.list_accounts() if args.cmd == "accounts" else b.probe(args.symbol)
        print(json.dumps(out, indent=2, default=str))
    elif args.cmd == "advise":
        from . import advisor
        from .broker.webull import WebullBroker

        socket.setdefaulttimeout(NETWORK_TIMEOUT_SECONDS)
        if not settings.webull_account_id:
            sys.exit("WEBULL_ACCOUNT_ID is not set (run `trading-agent accounts`)")
        broker = WebullBroker(settings.webull_account_id, settings.webull_region, settings.webull_environment)
        ok = advisor.run(broker, Ledger(settings.state_dir / "advisor" / "ledger.db"),
                         dry_run=args.dry_run, force=args.force)
        sys.exit(0 if ok or args.dry_run else 1)
    elif args.cmd == "advise-check":
        from datetime import date

        from . import advisor

        if advisor.missed(Ledger(settings.state_dir / "advisor" / "ledger.db"), date.today()):
            advisor.send("Advisor: no digest was sent today. Check state/advisor.err and `launchctl list | grep advisor`.")
            sys.exit(1)
    elif args.cmd == "advise-score":
        from . import advisor_score

        advisor_score.run(Ledger(settings.state_dir / "advisor" / "ledger.db"))
    elif args.cmd in ("ta-shadow", "ta-score"):
        from datetime import date

        from . import ta_shadow

        ta_dir = settings.state_dir / "trading_agents"
        ta_dir.mkdir(parents=True, exist_ok=True)
        if args.cmd == "ta-score":
            ta_shadow.run_score(Ledger(ta_dir / "ledger.db"))
        elif args.measure:
            print(json.dumps(ta_shadow.run_subprocess(args.measure, date.today().isoformat(), ta_dir), indent=2))
        else:
            res = ta_shadow.run_once(Ledger(ta_dir / "ledger.db"), date.today(),
                                     lambda s, d: ta_shadow.run_subprocess(s, d, ta_dir))
            print(res)
            sys.exit(1 if res["errors"] else 0)
    elif args.cmd in ("research", "execute", "monitor", "tick", "morning-report", "trade-now"):
        socket.setdefaulttimeout(NETWORK_TIMEOUT_SECONDS)
        lock_dir = settings.state_dir / args.broker if args.broker in ("sim", "paper") else settings.state_dir
        with _single_instance(lock_dir):  # paper has its own lock so it never blocks a live tick
            _run_cycle(args)
    elif args.cmd == "kill":
        KillSwitch(settings.state_dir).engage(args.reason, by="operator")
        print("kill switch ENGAGED. The next execute/monitor pass cancels working entry orders.")
    elif args.cmd == "unkill":
        KillSwitch(settings.state_dir).release()
        print("kill switch released")
    elif args.cmd == "verify-ledger":
        ok = Ledger(_ledger_path(settings)).verify_chain()
        print("ledger hash chain OK" if ok else "LEDGER TAMPERING DETECTED")
        sys.exit(0 if ok else 1)
    elif args.cmd == "status":
        _status(settings)
    elif args.cmd == "calibration":
        _calibration(settings)
    elif args.cmd == "databento":
        _databento(args)
    elif args.cmd == "backtest":
        socket.setdefaulttimeout(NETWORK_TIMEOUT_SECONDS)
        _backtest(args, settings)
    elif args.cmd == "quant-research":
        socket.setdefaulttimeout(NETWORK_TIMEOUT_SECONDS)
        _quant_research(args, settings)


def _date(s: str):
    from datetime import date

    return date.fromisoformat(s)


def _backtest(args, settings) -> None:
    from datetime import date, datetime, timedelta

    from .backtest import Backtester, load_bars, load_earnings_history

    limits, universe = load_risk_limits(), load_universe()
    end = args.end or date.today() - timedelta(days=1)
    if args.no_trailing:
        limits = limits.model_copy(update={"execution": limits.execution.model_copy(update={"trailing_stops": False})})
    if args.ignore_earnings:
        limits = limits.model_copy(update={"events": limits.events.model_copy(
            update={"require_earnings_data_for_stocks": False})})
    if args.sweep or args.no_sweep:
        cs = limits.cash_sweep.model_copy(update={"enabled": not args.no_sweep,
                                                  **({"symbol": args.sweep.upper()} if args.sweep else {})})
        limits = limits.model_copy(update={"cash_sweep": cs})
    cache_dir = settings.state_dir / "backtest_cache"
    symbols = sorted(set(universe.symbols) | ({limits.cash_sweep.symbol} if limits.cash_sweep.enabled else set()))
    print(f"loading daily bars for {len(symbols)} symbols ...")
    bars = load_bars(symbols, args.start, end, cache_dir)
    stocks = [s for s, sec in universe.symbols.items() if sec.type == "EQUITY"]
    earnings = {} if args.ignore_earnings else load_earnings_history(stocks, cache_dir)
    bt = Backtester(bars=bars, agent=BaselineMomentumAgent(), limits=limits, universe=universe, start=args.start,
                    end=end, starting_cash=args.cash, earnings_history=earnings, halt_on_kill_switch=not args.no_halt)
    result = bt.run()
    if not args.ignore_earnings:
        for s in sorted(x for x in stocks if not earnings.get(x)):
            result.warnings.append(f"{s}: no earnings history, so never traded (use --ignore-earnings to allow)")
    missing = sorted(set(symbols) - set(bars))
    if missing:
        result.warnings.append(f"no price data for {', '.join(missing)}")
    result.warnings.append("universe is today's list (survivorship bias); no historical news is replayed")
    print(result.report())
    out = args.out or settings.state_dir / "backtests" / datetime.now().strftime("%Y%m%d-%H%M%S")
    result.write(out)
    print(f"wrote {out}/summary.json, trades.csv, equity.csv")


def _quant_research(args, settings) -> None:
    from datetime import date, timedelta

    from .backtest import load_bars
    from .quant.research import build_closes, research_report
    from .quant.trend import DIVERSIFIERS, PRIOR_TRIALS, PRIOR_TRIALS_AFTER_UNIVERSE_TEST, trend_report

    end = args.end or date.today() - timedelta(days=1)
    if args.strategy == "core-trend":
        from .quant.core_trend import DATA_START, SYMBOLS, core_trend_report

        print("loading daily bars for the core-trend study ...")
        closes = build_closes(load_bars(list(SYMBOLS.values()), args.start or DATA_START, end,
                                        settings.state_dir / "backtest_cache"))
        closes = closes.rename(columns={v: k for k, v in SYMBOLS.items()})
        report = core_trend_report(closes[["equity", "bonds", "gold"]], closes["tbill"].dropna(), closes["sleeve"])
        out = args.out or settings.state_dir / "quant"
        out.mkdir(parents=True, exist_ok=True)
        (out / "core_trend_report.json").write_text(json.dumps(report, indent=2, default=str))
        if args.start:
            print("NOTE: --start changes the sample; this is not the registered run")
        print(json.dumps({k: report[k] for k in ("data", "sample", "stats", "criteria", "verdict")}, indent=2, default=str))
        print(f"wrote {out}/core_trend_report.json")
        return
    universe = load_universe()
    trend = args.strategy == "trend"
    start = args.start or end - timedelta(days=(10 if trend else 6) * 365)
    kind = "ETF" if trend else "EQUITY"
    symbols = sorted(s for s, sec in universe.symbols.items() if sec.type == kind)
    if trend and args.diversified:
        symbols = sorted(set(symbols) | set(DIVERSIFIERS))
    print(f"loading daily bars for {len(symbols)} {kind} symbols ...")
    closes = build_closes(load_bars(symbols, start, end, settings.state_dir / "backtest_cache"))
    closes = closes.loc[str(start):]  # drop the warm-up history load_bars prepends
    closes = closes.dropna(axis=1, thresh=int(len(closes) * 0.9))  # symbols that IPO'd mid-sample would bias ranks
    if trend:
        prior = PRIOR_TRIALS_AFTER_UNIVERSE_TEST if args.diversified else PRIOR_TRIALS
        report = trend_report(closes.dropna(), prior_trials=prior)
    else:
        report = research_report(closes)
    print(json.dumps(report, indent=2, default=str))
    out = args.out or settings.state_dir / "quant"
    out.mkdir(parents=True, exist_ok=True)
    name = ("trend_diversified_report.json" if args.diversified else "trend_report.json") if trend else "quant_report.json"
    (out / name).write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {out}/{name}")


def _calibration(settings) -> None:
    from .backtest import calibration
    from .schemas import Proposal

    led = Ledger(_ledger_path(settings))
    pairs = []
    for t in led.iter_rows("SELECT * FROM trades WHERE status='CLOSED'"):
        pa = led.db.execute("SELECT proposal FROM pending_actions WHERE decision_id=?", (t["decision_id"],)).fetchone()
        fills = led.db.execute("SELECT SUM(filled_quantity) q, SUM(filled_quantity * filled_price) v FROM orders "
                               "WHERE decision_id=? AND purpose IN ('EXIT','STOP') AND state='FILLED'",
                               (t["decision_id"],)).fetchone()
        risk = abs(t["entry_price"] - (t["initial_stop"] or t["stop_loss"]))
        if pa is None or not fills["q"] or risk <= 0:
            continue
        sign = -1 if t["side"] == "SELL_SHORT" else 1
        pairs.append((Proposal.model_validate_json(pa["proposal"]).trade.confidence,
                      sign * (fills["v"] / fills["q"] - t["entry_price"]) / risk))
    print(f"{len(pairs)} closed system trades with a known confidence and exit fill")
    for bucket, row in calibration(pairs).items():
        print(f"  confidence {bucket}: {row}")


def _status(settings) -> None:
    ks = KillSwitch(settings.state_dir)
    led = Ledger(_ledger_path(settings))
    limits = load_risk_limits()
    target = getattr(limits.account, "daily_profit_target_usd", 10.0)
    print(f"mode={settings.trading_mode.value} env={settings.webull_environment} continuous={settings.continuous_trading}")
    print(f"daily profit target: +${target:.2f} USD")
    print(f"kill switch: {'ENGAGED - ' + ks.reason() if ks.engaged() else 'off'}")
    print("open trades:")
    for t in led.open_trades():
        print(f"  {t['symbol']} x{t['quantity']} entry {t['entry_price']} stop {t['stop_loss']} "
              f"target {t['take_profit']} time-stop {t['time_stop_date']}")
    print("live orders:")
    for o in led.live_orders():
        print(f"  {o['purpose']} {o['side']} {o['symbol']} x{o['quantity']} {o['order_type']} {o['state']}")
    print("pending actions:")
    for r in led.pending():
        print(f"  {r['decision_id'][:24]} created {r['created_at'][:19]}")
    print("recent events:")
    for e in led.events(limit=15):
        print(f"  {e['ts'][:19]} {e['kind']:<16} {e['payload'][:110]}")


def _databento(args) -> None:
    from datetime import date

    from .databento_data import DatabentoClient

    client = DatabentoClient()
    if not client.is_available:
        print("Databento is not configured. Set DATABENTO_API_KEY in your .env file.")
        print("Sign up and get your API key from: https://databento.com/portal/keys")
        return

    if args.db_cmd == "probe":
        print("Databento Client: CONNECTED")
        print(f"Default Dataset: {client.default_dataset}")
        print(f"Cost Limit: ${client.cost_limit_usd:.2f} USD")
        try:
            datasets = client.list_datasets()
            print(f"Available Datasets ({len(datasets)}): {', '.join(datasets[:8])}...")
            schemas = client.list_schemas()
            print(f"Available Schemas for {client.default_dataset}: {', '.join(schemas)}")
        except Exception as e:
            print(f"Error querying Databento metadata: {e}")
    elif args.db_cmd == "cost":
        symbols = [s.strip().upper() for s in args.symbols.split(",")]
        end = args.end or date.today()
        try:
            cost = client.estimate_cost(symbols, args.start, end, dataset=args.dataset)
            print(f"Estimated query cost for {symbols} ({args.start} to {end}): ${cost:.4f} USD")
        except Exception as e:
            print(f"Cost estimate failed: {e}")
    elif args.db_cmd == "bars":
        symbols = [s.strip().upper() for s in args.symbols.split(",")]
        end = args.end or date.today()
        try:
            bars = client.get_daily_bars(symbols, args.start, end, dataset=args.dataset)
            for s, b_list in bars.items():
                print(f"{s}: {len(b_list)} bars loaded.")
                if b_list:
                    first, last = b_list[0], b_list[-1]
                    print(f"  First: {first.ts.date()} close={first.close}")
                    print(f"  Last:  {last.ts.date()} close={last.close}")
        except Exception as e:
            print(f"Failed to load bars: {e}")


if __name__ == "__main__":
    main()
