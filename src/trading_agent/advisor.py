"""Read-only portfolio advisor: a daily digest of what changed in the real holdings, sent to its own Telegram bot.

It reads the Webull account (`get_account` only) and never places or cancels an order. Everything in the digest is
computed in code from the account, SEC filings, earnings dates and price history; no model is involved.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import date, timedelta
from typing import Any, Callable

import requests

from . import portfolio_risk
from .insider import DEFAULT_UA
from .ledger import Ledger
from .market_calendar import is_trading_day, to_trading_date
from .schemas import AccountState, utcnow

log = logging.getLogger(__name__)

MAX_HOLDINGS = 15          # filings and earnings are looked up for the largest positions only
CONCENTRATION_PCT = 15.0   # info above this share of equity for one name (theses file strategy)
ACTION_PCT = 20.0          # act (trim) above this share
AI_CLUSTER = {"NVDA", "PLTR", "VST", "INTC", "SCHG"}   # names that fall together when AI capex sentiment turns
AI_CLUSTER_PCT = 30.0
QUANTUM = {"IONQ", "RGTI", "QUBT"}
QUANTUM_PCT = 5.0
DRAWDOWN_PCT = -10.0       # info: this far under cost
REVIEW_DRAWDOWN_PCT = -35.0  # re-underwrite the thesis from scratch (a prompt to think, not a stop-loss)
EARNINGS_WITHIN_DAYS = 7
FILING_DAYS = 7


# -- data (every fetcher fails soft: a missing source must not kill the digest) ---------------------------------


def _edgar() -> tuple[dict, dict[str, int]]:
    """EDGAR request headers and the ticker -> CIK map (empty if EDGAR is unreachable)."""
    headers = {"User-Agent": os.environ.get("SEC_USER_AGENT", DEFAULT_UA)}
    try:
        tick = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=15).json()
    except Exception:
        return headers, {}
    return headers, {v["ticker"]: v["cik_str"] for v in tick.values()}


def sec_filings(symbols: list[str], days: int = FILING_DAYS, fails: list[str] | None = None) -> dict[str, list[dict]]:
    """Recent 8-K / 10-Q / 10-K filings per symbol from EDGAR; the 8-K `items` codes say what kind of event it was."""
    headers, ciks = _edgar()
    out: dict[str, list[dict]] = {}
    if not ciks:
        if fails is not None and "EDGAR" not in fails:
            fails.append("EDGAR")
        return out
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    for sym in symbols:
        if sym not in ciks:  # ETFs and foreign names have no CIK here
            continue
        try:
            r = requests.get(f"https://data.sec.gov/submissions/CIK{int(ciks[sym]):010d}.json", headers=headers, timeout=15)
            rec = r.json()["filings"]["recent"]
        except Exception:
            if fails is not None:
                fails.append(f"filings:{sym}")
            continue
        rows = [{"form": f, "date": d, "items": it}
                for f, d, it in zip(rec["form"], rec["filingDate"], rec.get("items", [""] * len(rec["form"])))
                if f in ("8-K", "10-Q", "10-K") and d >= cutoff]
        if rows:
            out[sym] = rows
    return out


def next_earnings(sym: str) -> date | None:
    try:
        import yfinance as yf

        dates = (yf.Ticker(sym).calendar or {}).get("Earnings Date") or []
        upcoming = [d for d in dates if d >= date.today()]
        return min(upcoming) if upcoming else None
    except Exception:
        return None


# -- pure logic ----------------------------------------------------------------------------------------------


def risk_flags(account: AccountState, earnings: dict[str, date], today: date) -> list[str]:
    flags = []
    eq = account.equity or 1.0
    share = {p.symbol: p.market_value / eq * 100 for p in account.positions}
    for p in account.positions:
        if share[p.symbol] > ACTION_PCT:
            flags.append(f"ACTION: {p.symbol} is {share[p.symbol]:.0f}% of equity (trim above {ACTION_PCT:.0f}%)")
        elif share[p.symbol] > CONCENTRATION_PCT:
            flags.append(f"{p.symbol} is {share[p.symbol]:.0f}% of equity (soft cap {CONCENTRATION_PCT:.0f}%)")
        under = (p.last_price / p.avg_cost - 1) * 100 if p.avg_cost > 0 else 0.0
        if under < REVIEW_DRAWDOWN_PCT:
            flags.append(f"REVIEW: {p.symbol} is {abs(under):.0f}% under cost; re-underwrite the thesis as if buying today")
        elif under < DRAWDOWN_PCT:
            flags.append(f"{p.symbol} is {abs(under):.0f}% under cost")
        e = earnings.get(p.symbol)
        if e and 0 <= (e - today).days <= EARNINGS_WITHIN_DAYS:
            flags.append(f"{p.symbol} reports earnings {e:%d %b}")
    for name, group, cap in (("AI cluster", AI_CLUSTER, AI_CLUSTER_PCT), ("Quantum basket", QUANTUM, QUANTUM_PCT)):
        tot = sum(v for s, v in share.items() if s in group)
        if tot > cap:
            flags.append(f"ACTION: {name} ({', '.join(sorted(group & share.keys()))}) is {tot:.0f}% of equity (cap {cap:.0f}%)")
    return flags


def render(account: AccountState, flags: list[str], filings: dict, earnings: dict, today: date,
           note: str = "") -> str:
    cash_pct = account.cash / account.equity * 100 if account.equity else 0.0
    lines = [f"Advisor digest, {today:%d %b %Y}",
             f"Equity ${account.equity:,.2f} | cash {cash_pct:.0f}% | {len(account.positions)} positions"]
    if note:
        lines.append(note)
    if flags:
        lines += ["", "FLAGS"] + [f"- {f}" for f in flags]
    lines.append("")
    for p in sorted(account.positions, key=lambda p: -p.market_value):
        pnl = f" ({(p.last_price / p.avg_cost - 1) * 100:+.1f}%)" if p.avg_cost > 0 else ""
        lines.append(f"{p.symbol} {p.quantity:g} @ ${p.last_price:,.2f}{pnl}")
        for f in filings.get(p.symbol, []):
            lines.append(f"  filed {f['form']} {f['date']} {f['items']}".rstrip())
        if p.symbol in earnings:
            lines.append(f"  earnings {earnings[p.symbol]:%d %b}")
    return "\n".join(lines)


# -- delivery ----------------------------------------------------------------------------------------------


TG_LIMIT = 4000  # Telegram caps a message at 4096 characters
SEND_TRIES = 3


def split_message(text: str, limit: int = TG_LIMIT) -> list[str]:
    """Break text into <= limit chunks on line boundaries; a single over-long line is hard-split. Chunks are
    labelled (i/n) when there is more than one, so a duplicate after a retry is recognisable."""
    chunks, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    chunks.append(cur)
    chunks = [c.rstrip() for c in chunks if c.strip()] or [text]
    n = len(chunks)
    return chunks if n == 1 else [f"({i}/{n})\n{c}" for i, c in enumerate(chunks, 1)]


def send(text: str, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Own bot, own credentials: never the trading bot's. Plain text so odd characters cannot break formatting.
    Each chunk is retried on its own (429 honours Telegram's retry_after), so a retry never re-sends a chunk that
    already went out. Failures are logged without the URL: it contains the bot token."""
    token = os.environ.get("ADVISOR_TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("ADVISOR_TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        return False
    for chunk in split_message(text):
        for attempt in range(1, SEND_TRIES + 1):
            wait = 2.0 ** attempt
            try:
                r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                  json={"chat_id": chat, "text": chunk}, timeout=10)
                if r.status_code == 200:
                    break
                log.warning("telegram send: HTTP %s %s", r.status_code, r.text[:200])
                if r.status_code == 429:
                    wait = float(r.json().get("parameters", {}).get("retry_after", wait))
                elif r.status_code < 500:
                    return False  # 4xx other than 429 (bad token/chat): retrying cannot help
            except (requests.RequestException, ValueError) as e:
                log.warning("telegram send: %s", type(e).__name__)
            if attempt == SEND_TRIES:
                return False
            sleep(min(wait, 60.0))
    return True


def data_gaps(fails: list[str]) -> str:
    """One line for the digest header. A missing filings table is otherwise indistinguishable from a quiet day."""
    if not fails:
        return ""
    bits = ["EDGAR unreachable (no filings)"] if "EDGAR" in fails else []
    bits += [f"{f.split(':', 1)[1]} {f.split(':', 1)[0]} fetch failed" for f in fails if ":" in f]
    return "DATA GAPS: " + "; ".join(bits) + ". No filings listed below may just mean missing data."


def missed(ledger: Ledger, today: date) -> bool:
    """True when no digest was sent today (checked by `advise-check`, a second scheduled job)."""
    return not any(json.loads(r["payload"]).get("sent") for r in ledger.events("advisor_run") if r["decision_id"] == today.isoformat())


def alert_failure(stage: str, exc: BaseException) -> None:
    """Best-effort Telegram note that the job died. Type name only: exception text can carry credentials."""
    send(f"Advisor FAILED at {stage}: {type(exc).__name__}. No digest today; see state/advisor.err.")


# -- orchestration -------------------------------------------------------------------------------------------


def run(broker: Any, ledger: Ledger, *, today: date | None = None, dry_run: bool = False, force: bool = False,
        printer: Callable[[str], None] = print) -> bool:
    """Run the digest; any crash sends a one-line failure note to Telegram, then re-raises for the launchd log."""
    try:
        return _run(broker, ledger, today=today, dry_run=dry_run, force=force, printer=printer)
    except Exception as e:
        if not dry_run:
            alert_failure("run", e)
        raise


def _run(broker: Any, ledger: Ledger, *, today: date | None, dry_run: bool, force: bool,
         printer: Callable[[str], None]) -> bool:
    today = today or date.today()
    day = today.isoformat()
    prior = [json.loads(r["payload"]) for r in ledger.events("advisor_run") if r["decision_id"] == day]
    if not dry_run and not force and prior:
        if any(p.get("sent") for p in prior):
            printer(f"advisor already ran for {day} (use --force to rerun)")
            return True
        saved = next((p["text"] for p in prior if p.get("text")), "")
        if saved:  # an earlier run built the digest but Telegram failed: resend it
            sent = send(saved)
            ledger.append("advisor_run", {"sent": sent, "resend": True}, decision_id=day)
            printer("resent the saved digest" if sent else "NOTE: resend to Telegram failed")
            return sent
        printer(f"advisor ran for {day} but nothing was sent and no text was saved (use --force to rerun)")
        return False

    account = broker.get_account(force=True)  # the only broker call this module makes
    symbols = [p.symbol for p in sorted(account.positions, key=lambda p: -p.market_value)[:MAX_HOLDINGS]]
    fails: list[str] = []
    filings = sec_filings(symbols, fails=fails)
    earnings = {s: d for s in symbols if (d := next_earnings(s))}
    note = ""
    session = to_trading_date(utcnow())
    if not is_trading_day(session):
        note = f"US markets were closed on {session:%a %d %b}: prices are from the last session."
    if gaps := data_gaps(fails):
        note = f"{note}\n{gaps}".strip()

    flags = risk_flags(account, earnings, today)
    text = render(account, flags, filings, earnings, today, note)
    risk = portfolio_risk.analyze_account(account)
    if risk:
        text += "\n" + portfolio_risk.render_risk(risk)
    printer(text)
    if dry_run:
        return True

    sent = send(text)
    ledger.append("advisor_run", {"sent": sent, "env": getattr(broker, "environment", ""),
                                  "text": "" if sent else text}, decision_id=day)  # keep the text only if it must be resent
    if not sent:
        printer("NOTE: not sent to Telegram (ADVISOR_TELEGRAM_BOT_TOKEN / ADVISOR_TELEGRAM_CHAT_ID unset or send failed)")
    return sent
