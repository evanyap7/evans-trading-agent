from __future__ import annotations

import inspect
import json
from datetime import date

import pytest

from trading_agent import advisor
from trading_agent.ledger import Ledger
from trading_agent.schemas import AccountState, Position, utcnow

TODAY = date(2026, 10, 30)


def account(*positions: Position, equity: float = 1000.0, cash: float = 100.0) -> AccountState:
    return AccountState(account_id="T", equity=equity, cash=cash, buying_power=cash, positions=list(positions),
                        open_orders=[], as_of=utcnow())


class FakeBroker:
    environment = "test"

    def __init__(self, acct: AccountState):
        self.acct = acct

    def get_account(self, force: bool = False) -> AccountState:
        return self.acct


def stub_sources(monkeypatch):
    monkeypatch.setattr(advisor, "sec_filings", lambda *a, **k: {})
    monkeypatch.setattr(advisor.portfolio_risk, "analyze_account", lambda acct: None)
    monkeypatch.setattr(advisor, "next_earnings", lambda s: None)


def test_risk_flags():
    acct = account(Position(symbol="AAA", quantity=10, avg_cost=40.0, last_price=30.0),  # 30% of equity, -25% vs cost
                   Position(symbol="BBB", quantity=1, avg_cost=100.0, last_price=100.0))
    flags = advisor.risk_flags(acct, {"BBB": date(2026, 11, 3)}, TODAY)
    assert any("AAA is 30% of equity" in f for f in flags)
    assert any("AAA is 25% under cost" in f for f in flags)
    assert any("BBB reports earnings 03 Nov" in f for f in flags)
    assert advisor.risk_flags(acct, {"BBB": date(2026, 12, 1)}, TODAY) == flags[:2]  # far-off earnings: no flag


def test_risk_flag_levels_and_clusters():
    def flags(**mv):  # symbol -> market value on a $1000 account
        return advisor.risk_flags(account(*(Position(symbol=s, quantity=1, avg_cost=v, last_price=v) for s, v in mv.items())),
                                  {}, TODAY)

    assert flags(TSLA=170) == ["TSLA is 17% of equity (soft cap 15%)"]  # info band: no ACTION
    assert flags(TSLA=210)[0].startswith("ACTION: TSLA")                # above 20%: act
    cluster = flags(NVDA=150, PLTR=100, VST=100)                        # 35% AI cluster, no single name over 20%
    assert any(f.startswith("ACTION: AI cluster") for f in cluster)
    assert any(f.startswith("ACTION: Quantum basket") for f in flags(IONQ=40, RGTI=30))
    assert flags(IONQ=20, RGTI=20) == []                                # 4% quantum: within cap
    p = Position(symbol="INTC", quantity=1, avg_cost=100.0, last_price=60.0)  # 40% under cost
    assert any(f.startswith("REVIEW: INTC") for f in advisor.risk_flags(account(p), {}, TODAY))


def test_advisor_never_trades():
    src = inspect.getsource(advisor)
    for verb in (".place(", ".cancel(", ".preview("):
        assert verb not in src


def test_run_sends_the_digest_once_and_logs_the_run(monkeypatch):
    stub_sources(monkeypatch)
    monkeypatch.setattr(advisor, "is_trading_day", lambda d: True)
    monkeypatch.setattr(advisor, "sec_filings", lambda *a, **k: {"AAA": [{"form": "8-K", "date": "2026-10-29", "items": "2.02"}]})
    monkeypatch.setattr(advisor, "next_earnings", lambda s: date(2026, 11, 3))
    sent: list[str] = []
    monkeypatch.setattr(advisor, "send", lambda text: sent.append(text) or True)
    broker = FakeBroker(account(Position(symbol="AAA", quantity=1, avg_cost=50.0, last_price=55.0)))
    ledger = Ledger(":memory:")

    assert advisor.run(broker, ledger, today=TODAY, printer=lambda s: None)
    assert sent == ["Advisor digest, 30 Oct 2026\nEquity $1,000.00 | cash 10% | 1 positions\n\nFLAGS\n"
                    "- AAA reports earnings 03 Nov\n\nAAA 1 @ $55.00 (+10.0%)\n  filed 8-K 2026-10-29 2.02\n  earnings 03 Nov"]
    assert [(r["kind"], json.loads(r["payload"])) for r in ledger.events()] == [
        ("advisor_run", {"sent": True, "env": "test", "text": ""})]

    advisor.run(broker, ledger, today=TODAY, printer=lambda s: None)  # same day: no second digest
    assert len(sent) == 1 and len(ledger.events()) == 1
    assert ledger.verify_chain()


def test_dry_run_writes_nothing(monkeypatch):
    stub_sources(monkeypatch)
    monkeypatch.setattr(advisor, "send", lambda text: pytest.fail("dry run must not send"))
    ledger = Ledger(":memory:")
    broker = FakeBroker(account(Position(symbol="AAA", quantity=1, avg_cost=50.0, last_price=50.0)))
    advisor.run(broker, ledger, today=TODAY, dry_run=True, printer=lambda s: None)
    assert ledger.events() == []


# -- reliability: delivery, data gaps, resend, failure alert ---------------------------------------------------


class FakeResp:
    def __init__(self, code: int, body: dict | None = None):
        self.status_code, self._body, self.text = code, body or {}, str(body)

    def json(self) -> dict:
        return self._body


def telegram(monkeypatch, replies: list):
    monkeypatch.setenv("ADVISOR_TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("ADVISOR_TELEGRAM_CHAT_ID", "1")
    sent: list[str] = []

    def post(url, json, timeout):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        if r.status_code == 200:
            sent.append(json["text"])
        return r

    monkeypatch.setattr(advisor.requests, "post", post)
    return sent


def test_split_message_hard_splits_long_lines_and_labels_chunks():
    assert advisor.split_message("short") == ["short"]
    parts = advisor.split_message("x" * 9000)
    assert len(parts) == 3 and parts[0].startswith("(1/3)\n")
    assert all(len(p) <= advisor.TG_LIMIT + 10 for p in parts)
    assert "".join(p.split("\n", 1)[1].strip() for p in parts) == "x" * 9000


def test_send_retries_429_with_retry_after_then_succeeds(monkeypatch):
    sent = telegram(monkeypatch, [FakeResp(429, {"parameters": {"retry_after": 7}}), FakeResp(200)])
    waits: list[float] = []
    assert advisor.send("hi", sleep=waits.append) and sent == ["hi"] and waits == [7.0]


def test_send_does_not_resend_chunks_that_already_went_out(monkeypatch):
    # chunk 1 ok, chunk 2 fails twice with 500 then succeeds: exactly two messages delivered, none twice
    sent = telegram(monkeypatch, [FakeResp(200), FakeResp(500), FakeResp(500), FakeResp(200)])
    assert advisor.send("a" * 3000 + "\n" + "b" * 3000, sleep=lambda s: None)
    assert [m[:5] for m in sent] == ["(1/2)", "(2/2)"]


def test_send_gives_up_on_bad_token_and_after_max_tries(monkeypatch):
    telegram(monkeypatch, [FakeResp(401)])
    assert advisor.send("hi", sleep=lambda s: None) is False  # 4xx: no retry
    replies = [advisor.requests.ConnectionError()] * advisor.SEND_TRIES
    telegram(monkeypatch, replies)
    assert advisor.send("hi", sleep=lambda s: None) is False and replies == []


def test_data_gaps_names_what_is_missing():
    assert advisor.data_gaps([]) == ""
    g = advisor.data_gaps(["EDGAR", "filings:AAA"])
    assert "EDGAR unreachable" in g and "AAA filings fetch failed" in g and "may just mean missing data" in g


def test_digest_shows_data_gaps(monkeypatch):
    stub_sources(monkeypatch)
    monkeypatch.setattr(advisor, "sec_filings", lambda *a, fails=None, **k: (fails.append("EDGAR"), {})[1])
    lines: list[str] = []
    broker = FakeBroker(account(Position(symbol="AAA", quantity=1, avg_cost=50.0, last_price=50.0)))
    advisor.run(broker, Ledger(":memory:"), today=TODAY, dry_run=True, printer=lines.append)
    assert "DATA GAPS: EDGAR unreachable" in lines[0]


def test_failed_send_is_resent_without_rebuilding_the_digest(monkeypatch):
    stub_sources(monkeypatch)
    outcomes = iter([False, True])
    texts: list[str] = []
    monkeypatch.setattr(advisor, "send", lambda text: (texts.append(text), next(outcomes))[1])
    broker, ledger = FakeBroker(account(Position(symbol="AAA", quantity=1, avg_cost=50.0, last_price=50.0))), Ledger(":memory:")

    assert advisor.run(broker, ledger, today=TODAY, printer=lambda s: None) is False
    monkeypatch.setattr(broker, "get_account", lambda force=False: pytest.fail("a resend must not rebuild the digest"))
    assert advisor.run(broker, ledger, today=TODAY, printer=lambda s: None) is True  # resend
    assert texts[0] == texts[1] and advisor.missed(ledger, TODAY) is False
    assert advisor.run(broker, ledger, today=TODAY, printer=lambda s: None) is True and len(texts) == 2  # now truly done


def test_crash_sends_a_failure_note_and_reraises(monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(advisor, "send", lambda text: sent.append(text) or True)

    class Boom(FakeBroker):
        def get_account(self, force: bool = False):
            raise RuntimeError("secret-token-in-message")

    with pytest.raises(RuntimeError):
        advisor.run(Boom(account()), Ledger(":memory:"), today=TODAY, printer=lambda s: None)
    assert sent and "RuntimeError" in sent[0] and "secret" not in sent[0]


def test_missed_is_true_until_a_digest_is_sent():
    ledger = Ledger(":memory:")
    assert advisor.missed(ledger, TODAY)
    ledger.append("advisor_run", {"sent": False}, decision_id=TODAY.isoformat())
    assert advisor.missed(ledger, TODAY)
    ledger.append("advisor_run", {"sent": True}, decision_id=TODAY.isoformat())
    assert not advisor.missed(ledger, TODAY)


def test_digest_notes_a_closed_market(monkeypatch):
    stub_sources(monkeypatch)
    monkeypatch.setattr(advisor, "is_trading_day", lambda d: False)
    lines: list[str] = []
    broker = FakeBroker(account(Position(symbol="AAA", quantity=1, avg_cost=50.0, last_price=50.0)))
    advisor.run(broker, Ledger(":memory:"), today=TODAY, dry_run=True, printer=lines.append)
    assert "US markets were closed" in lines[0]
