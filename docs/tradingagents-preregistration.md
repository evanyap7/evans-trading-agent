# TradingAgents shadow test: pre-registration

Written 2026-11-10, before any call was logged. Self-attested; the git commit timestamp is the only external stamp.
Author: Evan Yap.

## Question

Does the open-source TradingAgents framework (TauricResearch, Apache-2.0) pick stocks that beat SPY, using only
information available on the call date?

## Setup

- Shadow only. No orders are placed, previewed or cancelled. The wrapper imports no broker module; a test asserts it.
- Universe (frozen, 40 symbols, the first 40 EQUITY entries of `config/universe.yaml` with GOOG dropped as a duplicate of
  GOOGL): AAPL MSFT NVDA AMD AVGO QCOM TSM INTC MU ARM PLTR SMCI CRM ORCL ADBE NOW PANW CRWD SNOW AMZN TSLA GOOGL NFLX
  META DIS NKE SBUX TGT HD COST WMT JPM V MA GS MS PYPL COIN BA CAT.
- Cadence: a daily job on trading days calls the 2 symbols that have waited longest, about 10 a week. A symbol is due
  again only once more than 28 calendar days (20 trading days) have passed since its last call, so no two calls on the
  same symbol overlap and every call is independent. All 40 symbols cycle in about a month.
- Isolation: TradingAgents runs in its own environment (`shadow/tradingagents`) because it needs `cryptography>=42`, which
  conflicts with the Webull SDK on Python 3.11. It is called as a subprocess that returns the rating as JSON.
- Memory: TradingAgents keeps a memory log that later runs read. It is left on as the authors ship it, and pointed at
  `state/trading_agents/memory.md` so it never touches `~/.tradingagents`.
- Initial models (amended 2026-11-10, before any logged call): `claude-sonnet-5-5` for the deep tier, `claude-haiku-5-5`
  for the quick tier, one debate round and one risk round. The cost section below can still change these before the
  first logged call.
- Log: hash-chained `state/trading_agents/ledger.db`, the same tamper check as the other ledgers. Per call: date, symbol,
  the raw rating string, the mapped direction, stock and SPY price at call time, TradingAgents commit, model names,
  config, token usage and cost.
- Versions pinned at the first logged call (filled in by the wrapper, recorded in the first ledger row): TradingAgents git
  commit, `llm_provider`, `deep_think_llm`, `quick_think_llm`, `max_debate_rounds`, `temperature`.

## Scoring (fixed now)

- Mapping: Buy or Overweight = `up` (beats SPY). Sell or Underweight = `down` (trails SPY). Hold = logged, not scored.
  The rating names are confirmed from the source code before the first call; if they differ, the mapping is amended
  before any call is logged and the amendment is committed.
- Horizon: 20 trading days. A call is correct if the stock's return from the logged price beats SPY's return from the
  logged SPY price (`up`) or trails it (`down`).
- No probability is available, so Brier is not used.

## Pass bar (one test, no tuning)

The test passes only if both hold after at least 300 independent scored calls:

1. Hit rate above 50% with the lower end of the 95% binomial interval above 50%.
2. A paper portfolio that holds each `up` name for 20 trading days, equal weight, net of costs (10 bps per side on stocks,
   as in the other studies), beats SPY over the same days, with a block-bootstrap 95% interval for the active return that
   excludes zero.

## Futility stop (fixed now)

One early check at 100 independent scored calls. If the upper end of the 95% hit-rate interval is below 50%, the test
stops and is reported as a fail. Otherwise it continues to 300 with no further peeking. No other interim verdicts.

## Cost

Measured with one real run before any scheduling and recorded in the repo. If one run costs more than 1.50 USD, the
cheap tier switches to a smaller model and debate rounds drop to 1, and that setup is the one frozen here (the change is
committed before the first logged call). Nothing is scheduled until the measured cost is accepted.

## Rules

- No prompt, model, config, horizon, universe or threshold changes after the first logged call. A change restarts the
  count under a new version of this file.
- One test, so no trial-count correction is needed. Any second hypothesis counts against this one.
- Calls do not become trades. Even after a pass, orders would go through the existing verifier, sizing and risk limits,
  and live trading stays off until a separate decision is committed.
- A fail is published the same way as a pass.

## Known weaknesses

- The model's training data may overlap the sample. Forward-only logging reduces this but does not remove it for events
  the model already knew about.
- The universe is today's survivors and mostly large-cap tech, so a pass would not generalise to the whole market.
- Runs are non-deterministic; one call per symbol per window is what gets scored.
- Prices are last close or a delayed quote, not a fill.
