"""Run ONE TradingAgents analysis and print its rating as a JSON line prefixed with RESULT.

Usage: runner.py SYMBOL YYYY-MM-DD CONFIG_JSON. Shadow only: no broker is imported or called here.
"""
import copy
import json
import sys
import time

from langchain_core.callbacks import BaseCallbackHandler
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph


class Tokens(BaseCallbackHandler):
    def __init__(self) -> None:
        self.input = self.output = self.calls = 0

    def on_llm_end(self, response, **kwargs) -> None:  # type: ignore[no-untyped-def]
        for gens in response.generations:
            for g in gens:
                u = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.input += u.get("input_tokens", 0)
                self.output += u.get("output_tokens", 0)
                self.calls += 1


def main(symbol: str, date: str, cfg_json: str) -> None:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(json.loads(cfg_json))
    tok, t0 = Tokens(), time.time()
    _, rating = TradingAgentsGraph(config=cfg, callbacks=[tok]).propagate(symbol, date)
    print("RESULT " + json.dumps({"rating": str(rating), "input_tokens": tok.input, "output_tokens": tok.output,
                                  "llm_calls": tok.calls, "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
