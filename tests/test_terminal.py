"""Trading terminal: paper account accounting, guard-enforced limits, tape inference, session wiring."""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from tripwire.terminal import Candles, PaperAccount, TapeInfer  # noqa: E402

BOOK = (np.array([10.00, 9.99, 9.98]), np.array([100., 200., 300.]),
        np.array([10.01, 10.02, 10.03]), np.array([150., 250., 350.]))


def test_market_order_walks_the_book_and_pnl_adds_up():
    a = PaperAccount(max_pos=2000, lot=100)
    r = a.submit(+1, 300, "market", None, BOOK, "TRUST", "t")
    assert r["ok"] and a.pos == 300
    assert a.avg == pytest.approx((150 * 10.01 + 150 * 10.02) / 300)
    a.submit(-1, 300, "market", None, BOOK, "TRUST", "t")      # sell into the bids
    assert a.pos == 0
    assert a.realized == pytest.approx(100 * 10.00 + 200 * 9.99 - (150 * 10.01 + 150 * 10.02))
    assert a.cash == pytest.approx(a.realized)


def test_limit_order_rests_then_fills_when_market_trades_through():
    a = PaperAccount(max_pos=2000, lot=100)
    r = a.submit(+1, 100, "limit", 9.99, BOOK, "TRUST", "t")
    assert "working" in r["msg"] and a.pos == 0
    a.on_market(BOOK, [(9.99, 50.0, -1)], "t2")                 # a sell print at our price
    assert a.pos == 100 and not a.orders and a.fills[0]["liq"] == "maker"


def test_guard_halves_size_and_position_limits():
    a = PaperAccount(max_pos=1000, lot=100)
    assert not a.submit(+1, 600, "market", None, BOOK, "DISTRUST", "t")["ok"]     # size cap 500
    assert a.submit(+1, 500, "market", None, BOOK, "DISTRUST", "t")["ok"]
    assert not a.submit(+1, 100, "market", None, BOOK, "DISTRUST", "t")["ok"]     # position cap 500
    a.risk_on = False
    assert a.submit(+1, 100, "market", None, BOOK, "DISTRUST", "t")["ok"]


def test_tape_inference_and_candles():
    t = TapeInfer(p=1.0)
    t.step(*BOOK)
    bp, bs, ap, as_ = BOOK
    prints = t.step(bp, bs, ap[1:].tolist() + [10.04], as_[1:].tolist() + [400.])   # best ask lifted
    assert (10.01, 150.0, +1) in prints
    c = Candles(bucket=2)
    for px in (1, 3, 2, 5, 4):
        c.update(px, 1.0)
    assert c.payload(2)[:2] == [[0, 1, 3, 1, 3, 2.0, 0], [1, 2, 5, 2, 5, 2.0, 0]]


def test_session_terminal_frame_and_orders():
    import cockpit
    s = cockpit.Session("synthetic", seed=2)
    rows = None
    for _ in range(22):
        rows = s.advance(1000)
    fr = s.frame(rows)
    t = fr["term"]
    assert t["candles"] and t["tape"] and t["bid"] < t["ask"]
    assert s.order({"action": "order", "side": "buy", "qty": 100, "kind": "market"})["ok"]
    assert s.order({"action": "order", "side": "sell", "qty": 100, "kind": "limit", "price": t["ask"] + 1})["ok"]
    a = s.frame(s.advance(100))["term"]["acct"]
    assert a["pos"] == 100 and len(a["orders"]) == 1
    assert s.order({"action": "flatten"})["ok"]
    json.dumps(s.frame(s.advance(10)))
