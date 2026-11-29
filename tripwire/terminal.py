"""Trading-terminal state for the cockpit: candles, time & sales, and a manual paper account.

Everything is paper. Market orders walk the visible book (VWAP over the levels they take);
limit orders rest and fill when the opposite best trades through or touches their price, or
a print happens at their price. With risk limits ON, the TRIPWIRE guard caps the order size
and the position exactly as it caps the automated desk (CAUTION: half size; DISTRUST: half
size and half the position limit).
"""

from __future__ import annotations

import itertools
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np


class Candles:
    def __init__(self, bucket: int, keep: int = 240):
        self.bucket = bucket
        self.c = deque(maxlen=keep)           # [idx, o, h, l, c, vol, flag]
        self.n = 0

    def update(self, px: float, vol: float = 0.0, flag: int = 0):
        idx = self.n // self.bucket
        self.n += 1
        if not self.c or self.c[-1][0] != idx:
            self.c.append([idx, px, px, px, px, 0.0, 0])
        k = self.c[-1]
        k[2] = max(k[2], px); k[3] = min(k[3], px); k[4] = px
        k[5] += vol
        k[6] |= flag

    def payload(self, dec):
        return [[k[0], round(k[1], dec), round(k[2], dec), round(k[3], dec), round(k[4], dec), round(k[5], 4), k[6]]
                for k in self.c]


class TapeInfer:
    """Prints inferred from consecutive books when no trade feed exists (synthetic data):
    levels removed from the top of one side were traded; a shrink at an unchanged best is a
    trade with probability p (the rest are cancellations). Labelled 'inferred' on screen."""

    def __init__(self, p=0.35, seed=7):
        self.prev = None
        self.p = p
        self.rng = np.random.default_rng(seed)

    def step(self, bp, bs, ap, as_):
        out = []
        if self.prev is not None:
            pbp, pbs, pap, pas = self.prev
            for i in range(len(pap)):             # asks lifted
                if pap[i] < ap[0] - 1e-9:
                    out.append((float(pap[i]), float(pas[i]), +1))
            for i in range(len(pbp)):             # bids hit
                if pbp[i] > bp[0] + 1e-9:
                    out.append((float(pbp[i]), float(pbs[i]), -1))
            if abs(pap[0] - ap[0]) < 1e-9 and as_[0] < pas[0] and self.rng.random() < self.p:
                out.append((float(ap[0]), float(pas[0] - as_[0]), +1))
            if abs(pbp[0] - bp[0]) < 1e-9 and bs[0] < pbs[0] and self.rng.random() < self.p:
                out.append((float(bp[0]), float(pbs[0] - bs[0]), -1))
        self.prev = (np.array(bp), np.array(bs), np.array(ap), np.array(as_))
        return out


class PaperAccount:
    def __init__(self, max_pos: float, lot: float):
        self.max_pos = max_pos
        self.lot = lot
        self.pos = 0.0
        self.cash = 0.0
        self.avg = 0.0
        self.realized = 0.0
        self.orders: List[Dict] = []
        self.fills = deque(maxlen=200)
        self.ids = itertools.count(1)
        self.rejects = deque(maxlen=20)
        self.risk_on = True

    # ------------------------------------------------------------------ limits
    def _caps(self, guard_state):
        size_cap, pos_cap = 10 * self.lot, self.max_pos
        if self.risk_on and guard_state in ("CAUTION", "DISTRUST", "RESTORE"):
            size_cap *= 0.5
            if guard_state == "DISTRUST":
                pos_cap *= 0.5
        return size_cap, pos_cap

    def _room(self, side, pos_cap):
        return max(0.0, pos_cap - side * self.pos)

    # ------------------------------------------------------------------ orders
    def submit(self, side: int, qty: float, kind: str, price: Optional[float], book, guard_state: str, clock: str):
        qty = float(qty)
        if qty <= 0:
            return self._reject("quantity must be positive")
        size_cap, pos_cap = self._caps(guard_state)
        if qty > size_cap + 1e-12:
            return self._reject(f"size {qty:g} above the {'guard-reduced ' if size_cap < 10 * self.lot else ''}cap {size_cap:g}")
        if qty > self._room(side, pos_cap) + 1e-12:
            return self._reject(f"position limit {pos_cap:g}{' (halved: DISTRUST)' if pos_cap < self.max_pos else ''}")
        if book is None:
            return self._reject("no order book on this source")
        bp, bs, ap, as_ = book
        o = {"id": next(self.ids), "side": side, "qty": qty, "left": qty, "kind": kind, "px": price, "t": clock}
        # marketable part walks the book
        lv_p, lv_s = (ap, as_) if side > 0 else (bp, bs)
        for p, s in zip(lv_p, lv_s):
            if o["left"] <= 1e-12:
                break
            if kind == "limit" and price is not None and (p > price + 1e-9 if side > 0 else p < price - 1e-9):
                break
            q = min(o["left"], float(s))
            if q > 0:
                self._fill(side, q, float(p), clock, "taker", o["id"])
                o["left"] -= q
        if o["left"] > 1e-12:
            if kind == "market":
                return {"ok": True, "msg": f"partially filled; {o['left']:g} unfilled (book too thin)"}
            self.orders.append(o)
            return {"ok": True, "msg": f"limit #{o['id']} working: {o['left']:g} @ {price:g}"}
        return {"ok": True, "msg": f"#{o['id']} filled"}

    def cancel(self, oid=None):
        n = len(self.orders)
        self.orders = [o for o in self.orders if oid is not None and o["id"] != oid]
        return {"ok": True, "msg": f"cancelled {n - len(self.orders)} order(s)"}

    def flatten(self, book, clock):
        self.cancel()
        if abs(self.pos) < 1e-12 or book is None:
            return {"ok": True, "msg": "flat"}
        side = -1 if self.pos > 0 else +1
        bp, bs, ap, as_ = book
        left = abs(self.pos)
        for p, s in zip(ap if side > 0 else bp, as_ if side > 0 else bs):
            q = min(left, float(s))
            if q > 0:
                self._fill(side, q, float(p), clock, "taker", 0)
                left -= q
            if left <= 1e-12:
                break
        return {"ok": True, "msg": "flattened" if left <= 1e-12 else f"{left:g} left (book too thin)"}

    def _reject(self, why):
        self.rejects.append(why)
        return {"ok": False, "msg": "REJECTED: " + why}

    def _fill(self, side, q, p, clock, liq, oid):
        # average price / realized P&L bookkeeping
        if self.pos == 0 or np.sign(self.pos) == side:
            new = self.pos + side * q
            self.avg = (self.avg * abs(self.pos) + p * q) / abs(new)
            self.pos = new
        else:
            close = min(q, abs(self.pos))
            self.realized += close * (p - self.avg) * np.sign(self.pos)
            self.pos += side * q
            if abs(self.pos) < 1e-12:
                self.pos, self.avg = 0.0, 0.0
            elif np.sign(self.pos) == side:            # flipped through zero
                self.avg = p
        self.cash -= side * q * p
        self.fills.appendleft({"t": clock, "side": side, "qty": round(q, 8), "px": p, "liq": liq, "id": oid})

    def on_market(self, book, prints, clock):
        """Resting limit orders: fill on touch/trade-through by the opposite best, or on a print at our price."""
        if not self.orders or book is None:
            return
        bp, _, ap, _ = book
        keep = []
        for o in self.orders:
            hit = (o["side"] > 0 and (ap[0] <= o["px"] + 1e-9 or any(s < 0 and p <= o["px"] + 1e-9 for p, _, s in prints))) or \
                  (o["side"] < 0 and (bp[0] >= o["px"] - 1e-9 or any(s > 0 and p >= o["px"] - 1e-9 for p, _, s in prints)))
            if hit:
                self._fill(o["side"], o["left"], float(o["px"]), clock, "maker", o["id"])
            else:
                keep.append(o)
        self.orders = keep

    def snapshot(self, mid, dec, guard_state):
        upnl = (mid - self.avg) * self.pos if self.pos else 0.0
        size_cap, pos_cap = self._caps(guard_state)
        return {"pos": round(self.pos, 8), "avg": round(self.avg, dec + 2), "upnl": round(upnl, 2), "rpnl": round(self.realized, 2),
                "total": round(self.realized + upnl, 2), "orders": [dict(o, px=None if o["px"] is None else round(o["px"], dec)) for o in self.orders],
                "fills": list(self.fills)[:30], "risk_on": self.risk_on, "size_cap": size_cap, "pos_cap": pos_cap,
                "lot": self.lot, "rejects": list(self.rejects)[-3:]}


def wall_clock():
    return time.strftime("%H:%M:%S")
