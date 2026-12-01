"""Order book over a resampled replay cache (see replay.py).

Implements the parts of ctc_executioner.orderbook.Orderbook that the
environment, the match engine, the features and the app use, backed by
memory-mapped arrays, so weeks of data need little RAM. States are built on
demand from the arrays.
"""

import json
import os
import random
from collections import OrderedDict
from datetime import datetime

import numpy as np

from ctc_executioner.orderbook import OrderbookEntry, OrderbookState


class _States:
    """Read-only sequence of OrderbookState, built on access."""

    def __init__(self, book):
        self._book = book

    def __len__(self):
        return self._book.n

    def __getitem__(self, i):
        return self._book.getState(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._book.getState(i)

    def __bool__(self):
        return self._book.n > 0


class ArrayOrderbook:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "meta.json")) as f:
            self.meta = json.load(f)
        load = lambda name: np.load(os.path.join(cache_dir, name + ".npy"), mmap_mode="r")
        self.ts = load("ts")
        self.bid_px, self.bid_sz = load("bid_px"), load("bid_sz")
        self.ask_px, self.ask_sz = load("ask_px"), load("ask_sz")
        self.valid = np.load(os.path.join(cache_dir, "valid.npy"))
        self.n = len(self.ts)
        self.interval_s = self.meta["interval_ms"] / 1000.0
        tr = np.load(os.path.join(cache_dir, "trades.npz"))
        self.trade_ts, self.trade_px, self.trade_qty, self.trade_buy = tr["ts"], tr["price"], tr["amount"], tr["is_buy"]
        self._state_cache = OrderedDict()
        self._starts = {}

    # Orderbook interface ------------------------------------------------------

    @property
    def trades(self):
        return self.trade_ts  # only its length is used outside this class

    def getStates(self):
        return _States(self)

    def getState(self, index):
        if index < 0:
            index += self.n
        if not 0 <= index < self.n:
            raise Exception("Index out of orderbook state.")
        state = self._state_cache.get(index)
        if state is not None:
            self._state_cache.move_to_end(index)
            return state
        bid_px, bid_sz = self.bid_px[index], self.bid_sz[index]
        ask_px, ask_sz = self.ask_px[index], self.ask_sz[index]
        nb = int(np.count_nonzero(~np.isnan(bid_px)))
        na = int(np.count_nonzero(~np.isnan(ask_px)))
        state = OrderbookState(
            tradePrice=float(ask_px[0]) if na else float("nan"),
            timestamp=datetime.fromtimestamp(self.ts[index] / 1e6),
        )
        state.addBuyers([OrderbookEntry(float(p), float(q)) for p, q in zip(bid_px[:nb], bid_sz[:nb])])
        state.addSellers([OrderbookEntry(float(p), float(q)) for p, q in zip(ask_px[:na], ask_sz[:na])])
        self._state_cache[index] = state
        if len(self._state_cache) > 4096:
            self._state_cache.popitem(last=False)
        return state

    def getIndexAtTime(self, ts):
        """Index of the last sample at or before unix time ts (seconds)."""
        return max(0, int(np.searchsorted(self.ts, int(round(ts * 1e6)), side="right")) - 1)

    def episodeStarts(self, horizon, lookback):
        """Sample indices where an episode can start: the lookback window and
        the whole horizon (plus one sample) are valid data."""
        key = (horizon, lookback)
        if key not in self._starts:
            ahead = int(np.ceil(horizon / self.interval_s)) + 1
            ok = np.concatenate([[0], np.cumsum(self.valid.astype(np.int64))])
            i = np.arange(lookback, self.n - ahead)
            # valid[i - lookback .. i + ahead] all True
            window = ok[i + ahead + 1] - ok[i - lookback]
            self._starts[key] = i[window == lookback + ahead + 1]
        return self._starts[key]

    def getRandomState(self, runtime, min_head=10):
        starts = self.episodeStarts(runtime, min_head)
        if len(starts) == 0:
            raise ValueError("No valid episode start in this data for the horizon and lookback.")
        index = int(starts[random.randrange(len(starts))])
        return self.getState(index), index

    def getBidAskFeatures(self, state_index, lookback, qty=None, price=True, size=True, normalize=True, levels=20,
                          price_unit="ratio"):
        """Same layout as Orderbook.getBidAskFeatures: (2 * lookback, levels,
        count(features)), oldest state first, bids then asks per state,
        missing levels zero."""
        assert state_index >= lookback
        lo = state_index - lookback + 1
        rows = slice(lo, state_index + 1)
        bid_px = np.array(self.bid_px[rows, :levels], dtype=np.float64)
        ask_px = np.array(self.ask_px[rows, :levels], dtype=np.float64)
        bid_sz = np.array(self.bid_sz[rows, :levels], dtype=np.float64)
        ask_sz = np.array(self.ask_sz[rows, :levels], dtype=np.float64)
        if normalize:
            assert qty is not None
            best_ask = ask_px[:, :1]
            bid_px, ask_px = bid_px / best_ask, ask_px / best_ask
            if price_unit == "bps":  # distance from the best ask in bps
                bid_px, ask_px = (bid_px - 1.0) * 1e4, (ask_px - 1.0) * 1e4
            bid_sz, ask_sz = bid_sz / qty, ask_sz / qty
        bids = np.stack([bid_px, bid_sz], axis=-1)
        asks = np.stack([ask_px, ask_sz], axis=-1)
        out = np.empty((2 * lookback, levels, 2))
        out[0::2], out[1::2] = bids, asks
        out = np.nan_to_num(out, nan=0.0)
        if price and size:
            return out
        return out[..., [0]] if price else out[..., [1]]

    def getHistTradesFeature(self, ts, lookback=20, normalize=True, norm_price=None, norm_size=None):
        end = int(np.searchsorted(self.trade_ts, int(ts * 1e6), side="right"))
        sel = slice(max(0, end - lookback), end)
        arr = np.column_stack((self.trade_px[sel], self.trade_qty[sel], (~self.trade_buy[sel]).astype(float)))[::-1]
        if normalize:
            arr = np.column_stack((arr[:, 0] / norm_price, arr[:, 1] / norm_size, arr[:, 2]))
        return arr

    def summary(self):
        m = self.meta
        print("%s %s: %d samples at %.3f s, %d valid (%.1f%%), %s events replayed"
              % (m["venue"], m["symbol"], self.n, self.interval_s, int(self.valid.sum()),
                 100 * self.valid.mean(), "{:,}".format(m["events"])))
