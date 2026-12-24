"""A live order book that grows while a venue adapter feeds it.

LiveOrderbook has the interface of ArrayOrderbook (market/book.py), so the
environment, the match engine and the features run on it unchanged: sample k is
the book at start + k * interval. LiveFeed fills it from a MarketDataSource
(venues/): it keeps the latest book and takes a sample every interval.

Samples are only appended, so an index stays valid for the whole session. A
sample is invalid when the feed was stale (no update for max_staleness_s) or
the book was crossed; sessions only start episodes on valid history.
"""

import asyncio
import threading
import time
from collections import OrderedDict

import numpy as np

from ctc_app.market.book import ArrayOrderbook

_FIELDS = ("ts", "bid_px", "bid_sz", "ask_px", "ask_sz", "valid")


class LiveOrderbook(ArrayOrderbook):
    def __init__(self, venue, symbol, interval_ms=1000, depth=50, capacity=4096):
        # Not calling ArrayOrderbook.__init__: nothing is read from disk.
        self.venue, self.symbol, self.depth = venue, symbol, depth
        self.meta = {"venue": venue, "symbol": symbol, "interval_ms": interval_ms, "depth": depth, "events": 0}
        self.interval_s = interval_ms / 1000.0
        self.cache_dir = None
        self.n = 0
        self.lock = threading.RLock()
        self._alloc(capacity)
        self.trade_ts = np.empty(0, dtype=np.int64)
        self.trade_px = np.empty(0)
        self.trade_qty = np.empty(0)
        self.trade_buy = np.empty(0, dtype=bool)
        self._trade_rows = []
        self._state_cache = OrderedDict()
        self._starts = {}

    def _alloc(self, capacity):
        self.ts = np.zeros(capacity, dtype=np.int64)
        self.bid_px = np.full((capacity, self.depth), np.nan)
        self.ask_px = np.full((capacity, self.depth), np.nan)
        self.bid_sz = np.zeros((capacity, self.depth), dtype=np.float32)
        self.ask_sz = np.zeros((capacity, self.depth), dtype=np.float32)
        self.valid = np.zeros(capacity, dtype=bool)

    def _grow(self):
        old = {name: getattr(self, name) for name in _FIELDS}
        self._alloc(2 * len(self.ts))
        for name, arr in old.items():
            getattr(self, name)[: len(arr)] = arr

    def append(self, ts_us, bids, asks, valid=True):
        """Adds a sample: bids/asks are [(price, size)], best first."""
        with self.lock:
            if self.n == len(self.ts):
                self._grow()
            k = self.n
            nb, na = min(len(bids), self.depth), min(len(asks), self.depth)
            self.ts[k] = ts_us
            self.bid_px[k, :], self.ask_px[k, :] = np.nan, np.nan
            self.bid_sz[k, :], self.ask_sz[k, :] = 0, 0
            if nb:
                self.bid_px[k, :nb], self.bid_sz[k, :nb] = zip(*bids[:nb])
            if na:
                self.ask_px[k, :na], self.ask_sz[k, :na] = zip(*asks[:na])
            self.valid[k] = bool(valid and nb and na and bids[0][0] < asks[0][0])
            self.n = k + 1  # last: readers only look at [:n]
            return k

    def add_trades(self, trades):
        """trades: [(ts_us, price, amount, is_buy)]"""
        with self.lock:
            self._trade_rows.extend(trades)
            rows = self._trade_rows[-20000:]
            self._trade_rows = rows
            ts, px, qty, buy = zip(*rows)
            self.trade_ts = np.array(ts, dtype=np.int64)
            self.trade_px, self.trade_qty = np.array(px), np.array(qty)
            self.trade_buy = np.array(buy, dtype=bool)

    def getIndexAtTime(self, ts):
        with self.lock:
            return max(0, int(np.searchsorted(self.ts[: self.n], int(round(ts * 1e6)), side="right")) - 1)

    def last_time(self):
        """Unix time (s) of the newest sample, or None."""
        return self.ts[self.n - 1] / 1e6 if self.n else None

    def recent_valid(self, count):
        """Whether the newest `count` samples exist and are valid."""
        with self.lock:
            return self.n >= count and bool(self.valid[self.n - count : self.n].all())

    def view(self, levels=20, history=300):
        """What the UI shows: the newest book and the mid price of the last
        `history` samples (None before the first sample)."""
        with self.lock:
            if not self.n:
                return None
            k = self.n - 1
            lo = max(0, self.n - history)
            mid = (self.bid_px[lo : self.n, 0] + self.ask_px[lo : self.n, 0]) / 2
            return {
                "index": k, "ts": self.ts[k] / 1e6, "valid": bool(self.valid[k]),
                "bids": list(zip(self.bid_px[k, :levels].tolist(), self.bid_sz[k, :levels].tolist())),
                "asks": list(zip(self.ask_px[k, :levels].tolist(), self.ask_sz[k, :levels].tolist())),
                "mid_ts": self.ts[lo : self.n] / 1e6, "mid": mid,
            }


class LiveFeed:
    """Feeds a LiveOrderbook from a MarketDataSource until stop() is called."""

    def __init__(self, source, book, max_staleness_s=5.0, log=print, fetch_depth=None):
        self.source, self.book, self.max_staleness_s, self.log = source, book, max_staleness_s, log
        self.fetch_depth = fetch_depth or book.depth  # what the venue offers may be deeper than the book keeps
        self.latest = None  # newest BookState
        self.updates = 0
        self.errors = []
        self.stop_event = None
        self._thread = None

    async def _book_loop(self):
        backoff = 1.0
        while not self.stop_event.is_set():
            try:
                self.latest = await asyncio.wait_for(self.source.watch_book(self.book.symbol, self.fetch_depth), 30)
                self.updates += 1
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.errors = (self.errors + [str(e)[:200]])[-20:]
                self.log("book stream error (%s); retrying" % e)
                await self._sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def _trade_loop(self):
        backoff = 1.0
        while not self.stop_event.is_set():
            try:
                trades = await asyncio.wait_for(self.source.watch_trades(self.book.symbol), 300)
                backoff = 1.0
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.log("trade stream error (%s); retrying" % e)
                await self._sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            if trades:
                self.book.add_trades([(t.timestamp_us or t.local_timestamp_us, t.price, t.amount, t.is_buy) for t in trades])

    async def _sample_loop(self):
        step = self.book.interval_s
        tick = (int(time.time() / step) + 1) * step  # on the interval grid
        while not self.stop_event.is_set():
            await self._sleep(max(0.0, tick - time.time()))
            state = self.latest
            now = time.time()
            fresh = state is not None and now - state.local_timestamp_us / 1e6 <= self.max_staleness_s
            if state is not None:
                self.book.append(int(tick * 1e6), state.bids, state.asks, valid=fresh)
            tick += step
            if tick < time.time():  # the loop fell behind: skip, do not burst
                tick = (int(time.time() / step) + 1) * step

    async def _sleep(self, seconds):
        try:
            await asyncio.wait_for(self.stop_event.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    async def run(self):
        self.stop_event = self.stop_event or asyncio.Event()
        tasks = [asyncio.create_task(c) for c in (self._book_loop(), self._trade_loop(), self._sample_loop())]
        try:
            await self.stop_event.wait()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.source.close()

    # Running in the background (the app) -------------------------------------

    def start(self):
        ready = threading.Event()

        def target():
            loop = asyncio.new_event_loop()
            self._loop = loop
            self.stop_event = asyncio.Event()
            ready.set()
            loop.run_until_complete(self.run())
            loop.close()

        self._thread = threading.Thread(target=target, name="live-feed", daemon=True)
        self._thread.start()
        ready.wait()

    def stop(self, timeout=10):
        if self._thread and self._thread.is_alive():
            self._loop.call_soon_threadsafe(self.stop_event.set)
            self._thread.join(timeout)
