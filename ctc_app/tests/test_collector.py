"""Tests of the live collector with a fake venue adapter (no network)."""

import asyncio
import os
from datetime import datetime, timezone

import numpy as np
import pyarrow.parquet as pq
import pytest

from ctc_app.market import replay, storage
from ctc_app.market.collector import BookDiffer, Collector
from ctc_app.venues.base import BookState, Instrument, MarketDataSource, Trade

S = 1_000_000
T0 = int(datetime(2026, 1, 1, 10, tzinfo=timezone.utc).timestamp()) * S


def book(t_s, bids, asks):
    return BookState("fake", "X/USD", None, T0 + int(t_s * S), bids, asks)


class FakeSource(MarketDataSource):
    """Replays scripted book states and trades as a venue would."""

    venue = "fake"

    def __init__(self, states, trades, fail_after=None):
        self.states, self.trades, self.fail_after = list(states), list(trades), fail_after
        self.calls = 0

    async def instrument(self, symbol):
        return Instrument("fake", symbol, 0.5)

    def depths(self):
        return (3,)

    async def watch_book(self, symbol, depth):
        self.calls += 1
        if self.fail_after is not None and self.calls == self.fail_after:
            raise ConnectionError("simulated disconnect")
        if not self.states:
            await asyncio.sleep(3600)
        return self.states.pop(0)

    async def watch_trades(self, symbol):
        if not self.trades:
            await asyncio.sleep(3600)
        return [self.trades.pop(0)]

    async def close(self):
        pass


def test_book_differ():
    d = BookDiffer()
    snap = d.snapshot(book(0, [(100, 1), (99, 2)], [(101, 1)]))
    assert sorted(snap) == sorted([(True, True, 100, 1), (True, True, 99, 2), (True, False, 101, 1)])
    rows = d.diff(book(1, [(100, 3), (98, 1)], [(101, 1)]))
    assert sorted(rows) == sorted([(False, True, 100, 3), (False, True, 98, 1), (False, True, 99, 0.0)])
    assert d.diff(book(2, [(100, 3), (98, 1)], [(101, 1)])) == []  # nothing changed


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", str(tmp_path))
    return tmp_path


def run_collector(source, **kw):
    c = Collector(source, "X/USD", depth=3, flush_s=0.05, snapshot_s=3600, log=lambda m: None, **kw)
    asyncio.run(c.run(duration_s=2.0))  # > the 1 s reconnect backoff
    return c


def test_collected_data_replays_to_the_same_books(root):
    states = [
        book(0.0, [(100, 1), (99, 2), (98, 3)], [(101, 1), (102, 2), (103, 3)]),
        book(1.2, [(100, 5), (99, 2), (98, 3)], [(101, 1), (102, 2), (103, 3)]),      # size change
        book(2.4, [(100.5, 1), (100, 5), (99, 2)], [(101, 1), (102, 2), (103, 3)]),   # new best bid, 98 leaves the top 3
        book(3.1, [(100.5, 1), (100, 5), (99, 2)], [(102, 2), (103, 3), (104, 1)]),   # best ask removed
        book(4.7, [(100.5, 2), (100, 5), (99, 2)], [(102, 2), (103, 3), (104, 1)]),   # after a disconnect
    ]
    trades = [Trade("fake", "X/USD", "t1", None, T0 + 1_500_000, True, 101.0, 0.3),
              Trade("fake", "X/USD", "t2", None, T0 + 3_300_000, False, 100.5, 0.2)]
    c = run_collector(FakeSource(states, trades, fail_after=5))
    assert c.status["book_updates"] == 5 and c.status["trades"] == 2 and c.status["reconnects"] == 1
    assert os.path.exists(os.path.join(c.folder, "status.json")) and not os.path.exists(os.path.join(c.folder, "collector.json"))
    files = storage.hour_files("fake", "X/USD", "book")
    assert files and all(os.path.basename(f).startswith("10_") for f in files)
    snapshot_rows = sum(int(pq.read_table(f)["is_snapshot"].to_numpy().sum()) for f in files)
    assert snapshot_rows == 12  # the start and after the reconnect, 6 levels each

    out = replay.build("fake", "X/USD", T0, T0 + 6 * S, interval_ms=1000, depth=3, max_staleness_s=30)
    bid_px, ask_px = np.load(out + "/bid_px.npy"), np.load(out + "/ask_px.npy")
    bid_sz, valid = np.load(out + "/bid_sz.npy"), np.load(out + "/valid.npy")
    expected = {0: states[0], 1: states[0], 2: states[1], 3: states[2], 4: states[3], 5: states[4]}
    for k, st in expected.items():
        assert bid_px[k].tolist() == [p for p, _ in st.bids], k
        assert ask_px[k].tolist() == [p for p, _ in st.asks], k
        assert bid_sz[k].tolist() == [a for _, a in st.bids], k
    assert valid.all()
    tr = np.load(out + "/trades.npz")
    assert tr["price"].tolist() == [101.0, 100.5] and tr["is_buy"].tolist() == [True, False]
