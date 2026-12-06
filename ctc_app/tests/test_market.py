"""Tests of the market data storage and the streaming replay."""

import os
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ctc_app.market import replay, storage

S = 1_000_000  # µs per second
T0 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()) * S


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", str(tmp_path))
    return tmp_path


def write_book(events, venue="test", symbol="X/USD"):
    """events: [(seconds, is_snapshot, is_bid, price, amount)], may span hours."""
    by_hour = {}
    for e in events:
        by_hour.setdefault(int(T0 + e[0] * S) // (3600 * S), []).append(e)
    for hour, rows in by_hour.items():
        path = storage.hour_path(venue, symbol, "book", hour * 3600 * S)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        t = [int(T0 + r[0] * S) for r in rows]
        pq.write_table(pa.table({
            "timestamp": t, "local_timestamp": t,
            "is_snapshot": [r[1] for r in rows], "is_bid": [r[2] for r in rows],
            "price": [float(r[3]) for r in rows], "amount": [float(r[4]) for r in rows],
        }, schema=storage.BOOK_SCHEMA), path)


def load(out):
    return {name: np.load(os.path.join(out, name + ".npy")) for name in ("ts", "bid_px", "bid_sz", "ask_px", "ask_sz", "valid")}


def test_replay_snapshots_updates_gaps_and_crossed_books(root):
    write_book([
        # Snapshot at t=0.5 s
        (0.5, True, True, 100, 1), (0.5, True, True, 99, 2), (0.5, True, False, 101, 3), (0.5, True, False, 102, 4),
        # Updates
        (1.0, False, True, 100, 5),     # exactly at sample t=1: included in sample 1
        (1.5, False, False, 101, 0),    # remove best ask
        (2.2, False, True, 98, 7),
        # Reconnect at t=3.5: new snapshot replaces the whole book
        (3.5, True, True, 90, 1), (3.5, True, False, 95, 1),
        # Crossed book at t=4.5 (bid above ask)
        (4.5, False, True, 96, 1),
        (5.5, False, True, 96, 0),      # uncrossed again
        # Then silence until t=50: samples older than 30 s are stale
        (50.0, False, True, 91, 2),
    ])
    out = replay.build("test", "X/USD", T0, T0 + 52 * S, interval_ms=1000, depth=3, max_staleness_s=30)
    a = load(out)
    assert a["ts"][0] == T0 and len(a["ts"]) == 52
    # t=0: nothing yet
    assert not a["valid"][0] and np.isnan(a["bid_px"][0, 0])
    # t=1: snapshot + update at exactly 1.0
    assert a["bid_px"][1].tolist()[:2] == [100, 99] and a["bid_sz"][1].tolist()[:2] == [5, 2]
    assert a["ask_px"][1].tolist()[:2] == [101, 102] and a["valid"][1]
    # t=2: best ask removed
    assert a["ask_px"][2, 0] == 102 and np.isnan(a["ask_px"][2, 1])
    # t=3: new bid level, sorted below the others
    assert a["bid_px"][3].tolist() == [100, 99, 98]
    # t=4: book replaced by the reconnect snapshot
    assert a["bid_px"][4, 0] == 90 and np.isnan(a["bid_px"][4, 1]) and a["ask_px"][4, 0] == 95
    # t=5: crossed -> invalid; t=6: fine again
    assert not a["valid"][5] and a["valid"][6]
    # last event at 5.5 s: samples up to 35.5 s are valid, later ones stale
    assert a["valid"][35] and not a["valid"][36] and not a["valid"][49]
    # t=50: event at exactly 50 s revives the feed
    assert a["valid"][50] and a["bid_px"][50, 0] == 91


def test_replay_spans_hour_files_and_reuses_cache(root):
    write_book([(3599.5, True, True, 10, 1), (3599.5, True, False, 11, 1), (3600.5, False, True, 10.5, 2)])
    out = replay.build("test", "X/USD", T0 + 3598 * S, T0 + 3602 * S, interval_ms=500, depth=2)
    a = load(out)
    assert len(a["ts"]) == 8
    assert a["bid_px"][3, 0] == 10 and a["bid_px"][6, 0] == 10.5  # 3599.5 s and 3601.0 s
    mtime = os.path.getmtime(os.path.join(out, "meta.json"))
    assert replay.build("test", "X/USD", T0 + 3598 * S, T0 + 3602 * S, interval_ms=500, depth=2) == out
    assert os.path.getmtime(os.path.join(out, "meta.json")) == mtime


@pytest.mark.skipif(not storage.hour_files("bitfinex", "BTC/USD", "book"), reason="no imported Bitfinex data")
def test_replay_matches_naive_reconstruction_on_real_data():
    """Spot check against an independent, naive rebuild of the book."""
    day = sorted(os.listdir(os.path.join(storage.symbol_dir("bitfinex", "BTC/USD"), "book")))[0]
    start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * S + 3600 * S
    end = start + 600 * S
    out = replay.build("bitfinex", "BTC/USD", start, end, interval_ms=1000, depth=20)
    a = load(out)
    files = [f for f in storage.hour_files("bitfinex", "BTC/USD", "book") if os.path.basename(os.path.dirname(f)) == day]
    table = pa.concat_tables([pq.read_table(f) for f in files[:2]]).to_pandas()
    for k in (0, 1, 137, 599):
        t = a["ts"][k]
        book = {True: {}, False: {}}
        in_snap = False
        for r in table[table.local_timestamp <= t].itertuples():
            if r.is_snapshot and not in_snap:
                book = {True: {}, False: {}}
            in_snap = r.is_snapshot
            if r.amount == 0:
                book[r.is_bid].pop(r.price, None)
            else:
                book[r.is_bid][r.price] = r.amount
        bids = sorted(book[True].items(), reverse=True)[:20]
        asks = sorted(book[False].items())[:20]
        assert a["bid_px"][k, : len(bids)].tolist() == [p for p, _ in bids]
        assert a["bid_sz"][k, : len(bids)].tolist() == pytest.approx([q for _, q in bids], rel=1e-6)
        assert a["ask_px"][k, : len(asks)].tolist() == [p for p, _ in asks]
        assert a["ask_sz"][k, : len(asks)].tolist() == pytest.approx([q for _, q in asks], rel=1e-6)


def test_replay_starting_after_the_snapshot_warms_up(root):
    # Snapshot in hour 0, updates in hours 1 and 2; replay only hour 2.
    write_book([
        (10, True, True, 100, 1), (10, True, False, 101, 1),
        (3700, False, True, 99, 3),
        (7205, False, False, 102, 4),
    ])
    out = replay.build("test", "X/USD", T0 + 7200 * S, T0 + 7210 * S, interval_ms=1000, depth=3, max_staleness_s=3600)
    a = load(out)
    assert a["bid_px"][0, :2].tolist() == [100, 99] and np.isnan(a["bid_px"][0, 2]) and a["ask_px"][0, 0] == 101
    assert a["valid"][0]
    assert a["ask_px"][9].tolist()[:2] == [101, 102]


def test_array_book_features_match_the_original_orderbook(root):
    """Observations from the array book equal those of the original
    Orderbook for the same book states."""
    from ctc_app.market.book import ArrayOrderbook
    from ctc_executioner.orderbook import Orderbook

    rng = np.random.default_rng(0)
    events = [(0.5, True, True, 100.0 - i, 1.0 + i) for i in range(12)] + [(0.5, True, False, 101.0 + i, 2.0) for i in range(12)]
    for k in range(1, 60):
        bid = bool(rng.integers(2))
        price = float(np.round(rng.uniform(88, 100.9) if bid else rng.uniform(101, 113), 1))
        events.append((k + 0.3, False, bid, price, float(rng.integers(0, 4))))
    write_book(events)
    out = replay.build("test", "X/USD", T0, T0 + 60 * S, interval_ms=1000, depth=8)
    book = ArrayOrderbook(out)
    old = Orderbook()
    old.dictBook = {
        i: {"bids": {float(p): float(q) for p, q in zip(book.bid_px[i], book.bid_sz[i]) if not np.isnan(p)},
            "asks": {float(p): float(q) for p, q in zip(book.ask_px[i], book.ask_sz[i]) if not np.isnan(p)}}
        for i in range(book.n)
    }
    checked = 0
    for i in range(10, book.n):
        if not book.valid[i - 9 : i + 1].all():
            continue
        for levels in (3, 8):
            for norm in (True, False):
                for unit in ("ratio", "bps"):
                    a = book.getBidAskFeatures(i, 10, qty=1.5, normalize=norm, levels=levels, price_unit=unit)
                    b = old.getBidAskFeatures(i, 10, qty=1.5, normalize=norm, levels=levels, price_unit=unit)
                    assert a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=1e-9)
                    checked += 1
    # bps: best ask at 0, every bid below it.
    f = book.getBidAskFeatures(30, 10, qty=1.0, normalize=True, levels=3, price_unit="bps")
    assert f[-1, 0, 0] == 0.0 and f[-2, 0, 0] < 0.0
    assert checked > 50
    # States expose the same best prices.
    st = book.getState(20)
    assert st.getBestBid() == book.bid_px[20, 0] and st.getBestAsk() == book.ask_px[20, 0]
    # Episode starts only where the whole window is valid.
    for s in book.episodeStarts(horizon=5, lookback=4):
        assert book.valid[s - 4 : s + 7].all()


def test_synthetic_markets(root):
    import math

    from ctc_app.core.config import RunConfig
    from ctc_app.core.datasets import load_book, parse_synthetic_key
    from ctc_app.market import synthetic

    d = RunConfig().data
    d.source, d.syn_trend, d.syn_amplitude, d.syn_period, d.syn_noise = "synthetic", 2.0, 10.0, 400.0, 0.0
    train, test = load_book(d.train_keys()[0]), load_book(d.test_keys()[0])
    assert train.n == 3 * 3600 and test.n == 3600 and train.valid.all()
    # Mid follows trend + wave (best ask rounded to a tick, one-tick spread).
    for k in (0, 123, 5000):
        t = k
        expected = 10000.0 * (1 + 1e-4 * (2.0 * t / 100 + 10.0 * math.sin(2 * math.pi * t / 400)))
        assert abs(train.ask_px[k, 0] - expected) <= 0.05 + 1e-9
        assert train.ask_px[k, 0] - train.bid_px[k, 0] == pytest.approx(0.1)
    # The test part continues the same path after the training part.
    _, _, _, _, _, start_s, _ = parse_synthetic_key(d.test_keys()[0])
    assert start_s == 3 * 3600 + synthetic.GAP_S
    assert test.ts[0] == train.ts[0] + start_s * 1_000_000
    # Same key, same market (noise is seeded).
    d.syn_noise = 3.0
    a = synthetic.build(2.0, 10.0, 400.0, 3.0, 7, 0, 0.5)
    b = synthetic.build(2.0, 10.0, 400.0, 3.0, 7, 0, 0.5, root=str(root) + "/other")
    assert np.array_equal(np.load(a + "/ask_px.npy"), np.load(b + "/ask_px.npy"))


def test_back_to_back_snapshots_replace_the_book(root):
    write_book([
        (1.0, True, True, 100, 1), (1.0, True, True, 99, 1), (1.0, True, False, 101, 1),
        # Next snapshot without any update in between: 99 must disappear.
        (2.5, True, True, 100, 2), (2.5, True, False, 101, 1),
    ])
    a = load(replay.build("test", "X/USD", T0, T0 + 4 * S, interval_ms=1000, depth=3))
    assert a["valid"][2] and a["bid_px"][2, 0] == 100 and a["bid_px"][2, 1] == 99  # first snapshot, valid
    assert a["bid_px"][3, 0] == 100 and a["bid_sz"][3, 0] == 2 and np.isnan(a["bid_px"][3, 1])
    assert a["valid"][3]
