"""Streaming replay of L2 book events into resampled book arrays.

Events are read hour file by hour file and applied to the current book (the
only state held in memory). At every sample time (start + k * interval) the
top `depth` levels are written to memory-mapped arrays on disk, so the
result of days or weeks of data can be used without loading it into RAM.

Replay starts at the latest snapshot before the range (warm-up), since the
book at the range start depends on everything since then. A book snapshot
(rows with is_snapshot after regular updates: start of a day file,
reconnects) replaces the book. A sample is marked invalid when the
book is incomplete, crossed, or older than `max_staleness_s` (a gap in the
feed); episodes must not start in or overlap invalid samples.

Cache layout (one folder per venue/symbol/interval/depth/time range):
    meta.json
    ts.npy        int64   [n]            sample times, µs (local time)
    bid_px.npy    float64 [n, depth]     best bid first, NaN when missing
    bid_sz.npy    float32 [n, depth]
    ask_px.npy    float64 [n, depth]     best ask first
    ask_sz.npy    float32 [n, depth]
    valid.npy     bool    [n]
    trades.npz    ts, price, amount, is_buy (all trades in the range)
"""

import heapq
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq

from ctc_app.market import storage

CACHE_VERSION = 2  # 2: snapshots with a new timestamp always replace the book; finished snapshots are valid


def _hour_start_us(path):
    day = os.path.basename(os.path.dirname(path))
    hour = int(os.path.basename(path)[:2])
    from datetime import datetime, timezone

    t = datetime.fromisoformat(day).replace(hour=hour, tzinfo=timezone.utc)
    return int(t.timestamp() * 1e6)


def _files_in_range(venue, symbol, kind, start_us, end_us):
    files = storage.hour_files(venue, symbol, kind)
    return [f for f in files if _hour_start_us(f) < end_us and _hour_start_us(f) + 3_600_000_000 > start_us]


def _warmup_files(venue, symbol, start_us, max_hours=48):
    """Book files before start_us, back to the latest one containing a
    snapshot: the book at start_us depends on them (Tardis sends snapshots
    only at the start of each day and after reconnects)."""
    earlier = [f for f in storage.hour_files(venue, symbol, "book") if _hour_start_us(f) + 3_600_000_000 <= start_us]
    out = []
    for f in reversed(earlier[-max_hours:]):
        out.insert(0, f)
        if pq.read_table(f, columns=["is_snapshot"])["is_snapshot"].to_numpy().any():
            return out
    return out


def coverage(venue, symbol, kind="book"):
    """[(start_us, end_us)] of contiguous hours with data."""
    # An hour can consist of several files (chunks written by the collector).
    hours = sorted({_hour_start_us(f) for f in storage.hour_files(venue, symbol, kind)})
    ranges = []
    for h in hours:
        if ranges and ranges[-1][1] == h:
            ranges[-1][1] = h + 3_600_000_000
        else:
            ranges.append([h, h + 3_600_000_000])
    return [tuple(r) for r in ranges]


def _top(side, depth, descending):
    """Top `depth` (price, size) of a {price: size} dict."""
    if len(side) <= depth:
        prices = sorted(side, reverse=descending)
    elif descending:
        prices = heapq.nlargest(depth, side)
    else:
        prices = heapq.nsmallest(depth, side)
    return prices, [side[p] for p in prices]


def cache_dir(venue, symbol, interval_ms, depth, start_us, end_us):
    return os.path.join(
        storage.symbol_dir(venue, symbol), "cache",
        "v%d_%dms_d%d_%d_%d" % (CACHE_VERSION, interval_ms, depth, start_us // 1_000_000, end_us // 1_000_000),
    )


def build(venue, symbol, start_us, end_us, interval_ms=1000, depth=50, max_staleness_s=30, progress=None):
    """Replays [start_us, end_us) into a resampled cache; returns its folder.
    An existing complete cache is reused."""
    out = cache_dir(venue, symbol, interval_ms, depth, start_us, end_us)
    if os.path.exists(os.path.join(out, "meta.json")):
        return out
    tmp = out + ".building"
    os.makedirs(tmp, exist_ok=True)
    step = interval_ms * 1000
    n = (end_us - start_us) // step
    ts = np.arange(n, dtype=np.int64) * step + start_us
    mm = {
        "bid_px": np.lib.format.open_memmap(os.path.join(tmp, "bid_px.npy"), "w+", np.float64, (n, depth)),
        "bid_sz": np.lib.format.open_memmap(os.path.join(tmp, "bid_sz.npy"), "w+", np.float32, (n, depth)),
        "ask_px": np.lib.format.open_memmap(os.path.join(tmp, "ask_px.npy"), "w+", np.float64, (n, depth)),
        "ask_sz": np.lib.format.open_memmap(os.path.join(tmp, "ask_sz.npy"), "w+", np.float32, (n, depth)),
    }
    for a in mm.values():
        a[:] = np.nan if a.dtype == np.float64 else 0.0
    valid = np.zeros(n, dtype=bool)

    bids, asks = {}, {}
    in_snapshot = False
    snapshot_ts = None
    last_event = None
    k = 0  # next sample index
    stale_us = max_staleness_s * 1_000_000
    events = 0
    t0 = time.time()

    def emit(upto_index):
        """Writes samples k .. upto_index-1 with the current book."""
        nonlocal k
        if upto_index <= k:
            return
        bp, bs = _top(bids, depth, True)
        ap, as_ = _top(asks, depth, False)
        rows = slice(k, upto_index)
        mm["bid_px"][rows, : len(bp)] = bp
        mm["bid_sz"][rows, : len(bs)] = bs
        mm["ask_px"][rows, : len(ap)] = ap
        mm["ask_sz"][rows, : len(as_)] = as_
        # Rows of one snapshot share a timestamp and samples are only taken
        # between timestamps, so a sample never sees half a snapshot.
        ok = bool(bp) and bool(ap) and bp[0] < ap[0]
        if ok and last_event is not None:
            # Only samples within max_staleness of the last event are valid.
            sample_ts = ts[rows]
            valid[rows] = sample_ts - last_event <= stale_us
        k = upto_index

    files = _warmup_files(venue, symbol, start_us) + _files_in_range(venue, symbol, "book", start_us, end_us)
    for path in files:
        table = pq.read_table(path)
        local = table["local_timestamp"].to_numpy()
        snap = table["is_snapshot"].to_numpy()
        is_bid = table["is_bid"].to_numpy()
        price = table["price"].to_numpy()
        amount = table["amount"].to_numpy()
        # Sample index that each event belongs before: events at or before a
        # sample time are included in that sample.
        upto = np.searchsorted(ts, local, side="left")
        for t_us, s, b, p, a, u in zip(local.tolist(), snap.tolist(), is_bid.tolist(), price.tolist(),
                                       amount.tolist(), upto.tolist()):
            if u > k:
                emit(min(u, n))
            if t_us >= end_us:
                break
            if s:
                # A new snapshot (after updates, or a snapshot with another
                # timestamp right after the previous one) replaces the book.
                if not in_snapshot or t_us != snapshot_ts:
                    bids.clear()
                    asks.clear()
                    snapshot_ts = t_us
                in_snapshot = True
            else:
                in_snapshot = False
            side = bids if b else asks
            if a == 0.0:
                side.pop(p, None)
            else:
                side[p] = a
            last_event = t_us
            events += 1
        if progress:
            progress("replayed %s (%s events, %.0f s)" % (os.path.basename(os.path.dirname(path)) + " " + os.path.basename(path)[:2] + "h",
                                                          "{:,}".format(events), time.time() - t0))
    emit(n)

    np.save(os.path.join(tmp, "ts.npy"), ts)
    np.save(os.path.join(tmp, "valid.npy"), valid)
    for a in mm.values():
        a.flush()
    del mm

    # Trades of the range (small enough to keep as plain arrays).
    parts = [pq.read_table(f) for f in _files_in_range(venue, symbol, "trades", start_us, end_us)]
    if parts:
        tr_ts = np.concatenate([p["local_timestamp"].to_numpy() for p in parts])
        keep = (tr_ts >= start_us) & (tr_ts < end_us)
        np.savez(os.path.join(tmp, "trades.npz"),
                 ts=tr_ts[keep],
                 price=np.concatenate([p["price"].to_numpy() for p in parts])[keep],
                 amount=np.concatenate([p["amount"].to_numpy() for p in parts])[keep],
                 is_buy=np.concatenate([p["is_buy"].to_numpy() for p in parts])[keep])
    else:
        np.savez(os.path.join(tmp, "trades.npz"), ts=np.zeros(0, np.int64), price=np.zeros(0), amount=np.zeros(0), is_buy=np.zeros(0, bool))

    meta = {
        "venue": venue, "symbol": symbol, "start_us": start_us, "end_us": end_us,
        "interval_ms": interval_ms, "depth": depth, "max_staleness_s": max_staleness_s,
        "samples": int(n), "valid": int(valid.sum()), "events": events,
        "built_seconds": round(time.time() - t0, 1), "version": CACHE_VERSION,
    }
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, out)
    return out
