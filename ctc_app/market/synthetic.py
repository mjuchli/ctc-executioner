"""Synthetic markets with a known answer, for testing whether the agent learns.

The mid price follows a trend, a sine wave and random noise (all in bps of
the start price); the book around it has `depth` levels per side, one tick
($0.10) apart, with `qty` BTC each, and a one-tick spread. The result is
written in the same cache format as replayed market data (see replay.py), so
it is loaded by ArrayOrderbook and works everywhere real data does.

Training and test periods are consecutive parts of the same process: the
test part continues the price path after the training part.
"""

import json
import math
import os
from datetime import datetime, timezone

import numpy as np

from ctc_app.market import storage

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
P0 = 10000.0
TICK = 0.10
GAP_S = 1234  # seconds between the end of training and the start of the test

PRESETS = {
    # name: (trend bps / 100 s, amplitude bps, period s, noise bps per second, what a working agent does)
    "Rising": (5.0, 0.0, 400, 0.0,
               "The price rises steadily: the best strategy is a fixed passive sell (above the ask). A working agent "
               "matches the best fixed strategy."),
    "Falling": (-5.0, 0.0, 400, 0.0,
                "The price falls steadily: selling right away (aggressive) is best. A working agent matches the best "
                "fixed strategy."),
    "Oscillating": (0.0, 10.0, 400, 0.0,
                    "The price swings ±10 bps on a 400 s cycle: the best action depends on the phase. A working agent "
                    "beats every fixed strategy (needs \"window\" features and ~10,000 episodes)."),
    "Noisy oscillating": (0.0, 10.0, 400, 3.0,
                          "The oscillation plus random noise: harder; tests whether smoothing helps."),
}


def mid_prices(t_seconds, trend, amplitude, period, noise, seed):
    """Mid price at integer seconds t (array), deterministic for a seed."""
    rng = np.random.default_rng(seed)
    n_max = int(t_seconds.max()) + 1
    eps = rng.normal(0.0, noise, size=n_max) if noise > 0 else np.zeros(n_max)
    bps = trend * t_seconds / 100.0 + amplitude * np.sin(2 * math.pi * t_seconds / period) + eps[t_seconds.astype(int)]
    return P0 * (1.0 + 1e-4 * bps)


def build(trend, amplitude, period, noise, seed, start_s, hours, depth=50, qty=0.1, root=None):
    """Writes the synthetic book for [start_s, start_s + hours) and returns its cache folder."""
    root = root or os.path.join(storage.ROOT, "synthetic")
    name = "t%g_a%g_p%g_n%g_s%d_%d_%gh_d%d_q%g" % (trend, amplitude, period, noise, seed, start_s, hours, depth, qty)
    out = os.path.join(root, name)
    if os.path.exists(os.path.join(out, "meta.json")):
        return out
    os.makedirs(out, exist_ok=True)
    n = int(hours * 3600)
    t = np.arange(start_s, start_s + n, dtype=np.int64)
    ask = np.round(mid_prices(t, trend, amplitude, period, noise, seed) / TICK) * TICK
    steps = np.arange(depth) * TICK
    np.save(os.path.join(out, "ts.npy"), (int(START.timestamp()) + t) * 1_000_000)
    np.save(os.path.join(out, "ask_px.npy"), ask[:, None] + steps[None, :])
    np.save(os.path.join(out, "bid_px.npy"), ask[:, None] - TICK - steps[None, :])
    np.save(os.path.join(out, "ask_sz.npy"), np.full((n, depth), qty, dtype=np.float32))
    np.save(os.path.join(out, "bid_sz.npy"), np.full((n, depth), qty, dtype=np.float32))
    np.save(os.path.join(out, "valid.npy"), np.ones(n, dtype=bool))
    np.savez(os.path.join(out, "trades.npz"), ts=np.zeros(0, np.int64), price=np.zeros(0), amount=np.zeros(0),
             is_buy=np.zeros(0, bool))
    meta = {
        "venue": "synthetic", "symbol": "trend %g, wave ±%g/%gs, noise %g" % (trend, amplitude, period, noise),
        "start_us": int((START.timestamp() + start_s) * 1e6), "end_us": int((START.timestamp() + start_s + n) * 1e6),
        "interval_ms": 1000, "depth": depth, "samples": n, "valid": n, "events": 0, "version": 1,
        "synthetic": {"trend": trend, "amplitude": amplitude, "period": period, "noise": noise, "seed": seed},
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return out
