"""Sanity test: can the agent learn in synthetic markets where the answer is known?

    python tools/sanity.py                                  # all markets, current defaults
    python tools/sanity.py --market noisy --smoothing "moving average" --window 10
    python tools/sanity.py --features state --episodes 10000

Markets (books with 0.1 BTC on every $0.10 level around $10,000; 3 h to
train on, a later hour to test on):
    rising:      +5 bps per 100 s. The best strategy is a fixed passive level;
                 a working learner should match the best fixed strategy.
    oscillating: ±10 bps on a 400 s cycle. The best action depends on the
                 phase, so a learner that reads the market beats every fixed
                 strategy.
    noisy:       the oscillation plus 3 bps of random noise per second, to
                 test whether filters (smoothing) help.

Pass criteria: rising: agent within 0.2 bps of the best fixed strategy;
oscillating/noisy: agent above the best fixed strategy.
"""

import argparse
import math
import os
import sys
import time
import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ctc_app.core import datasets, engine
from ctc_app.core.config import RunConfig
from ctc_executioner.orderbook import Orderbook

TRAIN_HOURS, TEST_OFFSET_S, TEST_HOURS = 3, 3 * 3600 + 1234, 1


def price_function(market, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 3.0, size=(TRAIN_HOURS + TEST_HOURS + 2) * 3600)
    if market == "rising":
        return lambda t: 10000.0 + 0.05 * t
    if market == "oscillating":
        return lambda t: 10000.0 + 10.0 * math.sin(2 * math.pi * t / 400.0)
    if market == "noisy":
        return lambda t: 10000.0 + 10.0 * math.sin(2 * math.pi * t / 400.0) + noise[int(t)]
    raise ValueError(market)


def book(fn, start_s, hours):
    b = Orderbook()
    b.createArtificial({
        "startPrice": 10000.0, "levels": 60, "qtyPosition": 0.1,
        "priceFunction": lambda p0, s, n: fn(start_s + s),
        "startTime": dt.datetime(2026, 1, 1) + dt.timedelta(seconds=start_s),
        "duration": dt.timedelta(hours=hours), "interval": dt.timedelta(seconds=1),
    })
    return b


def run(market, args):
    fn = price_function(market, seed=7)
    train_key = os.path.abspath("synthetic-%s-train" % market)
    test_key = os.path.abspath("synthetic-%s-test" % market)
    datasets._books[train_key] = book(fn, 0, TRAIN_HOURS)
    datasets._books[test_key] = book(fn, TEST_OFFSET_S, TEST_HOURS)

    cfg = RunConfig(name="sanity-" + market)
    cfg.data.train_files, cfg.data.test_files = [train_key], [test_key]
    cfg.env.features, cfg.env.smoothing, cfg.env.smoothing_window = args.features, args.smoothing, args.window
    cfg.train.episodes, cfg.train.seed = args.episodes, args.seed
    cfg.eval.episodes = args.eval_episodes

    t0 = time.time()
    curve = []
    model = engine.train(cfg, None, lambda e: e["type"] == "train_episode" and curve.append(e["record"]["quality_bps"]))
    r = engine.evaluate(cfg, None, lambda e: None, model=model)
    s, best = r["summary"], r["best_baseline"]
    agent, fixed = s["Agent (DQN)"]["quality_bps_mean"], s[best]["quality_bps_mean"]
    c = r["agent_vs_best"]
    per_bps = 1e4 / 10000.0
    if market == "rising":
        passed = agent >= fixed - 0.2
    else:
        passed = agent > fixed
    levels = np.array([st["level"] for rec in r["records"]["Agent (DQN)"] for st in rec["steps"] if st["order_type"] == "limit"])
    values, counts = np.unique(levels, return_counts=True)
    used = ", ".join("%+d %.0f%%" % (v, 100 * n / counts.sum()) for n, v in sorted(zip(counts, values), reverse=True)[:4])
    print("%-11s %s  agent %+6.2f bps | best fixed %+6.2f (%s) | difference %+.2f ±%.2f%s | training %+.2f -> %+.2f | %.0f s | levels: %s"
          % (market, "PASS" if passed else "FAIL", agent, fixed, best.replace(", then market", ""),
             c["diff_mean"] * per_bps, c["diff_ci"] * per_bps, " (significant)" if c["significant"] else "",
             np.mean(curve[:500]), np.mean(curve[-500:]), time.time() - t0, used), flush=True)
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--market", choices=["rising", "oscillating", "noisy", "all"], default="all")
    p.add_argument("--features", choices=["window", "state"], default="window")
    p.add_argument("--smoothing", choices=["none", "moving average", "exponential"], default="none")
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    markets = ["rising", "oscillating", "noisy"] if args.market == "all" else [args.market]
    print("features=%s smoothing=%s window=%d episodes=%d" % (args.features, args.smoothing, args.window, args.episodes))
    ok = [run(m, args) for m in markets]
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
