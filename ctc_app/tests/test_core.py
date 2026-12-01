"""Tests of the backtesting engine. Run: python -m pytest ctc_app/tests"""

import copy
import math

from scipy.stats import t as _t


def scipy_t975(df):
    return float(_t.ppf(0.975, df))

import numpy as np
import pandas as pd
import pytest

from ctc_app.core import stats
from ctc_app.core.config import RunConfig
from ctc_app.core.datasets import load_book, sample_episode_starts
from ctc_app.core.engine import evaluate
from ctc_app.core.episodes import (
    FixedLevelPolicy,
    RandomPolicy,
    level_offset,
    make_env,
    run_episode,
    run_market_now,
)
from ctc_executioner.orderbook import Orderbook, OrderbookEntry, OrderbookState

TEST_FILE = "data/events/ob-test.tsv"


@pytest.fixture(scope="module")
def book():
    return load_book(TEST_FILE)


def starts(book, n, seed=0, horizon=100, lookback=25):
    return sample_episode_starts({TEST_FILE: book}, horizon, lookback, n, np.random.default_rng(seed))


@pytest.mark.parametrize("side", ["SELL", "BUY"])
@pytest.mark.parametrize("fill_model", ["realistic", "original"])
def test_every_episode_executes_exactly_the_inventory(book, side, fill_model):
    cfg = RunConfig().env
    cfg.side, cfg.fill_model, cfg.inventory = side, fill_model, 1.3
    env = make_env(cfg)
    for _, index in starts(book, 60):
        record = run_episode(env, RandomPolicy(index), TEST_FILE, book, index, cfg)
        assert record["qty_executed"] == pytest.approx(1.3, abs=1e-9)
        assert record["qty_unexecuted"] == pytest.approx(0.0, abs=1e-9)
        # Orders are sized by the true remaining inventory.
        remaining = 1.3
        for step in record["steps"]:
            assert step["i"] == pytest.approx(remaining, abs=1e-9)
            remaining -= sum(f[1] for f in step["fills"])


@pytest.mark.parametrize("side", ["SELL", "BUY"])
def test_realistic_fills_never_beat_resting_limit(book, side):
    cfg = RunConfig().env
    cfg.side = side
    env = make_env(cfg)
    resting = 0
    for _, index in starts(book, 60, seed=1):
        record = run_episode(env, RandomPolicy(index + 7), TEST_FILE, book, index, cfg)
        for step in record["steps"]:
            if step["order_type"] != "limit":
                continue
            placed_at = book.getState(step["index_start"]).getTimestamp().timestamp()
            for price, qty, ts in step["fills"]:
                # Never a worse price than the limit.
                if side == "SELL":
                    assert price >= step["price"] - 1e-9
                else:
                    assert price <= step["price"] + 1e-9
                # Once resting, fills happen exactly at the limit price.
                if ts > placed_at:
                    resting += 1
                    assert price == step["price"]
    assert resting > 0


@pytest.mark.parametrize("side,level,expected", [("SELL", 10, -1.0), ("SELL", -5, 0.5), ("BUY", 10, 1.0), ("BUY", 0, 0.0)])
def test_level_semantics(book, side, level, expected):
    assert level_offset(side, level) == pytest.approx(expected)
    cfg = RunConfig().env
    cfg.side = side
    env = make_env(cfg)
    _, index = starts(book, 1, seed=3)[0]
    record = run_episode(env, FixedLevelPolicy(level, side), TEST_FILE, book, index, cfg)
    first = record["steps"][0]
    anchor = record["best_ask"] if side == "SELL" else record["best_bid"]
    assert record["anchor"] == anchor
    assert first["price"] == pytest.approx(anchor + expected)


def test_market_now_matches_env_final_market_order(book):
    cfg = RunConfig().env
    for _, index in starts(book, 20, seed=4):
        record = run_market_now(TEST_FILE, book, index, cfg)
        state = book.getState(index)
        assert record["qty_executed"] == pytest.approx(cfg.inventory)
        # A market sell fills against the bids, best first.
        prices = [f[0] for f in record["steps"][0]["fills"]]
        assert prices[0] == state.getBestBid()
        assert prices == sorted(prices, reverse=True)


def test_evaluation_is_paired_and_reproducible():
    cfg = RunConfig()
    cfg.data.test_files = [TEST_FILE]
    cfg.eval.episodes = 25
    a = evaluate(cfg, None, lambda e: None)
    b = evaluate(cfg, None, lambda e: None)
    names = a["strategies"]
    for name in names:
        keys = [(r["file"], r["start_index"]) for r in a["records"][name]]
        assert keys == [(r["file"], r["start_index"]) for r in a["records"][names[0]]]
        assert [r["quality"] for r in a["records"][name]] == [r["quality"] for r in b["records"][name]]


def test_stats():
    mean, ci = stats.mean_ci([1.0, 2.0, 3.0, 4.0])
    assert mean == 2.5
    assert ci == pytest.approx(3.182446 * np.std([1, 2, 3, 4], ddof=1) / 2, rel=1e-6)
    assert math.isnan(stats.mean_ci([])[0])
    # Episodes one horizon apart do not overlap: the usual interval, up to
    # the n vs n − 1 normalisation.
    x = [1.0, 5.0, 2.0, 7.0, 3.0]
    apart = [{"file": "f", "start_ts": 100.0 * i, "horizon": 100} for i in range(5)]
    _, plain = stats.mean_ci(x)
    _, rolling = stats.mean_ci(x, apart)
    assert rolling == pytest.approx(plain * math.sqrt(4 / 5), rel=1e-9)
    # Identical windows (same start) add no information.
    _, dup = stats.mean_ci(x * 3, apart * 3)
    assert dup == pytest.approx(rolling, rel=1e-9)
    # Half-overlapping windows are correlated: wider than if they were independent.
    half = [{"file": "f", "start_ts": 50.0 * i, "horizon": 100} for i in range(5)]
    y = [1.0, 1.5, 2.0, 2.5, 3.0]
    _, wide = stats.mean_ci(y, half)
    var_independent = np.var(y) / 5
    assert wide / scipy_t975(stats.independent_windows(half) - 1) > math.sqrt(var_independent)
    # Other files never overlap.
    other = [dict(r, file="g") for r in apart]
    assert stats.independent_windows(apart + other) == 10
    a = [{"file": "f", "start_index": i, "start_ts": 1000.0 * i, "horizon": 100, "quality": q}
         for i, q in enumerate([1.0, 2.0, 3.0, 4.0])]
    b = [dict(r, quality=0.0) for r in a]
    c = stats.compare(a, b)
    assert c["diff_mean"] == 2.5 and c["significant"] and c["win_rate"] == 1.0
    with pytest.raises(AssertionError):
        stats.compare(a, list(reversed(b)))


def test_config_roundtrip_and_validation(tmp_path):
    cfg = RunConfig(name="x")
    cfg.data.train_files = ["a.tsv"]
    cfg.data.test_files = ["a.tsv"]
    cfg.env.horizon = 95
    path = tmp_path / "c.json"
    cfg.save(path)
    assert RunConfig.load(path) == cfg
    assert any("multiple" in p for p in cfg.validate())
    assert any("out-of-sample" in w for w in cfg.warnings())


def test_book_replay_uses_absolute_level_sizes():
    cols = ["ts", "seq", "size", "price", "is_bid", "is_trade", "ttype"]
    events = pd.read_table(TEST_FILE, sep="\t", names=cols, index_col="seq").sort_index(kind="stable")
    reference, book = {}, {"bids": {}, "asks": {}}
    for e in events.itertuples():
        if e.is_trade:
            continue
        side = book["bids" if e.is_bid else "asks"]
        if e.size == 0.0:
            if e.price not in side:
                continue
            del side[e.price]
        else:
            side[e.price] = e.size
        reference[e.ts] = copy.deepcopy(book)
    built = Orderbook.generateDictFromEvents(events)
    assert list(built) == list(reference)
    assert built == reference


MIRROR = 20000.0  # prices p become MIRROR - p


def mirrored(book):
    """The book reflected in price: bids become asks and vice versa."""
    m = Orderbook()
    for s in book.getStates():
        state = OrderbookState(tradePrice=MIRROR - s.getBestBid(), timestamp=s.getTimestamp())
        state.addBuyers([OrderbookEntry(MIRROR - e.price, e.qty) for e in s.getSellers()])
        state.addSellers([OrderbookEntry(MIRROR - e.price, e.qty) for e in s.getBuyers()])
        m.addState(state)
    m.dictBook = {
        ts: {
            "bids": {MIRROR - p: q for p, q in d["asks"].items()},
            "asks": {MIRROR - p: q for p, q in d["bids"].items()},
        }
        for ts, d in book.dictBook.items()
    }
    return m


@pytest.mark.parametrize("policy", ["fixed-5", "fixed+10", "random"])
def test_buy_is_the_mirror_image_of_sell(book, policy):
    mirror = mirrored(book)
    sell = RunConfig().env
    buy = RunConfig().env
    buy.side = "BUY"
    env = make_env(sell)
    env_buy = make_env(buy)

    def make(side, index):
        if policy == "random":
            return RandomPolicy(index)
        return FixedLevelPolicy(int(policy[5:]), side)

    for _, index in starts(book, 40, seed=5):
        a = run_episode(env, make("SELL", index), TEST_FILE, book, index, sell)
        b = run_episode(env_buy, make("BUY", index), TEST_FILE, mirror, index, buy)
        assert len(a["steps"]) == len(b["steps"])
        for sa, sb in zip(a["steps"], b["steps"]):
            assert sa["level"] == sb["level"] and sa["order_type"] == sb["order_type"]
            if sa["price"] is not None:
                assert sb["price"] == pytest.approx(MIRROR - sa["price"], abs=1e-6)
            assert [f[1] for f in sb["fills"]] == pytest.approx([f[1] for f in sa["fills"]], abs=1e-9)
            assert [f[0] for f in sb["fills"]] == pytest.approx([MIRROR - f[0] for f in sa["fills"]], abs=1e-6)
        assert b["quality"] == pytest.approx(a["quality"], abs=1e-6)
        assert b["env_return"] == pytest.approx(a["env_return"], abs=1e-6)
        m_a = run_market_now(TEST_FILE, book, index, sell)
        m_b = run_market_now(TEST_FILE, mirror, index, buy)
        assert m_b["quality"] == pytest.approx(m_a["quality"], abs=1e-6)


@pytest.mark.parametrize("step_seconds", [1, 5, 10])
def test_decisions_follow_the_episode_clock(book, step_seconds):
    """Every decision sees the book as of start + elapsed time, also when
    decisions are more frequent than book updates (~1.1 s apart)."""
    cfg = RunConfig().env
    cfg.step_seconds = step_seconds
    env = make_env(cfg)
    states = book.getStates()
    ts = [s.getTimestamp().timestamp() for s in states]
    for _, index in starts(book, 30, seed=6):
        # Passive orders, so episodes run to the final market order.
        record = run_episode(env, FixedLevelPolicy(-50, "SELL"), TEST_FILE, book, index, cfg)
        t0 = ts[index]
        for step in record["steps"]:
            clock = t0 + (cfg.horizon - step["t"])
            i = step["index_start"]
            assert i >= index
            assert ts[i] <= clock + 1e-6
            assert i == len(states) - 1 or ts[i + 1] > clock
            for _, _, fill_ts in step["fills"]:
                assert fill_ts < clock + step_seconds + 1e-6 or step["order_type"] == "market"
        if record["steps"][-1]["order_type"] == "market":
            assert record["steps"][-1]["t"] == 0
            assert len(record["steps"]) == cfg.horizon // step_seconds + 1


@pytest.mark.parametrize("side", ["SELL", "BUY"])
def test_shortfall_rewards_add_up_to_execution_quality(book, side):
    cfg = RunConfig().env
    cfg.side = side
    assert cfg.reward == "shortfall"
    env = make_env(cfg)
    for _, index in starts(book, 40, seed=7):
        record = run_episode(env, RandomPolicy(index), TEST_FILE, book, index, cfg)
        assert record["env_return"] == pytest.approx(record["quality"] * record["qty_executed"] / cfg.inventory, abs=1e-9)


def test_original_reward_double_counts_early_fills(book):
    """Documents why the original reward is not the default."""
    cfg = RunConfig().env
    cfg.reward = "original"
    env = make_env(cfg)
    mismatched = 0
    for _, index in starts(book, 40, seed=7):
        record = run_episode(env, FixedLevelPolicy(20, "SELL"), TEST_FILE, book, index, cfg)
        filled_early = any(s["fills"] for s in record["steps"][:-1])
        if filled_early and len(record["steps"]) > 1:
            mismatched += abs(record["env_return"] - (record["avg_price"] - record["best_ask"])) > 1e-6
    assert mismatched > 0
