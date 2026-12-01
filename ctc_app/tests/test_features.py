"""Tests of the observation features: representations and filters."""

import copy
import datetime as dt

import numpy as np
import pytest

from ctc_app.core.config import RunConfig
from ctc_app.core.episodes import make_env
from ctc_executioner import features
from ctc_executioner.orderbook import Orderbook


def artificial(price, seconds=400, levels=30):
    b = Orderbook()
    b.createArtificial({
        "startPrice": 10000.0, "levels": levels, "qtyPosition": 0.1,
        "priceFunction": lambda p0, s, n: price(s),
        "startTime": dt.datetime(2026, 1, 1), "duration": dt.timedelta(seconds=seconds),
        "interval": dt.timedelta(seconds=1),
    })
    return b


@pytest.fixture(scope="module")
def rising():
    return artificial(lambda s: 10000.0 + 0.5 * s)  # +0.5 bps per second at 10k


def test_state_representation_equals_previous_bps_features(rising):
    from ctc_app.core.datasets import load_book

    for book in (rising, load_book("data/events/ob-test.tsv")):
        for i in (40, 120):
            a = features.book_features(book, i, 25, qty=1.0, levels=10, representation="state")
            b = book.getBidAskFeatures(i, 25, qty=1.0, normalize=True, levels=10, price_unit="bps")
            assert np.allclose(a, b, rtol=1e-12, atol=1e-9)


def test_window_representation_shows_price_movement(rising):
    f = features.book_features(rising, 100, 10, qty=1.0, levels=5, representation="window")
    asks = f[1::2, 0, 0]  # best ask of each state in the window, oldest first
    assert asks[-1] == 0.0
    now, then = rising.getState(100).getBestAsk(), rising.getState(91).getBestAsk()
    assert np.all(np.diff(asks) > 0) and asks[0] == pytest.approx((then / now - 1) * 1e4)  # $4.50 lower
    s = features.book_features(rising, 100, 10, qty=1.0, levels=5, representation="state")
    assert np.all(s[1::2, 0, 0] == 0.0)  # per-state: every best ask is 0, no movement visible


def test_moving_average_is_the_mean_of_the_last_states(rising):
    raw = features.book_features(rising, 100, 20, qty=1.0, levels=5, representation="window")
    smooth = features.book_features(rising, 100, 10, qty=1.0, levels=5, representation="window",
                                    smoothing="moving average", window=4)
    # Same anchor (current best ask); state k averages raw states k-3..k.
    for k in range(10):
        j = 10 + k  # index in the 20-state raw window
        expected = raw[2 * (j - 3): 2 * (j + 1)].reshape(4, 2, 5, 2).mean(axis=0)
        assert np.allclose(smooth[2 * k: 2 * k + 2], expected)


@pytest.mark.parametrize("smoothing", ["none", "moving average", "exponential"])
@pytest.mark.parametrize("representation", ["window", "state"])
def test_features_never_use_later_states(rising, representation, smoothing):
    book = copy.deepcopy(rising)
    before = features.book_features(book, 100, 10, qty=1.0, levels=5, representation=representation,
                                    smoothing=smoothing, window=5)
    for i in range(101, 160):  # change everything after the decision
        st = book.getState(i)
        for e in st.getBuyers() + st.getSellers():
            e.price += 50.0
            e.qty *= 3
        d = book.dictBook[list(book.dictBook)[i]]
        book.dictBook[list(book.dictBook)[i]] = {"bids": {p + 50: q * 3 for p, q in d["bids"].items()},
                                                 "asks": {p + 50: q * 3 for p, q in d["asks"].items()}}
    book.dictBook = dict(book.dictBook)  # refresh derived lookups
    after = features.book_features(book, 100, 10, qty=1.0, levels=5, representation=representation,
                                   smoothing=smoothing, window=5)
    assert np.array_equal(before, after)


def test_missing_levels_stay_zero_and_are_not_averaged(rising):
    f = features.book_features(rising, 100, 10, qty=1.0, levels=40, representation="window",
                               smoothing="moving average", window=3)
    # The artificial book has 30 levels per side: levels 30..39 are missing.
    assert np.all(f[:, 30:, :] == 0.0)
    assert np.all(f[:, :30, 1] > 0.0)


def test_episodes_leave_room_for_the_filter_warm_up(rising):
    cfg = RunConfig().env
    cfg.lookback, cfg.smoothing, cfg.smoothing_window, cfg.level_unit = 10, "moving average", 20, "usd"
    assert cfg.history() == 29
    env = make_env(cfg, rising)
    for seed in range(20):
        _, info = env.reset(seed=seed)
        assert info["orderbook_index"] >= cfg.history()
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape and obs.dtype == np.float32
