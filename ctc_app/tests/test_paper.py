"""Paper trading session on a live book that is filled faster than real time."""

import threading
import time

import numpy as np

from ctc_app.core.config import RunConfig
from ctc_app.core.episodes import AGENT, MARKET_NOW
from ctc_app.core.paper import PaperSession
from ctc_app.market.live_book import LiveOrderbook

T0 = 1_800_000_000.0


def feed(book, seconds, stop, gap_at=None):
    """One sample per simulated second: the mid rises 0.5 per second."""
    for k in range(seconds):
        if stop.is_set():
            return
        mid = 100.0 + 0.5 * k
        bids = [(mid - 0.5 - 0.1 * i, 5.0) for i in range(10)]
        asks = [(mid + 0.5 + 0.1 * i, 5.0) for i in range(10)]
        book.append(int((T0 + k) * 1e6), bids, asks)
        time.sleep(0.002)


def small_config():
    cfg = RunConfig()
    cfg.env.horizon, cfg.env.step_seconds, cfg.env.lookback, cfg.env.book_size = 20, 5, 5, 5
    cfg.env.level_min, cfg.env.level_max, cfg.env.level_step = -2, 2, 1
    cfg.env.level_unit = "bps"
    cfg.eval.limit_levels = [-2, 0, 2]
    cfg.eval.include_random = False
    return cfg


def test_live_orderbook_has_the_replay_interface():
    book = LiveOrderbook("fake", "X/USD", interval_ms=1000, depth=4, capacity=2)
    for k in range(5):  # grows beyond its capacity
        book.append(int((T0 + k) * 1e6), [(99.0 - k, 1.0)], [(101.0 + k, 2.0)])
    assert book.n == 5 and book.valid[:5].all()
    assert book.getIndexAtTime(T0 + 2.5) == 2
    st = book.getState(3)
    assert st.getBestBid() == 96.0 and st.getBestAsk() == 104.0
    book.append(int((T0 + 5) * 1e6), [(102.0, 1.0)], [(101.0, 1.0)])  # crossed
    assert not book.valid[5] and not book.recent_valid(2)
    assert book.view()["index"] == 5


def test_session_runs_agentless_episodes_on_the_live_book():
    cfg = small_config()
    book = LiveOrderbook("fake", "X/USD", interval_ms=1000, depth=10)
    stop = threading.Event()
    t = threading.Thread(target=feed, args=(book, 400, stop))
    t.start()
    session = PaperSession(cfg, book, model=None, every_s=0.0)
    session.start()
    deadline = time.time() + 30
    while time.time() < deadline and session.state["episodes_done"] < 2:
        time.sleep(0.05)
    session.stop()
    stop.set()
    t.join()
    assert session.state["episodes_done"] >= 2, session.state
    recs = session.records
    assert MARKET_NOW in recs and len(recs) == 4 and AGENT not in recs
    # the same episodes for all strategies
    starts = {name: [r["start_index"] for r in rs] for name, rs in recs.items()}
    assert all(v == starts[MARKET_NOW] for v in starts.values())
    # the mid rises, so a sell at +2 bps above... fills; every episode sold the inventory
    for rs in recs.values():
        assert all(abs(r["qty_executed"] - cfg.env.inventory) < 1e-9 for r in rs)
    assert "summary" in session.state["result"]
