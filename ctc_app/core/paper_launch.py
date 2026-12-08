"""Starting a paper trading session from a run (used by the app and the CLI).

    python -m ctc_app.core.paper_launch --run runs/<run> --venue bitfinex --symbol BTC/USD

The session trades with the run's model and settings on the live book of the
venue and writes its episodes into a new run folder (paper-<run name>), which
opens in the Evaluation view like any backtest.
"""

import argparse
import copy
import json
import time

from ctc_app.core import engine
from ctc_app.core.compat import check_model
from ctc_app.core.paper import PaperSession
from ctc_app.core.runs import RUNS_DIR, Run
from ctc_app.market.live_book import LiveFeed, LiveOrderbook
from ctc_app.venues import get_source


class PaperHandle:
    def __init__(self, run, feed, book, session):
        self.run, self.feed, self.book, self.session = run, feed, book, session

    def stop(self):
        self.session.stop()
        self.feed.stop()


def fetch_depth(source, wanted):
    """Smallest book depth the venue offers that covers `wanted` levels."""
    depths = sorted(source.depths())
    return next((d for d in depths if d >= wanted), depths[-1])


def start(source_run, venue, symbol, every_s=300.0, with_agent=True, emit=lambda e: None, log=print):
    cfg = copy.deepcopy(source_run.config())
    model = None
    if with_agent:
        if not source_run.has_model():
            raise ValueError("Run %s has no model; start without the agent to watch the baselines." % source_run.name)
        errors, _ = check_model(source_run.model_path, cfg)
        if errors:
            raise ValueError("\n".join(errors))
        model = engine.load_model(source_run.model_path, cfg.train)
    source = get_source(venue)
    book = LiveOrderbook(venue, symbol, interval_ms=cfg.data.interval_ms, depth=cfg.data.depth)
    feed = LiveFeed(source, book, log=log, fetch_depth=fetch_depth(source, cfg.data.depth))

    cfg.name = "paper-" + cfg.name
    cfg.data.source, cfg.data.venue, cfg.data.symbol = "market", venue, symbol
    run = Run.create(cfg, root=RUNS_DIR)
    with open(run.file("paper.json"), "w") as f:
        json.dump({"source_run": source_run.name, "venue": venue, "symbol": symbol, "every_s": every_s,
                   "with_agent": with_agent, "started": time.time()}, f)
    session = PaperSession(cfg, book, model=model, run=run, every_s=every_s, emit=emit)
    feed.start()
    session.start()
    return PaperHandle(run, feed, book, session)


def main():
    p = argparse.ArgumentParser(description="Paper trade a run's agent on a live order book.")
    p.add_argument("--run", required=True, help="run folder with the model")
    p.add_argument("--venue", default="bitfinex")
    p.add_argument("--symbol", default="BTC/USD")
    p.add_argument("--every", type=float, default=300.0, help="seconds between episode starts")
    p.add_argument("--no-agent", action="store_true", help="only the baselines")
    a = p.parse_args()
    handle = start(Run(a.run), a.venue, a.symbol, a.every, not a.no_agent,
                   emit=lambda e: print(e.get("message", "")), log=lambda m: print(time.strftime("%H:%M:%S ") + m))
    print("paper trading into %s — stop with Ctrl+C" % handle.run.path)
    try:
        while handle.session.thread.is_alive():
            time.sleep(5)
            s = handle.session.state
            print("%s %s episodes: %d %s" % (time.strftime("%H:%M:%S"), s["status"], s["episodes_done"], s["message"][:80]))
    except KeyboardInterrupt:
        pass
    handle.stop()


if __name__ == "__main__":
    main()
