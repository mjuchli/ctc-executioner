"""Paper trading without the app (the app runs the same as a job).

    python -m ctc_app.core.paper_launch --run runs/<run> --venue bitfinex --symbol BTC/USD --once
    python -m ctc_app.core.paper_launch --baselines-only --side BUY --quantity 0.5 --every 5

With --run, the run's model trades with the settings it was trained with.
Results go into a new run folder (paper-...), which opens in the app's
Evaluation tab like a backtest.
"""

import argparse
import copy
import time

from ctc_app.core.config import RunConfig
from ctc_app.core.runs import RUNS_DIR, Run


def fetch_depth(source, wanted):
    """Smallest book depth the venue offers that covers `wanted` levels."""
    depths = sorted(source.depths())
    return next((d for d in depths if d >= wanted), depths[-1])


def main():
    p = argparse.ArgumentParser(description="Paper trade on a live order book (simulated fills).")
    p.add_argument("--run", help="run folder whose model trades (omit with --baselines-only)")
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--venue", default="bitfinex")
    p.add_argument("--symbol", default="BTC/USD")
    p.add_argument("--once", action="store_true", help="one execution, then stop")
    p.add_argument("--every", type=float, default=5.0, help="minutes between executions (repeat)")
    p.add_argument("--no-baselines", action="store_true", help="with --run: only the agent")
    p.add_argument("--side", choices=["SELL", "BUY"], default="SELL", help="--baselines-only: side")
    p.add_argument("--quantity", type=float, default=1.0, help="--baselines-only: quantity")
    p.add_argument("--horizon", type=int, default=100, help="--baselines-only: seconds")
    a = p.parse_args()
    if not a.run and not a.baselines_only:
        p.error("give --run or --baselines-only")

    from ctc_app.core import engine, paper
    from ctc_app.core.compat import check_model

    model = None
    if a.run:
        source = Run(a.run)
        cfg = copy.deepcopy(source.config())
        errors, _ = check_model(source.model_path, cfg)
        if errors:
            p.error("\n".join(errors))
        model = engine.load_model(source.model_path, cfg.train)
        cfg.name = "paper-" + source.name
    else:
        cfg = RunConfig(name="paper-baselines")
        cfg.env.side, cfg.env.inventory, cfg.env.horizon = a.side, a.quantity, a.horizon
    cfg.data.source, cfg.data.venue, cfg.data.symbol = "market", a.venue, a.symbol
    cfg.paper.mode = "once" if a.once else "repeat"
    cfg.paper.every_min = a.every
    cfg.paper.baselines = not a.no_baselines or model is None
    run = Run.create(cfg, root=RUNS_DIR)
    print("paper trading into %s — stop with Ctrl+C" % run.path, flush=True)

    last = [0.0]

    def emit(event):
        if event["type"] == "log":
            print(time.strftime("%H:%M:%S ") + event["message"], flush=True)
        elif event["type"] == "paper_episode":
            print(time.strftime("%H:%M:%S ") + "execution %d done" % event["done"], flush=True)
        elif event["type"] == "paper_view" and time.time() - last[0] > 10:
            last[0] = time.time()
            s = event["state"]
            print(time.strftime("%H:%M:%S ") + "%s %s" % (s["status"], s["message"][:80]), flush=True)

    stop = [False]
    try:
        paper.run_job(cfg, run, model, emit, lambda: stop[0])
    except KeyboardInterrupt:
        stop[0] = True


if __name__ == "__main__":
    main()
