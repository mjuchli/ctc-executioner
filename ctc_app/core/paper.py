"""Paper trading: the agent (and the baselines) trade the live order book.

Nothing is sent to an exchange. A session starts an episode every `every_s`
seconds on a LiveOrderbook (market/live_book.py) and runs the same environment
and match engine as a backtest, but in real time: at every decision the agent
picks its limit price, then the session waits until the step's time has passed
on the live book and lets the match engine fill the order against the book
states that followed. The baselines trade the very same episode (paper orders
do not move the market), so the agent is compared with them on identical
situations, and the result has the format of an evaluation (eval.json).

The session only reads book.last_time(), so it also runs on a book that is
filled faster than real time (tests).
"""

import threading
import time
import traceback

import numpy as np

from ctc_app.core.engine import make_result
from ctc_app.core.episodes import (
    MARKET_NOW, AGENT, FixedLevelPolicy, ModelPolicy, RandomPolicy, build_record, make_env, run_market_now,
)

POLL_S = 0.05
FEED_TIMEOUT_S = 30.0  # no new sample for this long: the episode is abandoned


class Aborted(Exception):
    pass


def make_policies(cfg, model, env):
    policies = [FixedLevelPolicy(l, cfg.env.side, cfg.env.level_unit) for l in cfg.eval.limit_levels if l in env.levels]
    if cfg.eval.include_random:
        policies.append(RandomPolicy(cfg.eval.seed))
    if model is not None:
        policies.append(ModelPolicy(model))
    return policies


class PaperSession:
    def __init__(self, cfg, book, model=None, run=None, every_s=300.0, emit=lambda e: None):
        self.cfg, self.book, self.model, self.store, self.every_s, self.emit = cfg, book, model, run, every_s, emit
        self.stop_event = threading.Event()
        self.records = {}
        self.names = []
        # What the UI shows (replaced as a whole, so reading needs no lock).
        self.state = {"status": "starting", "episode": None, "episodes_done": 0, "message": ""}
        self.thread = None

    # Waiting for the live book ---------------------------------------------------

    def _wait_until(self, ts):
        """Blocks until the book has a sample at or after unix time ts."""
        last_seen, seen_at = self.book.last_time(), time.time()
        while True:
            if self.stop_event.is_set():
                raise Aborted("stopped")
            now_last = self.book.last_time()
            if now_last is not None and now_last >= ts:
                return
            if now_last != last_seen:
                last_seen, seen_at = now_last, time.time()
            elif time.time() - seen_at > FEED_TIMEOUT_S:
                raise Aborted("the live book stopped updating")
            time.sleep(POLL_S)

    def _wait_for_history(self, need):
        self._set(status="waiting for data", message="Collecting %d seconds of order book history…"
                  % int(np.ceil(need * self.book.interval_s)))
        while not self.book.recent_valid(need):
            if self.stop_event.wait(POLL_S):
                raise Aborted("stopped")

    # Episodes -------------------------------------------------------------------

    def _set(self, **kw):
        self.state = {**self.state, **kw}

    def run_episode(self):
        cfg, book = self.cfg, self.book
        history = cfg.env.history() + 1
        self._wait_for_history(history)
        start = book.n - 1
        key = "%s %s" % (book.venue, book.symbol)
        policies = make_policies(cfg, self.model, make_env(cfg.env, book))
        envs = {}
        names = [MARKET_NOW] + [p.name for p in policies]
        obs = {}
        for p in policies:
            env = make_env(cfg.env, book)
            obs[p.name], _ = env.reset(options={"orderbook_index": start})
            p.reset()
            envs[p.name] = env
        start_ts = book.ts[start] / 1e6
        records_market = run_market_now(key, book, start, cfg.env)
        steps = {p.name: [] for p in policies}
        returns = {p.name: 0.0 for p in policies}
        done = {p.name: False for p in policies}
        episode = {"start_index": start, "start_ts": start_ts, "horizon": cfg.env.horizon, "side": cfg.env.side,
                   "inventory": cfg.env.inventory, "mid": book.getState(start).getBidAskMid(), "orders": {}, "fills": {},
                   "decision": 0}
        self._set(status="trading", episode=episode, message="")
        t = cfg.env.horizon
        while not all(done.values()):
            env0 = envs[policies[0].name]
            t = env0.actionState.getT()
            decision_clock = start_ts + (cfg.env.horizon - t)
            runtime = env0._determine_runtime(t)
            actions = {}
            for p in policies:
                if done[p.name]:
                    continue
                actions[p.name] = p.act(envs[p.name], obs[p.name])
            # What each strategy places now, for the UI.
            orders = {}
            for name, a in actions.items():
                e = envs[name]
                if runtime <= 0:
                    orders[name] = {"type": "market", "price": None, "level": e.levels[a]}
                else:
                    price = e._limitPrice(book.getState(e.orderbookIndex), e.levels[a])
                    orders[name] = {"type": "limit", "price": price, "level": e.levels[a]}
            episode = {**episode, "orders": orders, "decision": episode["decision"] + 1, "t": t,
                       "decision_clock": decision_clock, "runtime": runtime, "clock_end": decision_clock + max(runtime, 0)}
            self._set(episode=episode)
            self._wait_until(decision_clock + max(runtime, 0) + book.interval_s)
            for name, a in actions.items():
                o, r, d, _, info = envs[name].step(a)
                obs[name], done[name] = o, d
                info = dict(info, reward=float(r))
                steps[name].append(info)
                returns[name] += float(r)
            fills = {n: [f for s in steps[n] for f in s["fills"]] for n in steps}
            episode = {**episode, "fills": fills}
            self._set(episode=episode)
        end = max(s[-1].get("index_end", start) for s in steps.values())
        clean = bool(book.valid[max(0, start - cfg.env.history()) : end + 1].all())
        out = {MARKET_NOW: records_market}
        for p in policies:
            out[p.name] = build_record(p.name, key, book, start, steps[p.name], cfg.env, returns[p.name])
        return names, out, clean

    def _add(self, names, out, clean):
        if not clean:
            self.emit({"type": "log", "message": "Episode discarded: the live book had gaps during it."})
            return
        for name in names:
            self.records.setdefault(name, []).append(out[name])
        self.names = names
        result = make_result(self.cfg, self.records, self.names, with_agent=self.model is not None)
        if self.store is not None:
            self.store.save_eval(result)
        self.state = {**self.state, "episodes_done": len(self.records[MARKET_NOW]), "result": result}

    def run(self):
        next_start = time.time()
        try:
            while not self.stop_event.is_set():
                wait = next_start - time.time()
                if wait > 0:
                    self._set(status="waiting", message="Next episode in %d s" % wait, episode=self.state.get("episode"))
                    if self.stop_event.wait(min(wait, 1.0)):
                        break
                    continue
                next_start = time.time() + max(self.every_s, 0)
                try:
                    self._add(*self.run_episode())
                except Aborted as e:
                    if str(e) == "stopped":
                        break
                    self.emit({"type": "log", "message": "Episode abandoned: %s" % e})
                    self._set(status="waiting", message=str(e))
                self._set(episode=None)
        except Exception:
            self._set(status="error", message=traceback.format_exc())
            self.emit({"type": "log", "message": traceback.format_exc()})
            return
        self._set(status="stopped", message="")

    def start(self):
        self.thread = threading.Thread(target=self.run, name="paper-session", daemon=True)
        self.thread.start()

    def stop(self, timeout=10):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout)
