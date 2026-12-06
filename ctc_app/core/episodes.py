"""Running and recording execution episodes.

An episode record is a plain dict (JSON serializable) with everything needed
to understand what happened: where the episode started, every order placed,
every fill, and how good the execution was compared to the mid price at the
start. Training, evaluation and the replay view all use this format.
"""

import gymnasium as gym
import numpy as np

from ctc_executioner.match_engine import MatchEngine
from ctc_executioner.order import Order
from ctc_executioner.order_side import OrderSide
from ctc_executioner.order_type import OrderType
from gym_ctc_executioner.envs.execution_env import ANCHOR_OWN_SIDE, ExecutionEnv

MARKET_NOW = "Market order now"
RANDOM = "Random levels"
AGENT = "Agent"
LEGACY_AGENT = "Agent (DQN)"  # name in results saved before 2026-12-03


LEVEL_SIZE = 0.1  # $ per price level in "usd" units, see ExecutionEnv._limitPrice


def anchor_name(side):
    """Limit prices are relative to the best price on the order's own side."""
    return "ask" if side == "SELL" else "bid"


def level_offset(side, level, unit="usd"):
    """Limit price relative to the anchor (best ask for sells, best bid for
    buys), in $ ("usd") or bps ("bps"). Positive levels are more aggressive:
    lower for sells, higher for buys."""
    return (-level if side == "SELL" else level) * (LEVEL_SIZE if unit == "usd" else 1)


def limit_policy_name(side, level, unit="usd"):
    """Plain-words name of a fixed-level strategy, e.g. "Sell 10 bps above
    ask, then market (passive)". Avoids signs: a + means a higher price for
    the name's reader but a more aggressive level in the settings."""
    verb, anchor = ("Sell", "ask") if side == "SELL" else ("Buy", "bid")
    if level == 0:
        return "%s at the %s, then market" % (verb, anchor)
    offset = level_offset(side, level, unit)
    amount = "%d bps" % abs(offset) if unit == "bps" else "$%.2f" % abs(offset)
    where = "above" if offset > 0 else "below"
    kind = "aggressive" if level > 0 else "passive"
    return "%s %s %s %s, then market (%s)" % (verb, amount, where, anchor, kind)


def make_env(env_cfg, book=None):
    """An ExecutionEnv configured from an EnvConfig."""
    env = ExecutionEnv()
    env._configure(
        orderbook=book,
        side=OrderSide[env_cfg.side],
        levels=(env_cfg.level_min, env_cfg.level_max, env_cfg.level_step),
        T=(0, env_cfg.horizon, env_cfg.step_seconds),
        # A single step avoids float accumulation: the inventory is exact.
        I=(0, env_cfg.inventory, env_cfg.inventory),
        lookback=env_cfg.lookback,
        bookSize=env_cfg.book_size,
        fillModel=env_cfg.fill_model,
        priceAnchor=ANCHOR_OWN_SIDE,
        rewardMode=env_cfg.reward,
        levelUnit=env_cfg.level_unit,
        marketImpact=env_cfg.market_impact,
        priceFeature="bps",
        featureRepresentation=env_cfg.features,
        smoothing=env_cfg.smoothing,
        smoothingWindow=env_cfg.smoothing_window,
        rewardUnit="bps",  # simulator version 4
    )
    return env


def execution_quality(side, avg_price, mid):
    """Price improvement over the mid at the start, per unit. Positive is
    better: sold above / bought below the mid."""
    if side == "SELL":
        return avg_price - mid
    return mid - avg_price


def build_record(policy, book_key, book, start_index, steps, env_cfg, env_return):
    """Episode record from the env step infos (see ExecutionEnv.step)."""
    start = book.getState(start_index)
    mid = start.getBidAskMid()
    fills = [fill for step in steps for fill in step["fills"]]
    qty = sum(f[1] for f in fills)
    avg = sum(f[0] * f[1] for f in fills) / qty if qty > 0 else 0.0
    quality = execution_quality(env_cfg.side, avg, mid) if qty > 0 else 0.0
    last = steps[-1] if steps else None
    used_market = bool(steps) and steps[-1]["order_type"] == OrderType.MARKET.value
    market_qty = sum(f[1] for f in steps[-1]["fills"]) if used_market else 0.0
    return {
        "policy": policy,
        "file": book_key,
        "start_index": start_index,
        "end_index": last["index_end"] if last else start_index,
        "start_time": start.getTimestamp().isoformat(sep=" ", timespec="milliseconds"),
        "start_ts": start.getTimestamp().timestamp(),
        "horizon": env_cfg.horizon,
        "side": env_cfg.side,
        "inventory": env_cfg.inventory,
        "best_bid": start.getBestBid(),
        "best_ask": start.getBestAsk(),
        "anchor": start.getBestAsk() if env_cfg.side == "SELL" else start.getBestBid(),
        "mid": mid,
        "steps": steps,
        "qty_executed": qty,
        "qty_unexecuted": env_cfg.inventory - qty,
        "qty_market": market_qty,
        "avg_price": avg,
        "quality": quality,
        "quality_bps": 1e4 * quality / mid,
        "quality_total": quality * qty,
        "env_return": env_return,
    }


class Policy:
    name = "policy"

    def reset(self):
        pass

    def act(self, env, obs):
        raise NotImplementedError


class FixedLevelPolicy(Policy):
    def __init__(self, level, side, unit="usd"):
        self.level = level
        self.name = limit_policy_name(side, level, unit)

    def act(self, env, obs):
        return env.levels.index(self.level)


class RandomPolicy(Policy):
    name = RANDOM

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, env, obs):
        return int(self.rng.integers(len(env.levels)))


class ModelPolicy(Policy):
    name = AGENT

    def __init__(self, model):
        self.model = model

    def act(self, env, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def run_episode(env, policy, book_key, book, start_index, env_cfg):
    env.setOrderbook(book)
    obs, _ = env.reset(options={"orderbook_index": start_index})
    policy.reset()
    steps = []
    env_return = 0.0
    done = False
    while not done:
        obs, reward, done, _, info = env.step(policy.act(env, obs))
        info = dict(info, reward=float(reward))
        steps.append(info)
        env_return += float(reward)
    return build_record(policy.name, book_key, book, start_index, steps, env_cfg, env_return)


def run_market_now(book_key, book, start_index, env_cfg):
    """The whole inventory as a market order at the episode start, matched
    with the same engine the environment uses for its final market order."""
    side = OrderSide[env_cfg.side]
    order = Order(orderType=OrderType.MARKET, orderSide=side, cty=env_cfg.inventory)
    trades, _, end = MatchEngine(book, index=start_index).matchOrder(order, seconds=0)
    start = book.getState(start_index)
    step = {
        "t": env_cfg.horizon,
        "i": env_cfg.inventory,
        "action": None,
        "level": None,
        "order_type": OrderType.MARKET.value,
        "price": None,
        "index_start": start_index,
        "index_end": start_index,
        "fills": [(t.getPrice(), t.getCty(), t.getTimeStamp().timestamp()) for t in trades],
        "reference_price": start.getBestAsk() if env_cfg.side == "SELL" else start.getBestBid(),
        "reward": 0.0,
    }
    return build_record(MARKET_NOW, book_key, book, start_index, [step], env_cfg, env_return=0.0)


class EpisodeRecorder(gym.Wrapper):
    """Records every episode the wrapped ExecutionEnv runs (e.g. in training).

    Before every reset a book is drawn from books, weighted by its usable
    episode starts, so training covers all selected files.
    """

    def __init__(self, env, books, env_cfg, policy_name, rng):
        super().__init__(env)
        self.books = books
        self.env_cfg = env_cfg
        self.policy_name = policy_name
        self.rng = rng
        self.completed = []
        self.completed_first_obs = []  # observation at each completed episode's start
        self._steps = None
        from ctc_app.core.datasets import count_episode_starts

        keys = sorted(books)
        sizes = [count_episode_starts(books[k], env_cfg.horizon, env_cfg.history()) for k in keys]
        if sum(sizes) == 0:
            raise ValueError("No training file has enough data for the horizon and lookback.")
        self._keys = keys
        self._weights = np.array(sizes, dtype=float) / sum(sizes)

    def reset(self, **kwargs):
        key = self._keys[int(self.rng.choice(len(self._keys), p=self._weights))]
        self._key = key
        self.env.unwrapped.setOrderbook(self.books[key])
        obs, info = self.env.reset(**kwargs)
        self._first_obs = obs
        self._start = info["orderbook_index"]
        self._steps = []
        self._return = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps.append(dict(info, reward=float(reward)))
        self._return += float(reward)
        if terminated or truncated:
            self.completed_first_obs.append(self._first_obs)
            self.completed.append(
                build_record(
                    self.policy_name, self._key, self.books[self._key], self._start,
                    self._steps, self.env_cfg, self._return,
                )
            )
        return obs, reward, terminated, truncated, info
