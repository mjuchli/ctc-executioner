import logging
import copy
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from ctc_executioner.action import Action
from ctc_executioner.action_state import ActionState
from ctc_executioner.order import Order
from ctc_executioner.order_type import OrderType
from ctc_executioner.order_side import OrderSide
from ctc_executioner.feature_type import FeatureType
from ctc_executioner import features
from ctc_executioner.match_engine import FILL_ORIGINAL, IMPACT_STEP

# Where limit prices and the reference price are anchored.
# ANCHOR_ASK: the best ask for both sides (original behaviour). A buy at
#   level 0 then pays the ask, so buys cannot rest passively in the book.
# ANCHOR_OWN_SIDE: the best price on the order's own side (ask for sells,
#   bid for buys), making buys the mirror image of sells.
ANCHOR_ASK = "ask"
ANCHOR_OWN_SIDE = "own_side"
LEVEL_SIZE = 0.1  # $ per level, as in OrderbookState.getPriceAtLevel

# Unit of a price level (with ANCHOR_OWN_SIDE).
# UNIT_USD: $0.10 per level (original, calibrated for BTC at ~$10k in 2018).
# UNIT_BPS: one basis point (0.01 %) of the anchor price per level, so a
#   level means the same at any price.
UNIT_USD = "usd"
UNIT_BPS = "bps"

# How steps are rewarded.
# REWARD_ORIGINAL: per step (avg fill price − reference) × filled share, and at
#   the end (avg price of all fills − reference) once more, which counts the
#   earlier fills twice.
# REWARD_SHORTFALL: every fill earns (price − mid at episode start) × qty /
#   inventory (mirrored for buys), so an episode's rewards sum up to its
#   execution quality (implementation shortfall vs the arrival mid price).
REWARD_ORIGINAL = "original"
REWARD_SHORTFALL = "shortfall"
from ctc_executioner.agent_utils.live_plot_callback import LivePlotCallback

#logging.basicConfig(level=logging.INFO)

class ExecutionEnv(gym.Env):

    def __init__(self):
        self.orderbookIndex = None
        self.actionState = None
        self.execution = None
        self.episode = 0
        self._configure()

    def _generate_Sequence(self, min, max, step):
        """ Generate sequence (that unlike xrange supports float)

        max: defines the sequence maximum
        step: defines the interval
        """
        i = min
        I = []
        while i <= max:
            I.append(i)
            i = i + step
        return I

    def _configure(self,
                   orderbook=None,
                   side=OrderSide.SELL,
                   levels=(-50, 50, 1),
                   T=(0, 100, 10),
                   I=(0, 1, 0.1),
                   lookback=25,
                   bookSize=10,
                   featureType=FeatureType.ORDERS,
                   callbacks = [],
                   fillModel=FILL_ORIGINAL,
                   priceAnchor=ANCHOR_ASK,
                   rewardMode=REWARD_ORIGINAL,
                   levelUnit=UNIT_USD,
                   marketImpact=IMPACT_STEP,
                   priceFeature="ratio",
                   featureRepresentation=None,
                   smoothing="none",
                   smoothingWindow=1,
                   rewardUnit="usd"
                   ):
        self.orderbook = orderbook
        self.side = side
        self.levels = self._generate_Sequence(min=levels[0], max=levels[1], step=levels[2])
        self.action_space = spaces.Discrete(len(self.levels))
        self.T = self._generate_Sequence(min=T[0], max=T[1], step=T[2])
        self.I = self._generate_Sequence(min=I[0], max=I[1], step=I[2])
        self.lookback = lookback # results in (bid|size, ask|size) -> 4*5
        self.bookSize = bookSize
        self.featureType = featureType
        if self.featureType == FeatureType.ORDERS:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2*self.lookback+1, self.bookSize, 2), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.lookback+1, 3), dtype=np.float32)
        self.callbacks = callbacks
        self.fillModel = fillModel
        self.priceAnchor = priceAnchor
        self.rewardMode = rewardMode
        self.levelUnit = levelUnit
        self.marketImpact = marketImpact
        # How book prices appear in observations: "ratio" (price / best ask,
        # original) or "bps" (distance from the best ask in basis points).
        self.priceFeature = priceFeature
        # With a representation (see ctc_executioner.features), observations
        # are built by features.book_features, incl. the smoothing filter;
        # None keeps getBidAskFeatures (original behaviour).
        self.featureRepresentation = featureRepresentation
        self.smoothing = smoothing
        self.smoothingWindow = smoothingWindow
        # Unit of the shortfall reward: "usd" ($ per unit of inventory) or
        # "bps" (basis points of the arrival price).
        self.rewardUnit = rewardUnit
        self.episodeActions = []

    def setOrderbook(self, orderbook):
        self.orderbook = orderbook

    def setSide(self, side):
        self.side = side

    def setLevels(self, min, max, step):
        self.levels = self._generate_Sequence(min=min, max=max, step=step)
        self.action_space = spaces.Discrete(len(self.levels))

    def setT(self, min, max, step):
        self.T = self._generate_Sequence(min=min, max=max, step=step)

    def setI(self, min, max, step):
        self.I = self._generate_Sequence(min=min, max=max, step=step)

    def setLookback(self, lookback):
        self.lookback = lookback
        if self.bookSize is not None:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2*self.lookback+1, self.bookSize, 2), dtype=np.float32)

    def setBookSize(self, bookSize):
        self.bookSize = bookSize
        if self.lookback is not None:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2*self.lookback+1, self.bookSize, 2), dtype=np.float32)



    def _determine_next_inventory(self, execution):
        # The execution's trades accumulate over all steps of the episode, so
        # the remainder is relative to the inventory at the episode start.
        # (Action.getQtyNotExecuted subtracts them from the current step's
        # order size instead, which double counts earlier fills.)
        qty_remaining = self.inventory - execution.getQtyExecuted()
        # TODO: Working with floats requires such an ugly threshold
        if qty_remaining > 0.0000001:
            i_next = qty_remaining
        else:
            i_next = 0.0

        logging.info('Next inventory for execution: ' + str(i_next))
        return i_next

    def _determine_next_time(self, t):
        if t > 0:
            t_next = self.T[self.T.index(t) - 1]
        else:
            t_next = t

        logging.info('Next timestep for execution: ' + str(t_next))
        return t_next

    def _determine_runtime(self, t):
        if t != 0:
            T_index = self.T.index(t)
            runtime = self.T[T_index] - self.T[T_index - 1]
        else:
            runtime = t
        return runtime

    def _get_random_orderbook_state(self):
        return self.orderbook.getRandomState(runtime=max(self.T), min_head=self.history())

    def _anchorPrice(self, orderbookState):
        if self.priceAnchor == ANCHOR_OWN_SIDE and self.side == OrderSide.BUY:
            return orderbookState.getBestBid()
        return orderbookState.getBestAsk()

    def _limitPrice(self, orderbookState, a):
        """Limit price for level a. Positive levels are more aggressive."""
        if self.priceAnchor == ANCHOR_OWN_SIDE:
            anchor = self._anchorPrice(orderbookState)
            step = anchor * 1e-4 if self.levelUnit == UNIT_BPS else LEVEL_SIZE
            if self.side == OrderSide.BUY:
                return anchor + a * step
            return anchor - a * step
        return orderbookState.getPriceAtLevel(self.side, a)

    def _create_execution(self, a):
        runtime = self._determine_runtime(self.actionState.getT())
        orderbookState = self.orderbook.getState(self.orderbookIndex)

        if runtime <= 0.0 or a is None:
            price = None
            ot = OrderType.MARKET
        else:
            price = self._limitPrice(orderbookState, a)
            ot = OrderType.LIMIT

        order = Order(
            orderType=ot,
            orderSide=self.side,
            cty=self.actionState.getI(),
            price=price
        )
        execution = Action(a=a, runtime=runtime)
        execution.fillModel = self.fillModel
        execution.impact = self.marketImpact
        execution.setState(self.actionState)
        execution.setOrder(order)
        execution.setOrderbookState(orderbookState)
        execution.setOrderbookIndex(self.orderbookIndex)
        execution.setReferencePrice(self._anchorPrice(orderbookState))
        return execution

    def _update_execution(self, execution, a):
        runtime = self._determine_runtime(self.actionState.getT())
        orderbookState = self.orderbook.getState(self.orderbookIndex)

        if runtime <= 0.0 or a is None:
            price = None
            ot = OrderType.MARKET
        else:
            price = self._limitPrice(orderbookState, a)
            ot = OrderType.LIMIT

        order = Order(
            orderType=ot,
            orderSide=self.side,
            cty=self.actionState.getI(),
            price=price
        )
        execution.setRuntime(runtime)
        execution.setState(self.actionState)
        execution.setOrder(order)
        execution.setOrderbookState(orderbookState)
        execution.setOrderbookIndex(self.orderbookIndex)
        return execution

    def history(self):
        """Past states an observation reads (lookback plus filter warm-up)."""
        if self.featureRepresentation is None:
            return self.lookback
        return features.history(self.lookback, self.smoothing, self.smoothingWindow)

    def _makeFeature(self, orderbookIndex, qty):
        if self.featureType == FeatureType.ORDERS and self.featureRepresentation is not None:
            return features.book_features(
                self.orderbook, orderbookIndex, self.lookback, qty=self.I[-1], levels=self.bookSize,
                representation=self.featureRepresentation, smoothing=self.smoothing, window=self.smoothingWindow,
            )
        if self.featureType == FeatureType.ORDERS:
            return self.orderbook.getBidAskFeatures(
                state_index=orderbookIndex,
                lookback=self.lookback,
                qty=self.I[-1],#i_next+0.0001,
                normalize=True,
                price=True,
                size=True,
                levels = self.bookSize,
                price_unit=self.priceFeature
            )
        else:
            state = self.orderbook.getState(orderbookIndex)
            return self.orderbook.getHistTradesFeature(
                ts=state.getUnixTimestamp(),
                lookback=self.lookback,
                normalize=False,
                norm_size=qty,
                norm_price=state.getBidAskMid()
            )

    def step(self, action):
        self.episode += 1
        level_index = int(action)
        action = self.levels[action]
        t_before = self.actionState.getT()
        i_before = self.actionState.getI()
        index_before = self.orderbookIndex
        self.episodeActions.append(action)
        if self.execution is None:
            self.execution = self._create_execution(action)
        else:
            self.execution = self._update_execution(self.execution, action)

        logging.info(
            'Created/Updated execution.' +
            '\nAction: ' + str(action) + ' (' + str(self.execution.getOrder().getType()) + ')' +
            '\nt: ' + str(self.actionState.getT()) +
            '\nruntime: ' + str(self.execution.getRuntime()) +
            '\ni: ' + str(self.actionState.getI())
        )
        if self.execution.getRuntime() > 0:
            # The book state of a decision can predate the decision time;
            # match until the next decision time, not runtime after the state.
            decision_clock = self.episodeStartTs + (self.T[-1] - t_before)
            state_ts = self.orderbook.getState(self.orderbookIndex).getTimestamp().timestamp()
            self.execution.setRuntime(self.execution.getRuntime() + decision_clock - state_ts)
        self.execution, counterTrades = self.execution.run(self.orderbook)

        i_next = self._determine_next_inventory(self.execution)
        t_next = self._determine_next_time(self.execution.getState().getT())

        # The next decision happens at a fixed time on the episode clock, with
        # the book as it is at that time. (Continuing from where matching
        # stopped loses up to one state per step, and freezes the clock when
        # decisions are more frequent than book updates.)
        clock = self.episodeStartTs + (self.T[-1] - t_next)
        index_next = max(self.orderbook.getIndexAtTime(clock), self.orderbookIndex)
        feature = self._makeFeature(orderbookIndex=index_next, qty=i_next)
        state_next = ActionState(t_next, i_next, {self.featureType.value: feature})
        # After the final market order (t == 0) nothing can be executed anymore;
        # any remainder then is unexecuted inventory.
        done = state_next.getI() == 0 or t_before == 0
        if self.rewardMode == REWARD_SHORTFALL:
            sign = 1.0 if self.side == OrderSide.SELL else -1.0
            reward = sum(
                sign * (t.getPrice() - self.arrivalPrice) * t.getCty() for t in counterTrades
            ) / self.inventory
            if self.rewardUnit == "bps":
                # Same shortfall in basis points of the arrival price: the
                # scale no longer depends on the price level ($10k vs $74k).
                reward = reward / self.arrivalPrice * 1e4
            volumeRatio = sum(t.getCty() for t in counterTrades) / self.inventory
            if done and self.callbacks is not []:
                for cb in self.callbacks:
                    cb.on_episode_end(self.episode, {'episode_reward': reward, 'episode_actions': self.episodeActions})
                self.episodeActions = []
        elif done:
            reward = self.execution.getReward()
            volumeRatio = 1.0
            if self.callbacks is not []:
                for cb in self.callbacks:
                    cb.on_episode_end(self.episode, {'episode_reward': reward, 'episode_actions': self.episodeActions})
            self.episodeActions = []
        else:
            reward, volumeRatio = self.execution.calculateRewardWeighted(counterTrades, self.I[-1])

        logging.info(
            'Run execution.' +
            '\nTrades: ' + str(len(counterTrades)) +
            '\nReward: ' + str(reward) + ' (Ratio: ' + str(volumeRatio) + ')' +
            '\nDone: ' + str(done)
        )
        index_matched = self.execution.getOrderbookIndex()
        self.orderbookIndex = index_next
        self.actionState = state_next
        terminated = done
        truncated = False
        order = self.execution.getOrder()
        # What happened in this step, for recording and inspection.
        info = {
            "t": t_before,
            "i": i_before,
            "action": level_index,
            "level": action,
            "order_type": order.getType().value,
            "price": order.getPrice(),
            "index_start": index_before,
            "index_end": index_matched,  # last state matched in this step
            "index_next": index_next,  # state of the next decision
            # (price, qty, unix time of the order book state it filled in)
            "fills": [
                (trade.getPrice(), trade.getCty(), trade.getTimeStamp().timestamp())
                for trade in counterTrades
            ],
            "reference_price": self.execution.getReferencePrice(),
            "qty_executed_total": self.execution.getQtyExecuted(),
            "avg_price_total": self.execution.getAvgPrice(),
            "i_next": state_next.getI(),
            "t_next": state_next.getT(),
        }
        # float32: what the network uses (the Apple GPU has no float64).
        return state_next.toArray().astype(np.float32), reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        # options["orderbook_index"] starts the episode at that state instead
        # of a random one, e.g. to evaluate policies on identical episodes.
        index = (options or {}).get("orderbook_index")
        observation = self._reset(t=self.T[-1], i=self.I[-1], orderbookIndex=index)
        info = {"orderbook_index": self.orderbookIndex}
        return observation, info

    def _reset(self, t, i, orderbookIndex=None):
        if orderbookIndex is None:
            orderbookState, orderbookIndex = self._get_random_orderbook_state()
        feature = self._makeFeature(orderbookIndex=orderbookIndex, qty=i)
        state = ActionState(t, i, {self.featureType.value: feature}) #np.array([[t, i]])
        self.execution = None
        self.inventory = i
        self.orderbookIndex = orderbookIndex
        self.episodeStartTs = self.orderbook.getState(orderbookIndex).getTimestamp().timestamp()
        self.arrivalPrice = self.orderbook.getState(orderbookIndex).getBidAskMid()
        self.actionState = state
        return state.toArray().astype(np.float32)

    def render(self):
        pass


# import gym_ctc_executioner
# env = gym.make("ctc-executioner-v0")
# env.reset()
