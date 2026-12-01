from dateutil import parser
from ctc_executioner.order_side import OrderSide

# from order_side import OrderSide
import numpy as np
import random
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from diskcache import Cache
from datetime import datetime
from itertools import islice
import os


class OrderbookEntry(object):

    def __init__(self, price, qty):
        self.price = price
        self.qty = qty

    def __str__(self):
        return str(self.price) + ": " + str(self.qty)

    def __repr__(self):
        return str(self)

    def getPrice(self):
        return self.price

    def getQty(self):
        return self.qty


class OrderbookState(object):

    def __init__(self, tradePrice=0.0, timestamp=None):
        # self.index = None
        self.tradePrice = tradePrice
        self.volume = 0.0
        self.timestamp = timestamp
        self.buyers = []
        self.sellers = []
        self.market = {}

    def __str__(self):
        s = "----------ORDERBOOK STATE----------\n"
        # s = s + "Index: " + str(self.index) + "\n"
        s = s + "DateTime: " + str(self.timestamp) + "\n"
        s = s + "Price: " + str(self.tradePrice) + "\n"
        s = s + "Buyers: " + str(self.buyers) + "\n"
        s = s + "Sellers: " + str(self.sellers) + "\n"
        s = s + "Market Vars: " + str(self.market) + "\n"
        s = s + "----------ORDERBOOK STATE----------\n"
        return s

    def __repr__(self):
        return str(self)

    def setTradePrice(self, tradePrice):
        self.tradePrice = tradePrice

    def getTradePrice(self):
        return self.tradePrice

    def setVolume(self, volume):
        self.volume = volume

    def getVolume(self):
        return self.volume

    def getMarket(self):
        return self.market

    def getMarketVar(self, key):
        return self.market[key]

    def setMarketVar(self, key, value):
        self.market[key] = value

    def addBuyer(self, entry):
        self.buyers.append(entry)

    def addBuyers(self, entries):
        self.buyers.extend(entries)

    def addSeller(self, entry):
        self.sellers.append(entry)

    def addSellers(self, entries):
        self.sellers.extend(entries)

    def getBuyers(self):
        return self.buyers

    def getSellers(self):
        return self.sellers

    def getTimestamp(self):
        return self.timestamp

    def getUnixTimestamp(self):
        return self.getTimestamp().timestamp()

    def getBidAskMid(self):
        firstBuy = self.getBuyers()[0]
        firstSell = self.getSellers()[0]
        return (firstBuy.getPrice() + firstSell.getPrice()) / 2.0

    def getBestAsk(self):
        return self.getSellers()[0].getPrice()

    def getBestBid(self):
        return self.getBuyers()[0].getPrice()

    def getSidePositions(self, side):
        if side == OrderSide.BUY:
            return self.getBuyers()
        elif side == OrderSide.SELL:
            return self.getSellers()

    def getBasePrice(self, side):
        return self.getSidePositions(side)[0].getPrice()

    def getPriceAtLevel(self, side, level):
        """Returns price at a certain level of the orderbook.
        In case not enough levels are present in the orderbook, we assume
        linear price increase (seller side) / decrease (buyer side) for the
        following levels.
        """
        positions = self.getSidePositions(side)
        delta = 0.1  # 10 cents
        # delta = 0.0001 * self.getBestAsk()  # 1 basis point
        if side == OrderSide.BUY:
            # print("level: " + str(level) + ", price: " + str(self.getBestAsk()) + " -> " + str(level * delta) + " -> " + str(self.getBestAsk() + level * delta))
            return self.getBestAsk() + level * delta
        else:
            # print("level: " + str(level) + ", price: " + str(self.getBestAsk()) + " -> " + str(level * delta) + " -> " + str(self.getBestAsk() - level * delta))
            return self.getBestAsk() - level * delta

        # level = abs(level)
        # if level < len(positions):
        #     return positions[level].getPrice()
        #
        # # Estimate subsequent levels
        # derivative_price = np.mean(np.gradient([x.getPrice() for x in positions]))
        # missingLevels = level - len(positions)
        # priceEnd = positions[-1].getPrice()
        # priceEstimated = priceEnd + missingLevels * derivative_price
        # return priceEstimated


class Orderbook(object):

    # Bump when the way books are built from events changes, so that stale
    # cached books are not reused.
    CACHE_VERSION = 2

    # Trade timestamps in the event files lag the book events by one hour.
    TRADE_TS_OFFSET = 3600

    def __init__(self, extraFeatures=False):
        self.cache = Cache("/tmp/ctc-executioner")
        self.dictBook = None
        self.trades = []
        self.states = []
        self.extraFeatures = extraFeatures
        self.tmp = {}

    @property
    def dictBook(self):
        return self._dictBook

    @dictBook.setter
    def dictBook(self, d):
        # Derived lookups are rebuilt lazily. Assign a new dict rather than
        # mutating dictBook in place, otherwise they go stale.
        self._dictBook = d
        self._dictStates = None
        self._topLevels = {}

    @property
    def trades(self):
        return self._trades

    @trades.setter
    def trades(self, trades):
        self._trades = trades
        self._tradeTs = None

    def __str__(self):
        s = ""
        i = 1
        for state in self.states:
            s = s + "State " + str(i) + "\n"
            s = s + "-------" + "\n"
            s = s + str(state)
            s = s + "\n\n"
            i = i + 1
        return s

    def __repr__(self):
        return str(self)

    def addState(self, state):
        self.states.append(state)

    def addStates(self, states):
        self.states.extend(states)

    def getStates(self):
        return self.states

    def getState(self, index):
        if len(self.states) <= index:
            raise Exception("Index out of orderbook state.")
        return self.states[index]

    def getIndexAtTime(self, ts):
        """Index of the last state at or before unix time ts, i.e. the book as
        it was at that time (0 if ts is before the first state)."""
        key = (id(self.states), len(self.states))
        if getattr(self, "_stateTsKey", None) != key:
            self._stateTs = np.array([s.getTimestamp().timestamp() for s in self.states])
            self._stateTsKey = key
        return max(0, int(np.searchsorted(self._stateTs, ts, side="right")) - 1)

    def getDictState(self, index):
        if len(self.dictBook) <= index:
            raise Exception("Index out of orderbook state.")
        if self._dictStates is None:
            self._dictStates = list(self.dictBook.values())
        return self._dictStates[index]

    def summary(self):
        """Prints a summary of the characteristics of the order book"""
        nrStates = len(self.getStates())
        duration = (
            self.getState(-1).getTimestamp() - self.getState(0).getTimestamp()
        ).total_seconds()
        statesPerSecond = nrStates / duration

        i = 0
        s = self.getState(0)
        priceChanges = []
        while i < nrStates - 1:
            i = i + 1
            s_next = self.getState(i)
            if (s_next.getTimestamp() - s.getTimestamp()).total_seconds() < 1.0:
                continue
            else:
                priceChanges.append((s.getTradePrice(), s_next.getTradePrice()))
                s = s_next
        rateOfPriceChange = np.mean([abs(x[0] - x[1]) for x in priceChanges])

        print("Number of states: " + str(nrStates))
        print("Duration: " + str(duration))
        print("States per second: " + str(statesPerSecond))
        print("Change of price per second: " + str(rateOfPriceChange))

    def getOffsetHead(self, offset):
        """The index (from the beginning of the list) of the first state past
        the given offset in seconds.
        For example, if offset=3 with 10 states availble, whereas for
        simplicity every state has 1 second diff, then the resulting index
        would be the one marked with 'i':

        |x|x|x|i|_|_|_|_|_|_|

        As a result, the elements marked with 'x' are not meant to be used.
        """
        if offset == 0:
            return 0

        states = self.getStates()
        startState = states[0]
        offsetIndex = 0
        consumed = 0.0
        while consumed < offset and offsetIndex < len(states) - 1:
            offsetIndex = offsetIndex + 1
            state = states[offsetIndex]
            consumed = (
                state.getTimestamp() - startState.getTimestamp()
            ).total_seconds()

        if consumed < offset:
            raise Exception(
                "Not enough data for offset. Found states for "
                + str(consumed)
                + " seconds, required: "
                + str(offset)
            )

        return offsetIndex

    def getOffsetTail(self, offset):
        """The index (from the end of the list) of the first state past
        the given offset in seconds.
        For example, if offset=3 with 10 states availble, whereas for
        simplicity every state has 1 second diff, then the resulting index
        would be the one marked with 'i':

        |_|_|_|_|_|_|i|x|x|x|

        As a result, the elements marked with 'x' are not meant to be used.
        """
        states = self.getStates()
        if offset == 0:
            return len(states) - 1

        offsetIndex = len(states) - 1
        startState = states[offsetIndex]
        consumed = 0.0
        while consumed < offset and offsetIndex > 0:
            offsetIndex = offsetIndex - 1
            state = states[offsetIndex]
            consumed = (
                startState.getTimestamp() - state.getTimestamp()
            ).total_seconds()

        if consumed < offset:
            raise Exception(
                "Not enough data for offset. Found states for "
                + str(consumed)
                + " seconds, required: "
                + str(offset)
            )

        return offsetIndex

    def getRandomState(self, runtime, min_head=10):
        offsetTail = self.tmp.get("offset_tail_" + str(runtime), None)
        if offsetTail is None:
            offsetTail = self.getOffsetTail(offset=runtime)
            self.tmp["offset_tail_" + str(runtime)] = offsetTail

        index = random.choice(range(min_head, offsetTail))
        return self.getState(index), index

    def createArtificial(self, config):
        """Creates an artificial order book

        Args:
            config (dict): configuration variables

        Example:
            config = {
                'startPrice': 10010.0,
                'endPrice': 10000.0, # Optional
                'priceFunction': lambda p0, s, samples: p0 + 10 * np.sin(2*np.pi*10 * (s/samples)), # Optional
                'levels': 25,
                'qtyPosition' : 1.0,
                'startTime': datetime.datetime.now(),
                'duration': datetime.timedelta(seconds=100),
                'interval': datetime.timedelta(seconds=10),
            }

        """
        startPrice = config["startPrice"]
        endPrice = config.get("endPrice")
        priceFunction = config.get("priceFunction")
        levels = config["levels"]
        qtyPosition = config["qtyPosition"]
        startTime = config["startTime"]
        duration = config["duration"]
        interval = config["interval"]
        steps = duration / interval

        steps = int(steps + 1)
        if endPrice is not None:
            gradient = (endPrice - startPrice) / (steps - 1)
            prices = [startPrice + i * gradient for i in range(steps)]
        elif priceFunction is not None:
            prices = [priceFunction(startPrice, i, steps) for i in np.arange(steps)]
        else:
            raise Exception('Define "endPrice" or "priceFunction"')

        times = [startTime + i * interval for i in range(steps)]
        for i in range(steps):
            p = prices[i]
            t = times[i]
            # bps = 0.0001 * p
            bps = 0.1  # 10 cents
            asks = [
                OrderbookEntry(price=(p + i * bps), qty=qtyPosition)
                for i in range(levels)
            ]
            bids = [
                OrderbookEntry(price=(p - (i + 1) * bps), qty=qtyPosition)
                for i in range(levels)
            ]
            s = OrderbookState(tradePrice=p, timestamp=t)
            s.addBuyers(bids)
            s.addSellers(asks)
            self.addState(s)
        self.generateDict()

    def generateDict(self):
        """(Re)Generates dictBook.

        This is particularly required for artifically created books or books
        loaded other than from the events source.
        """

        d = {}
        for state in self.getStates():
            bids = {}
            asks = {}
            for x in state.getBuyers():
                bids[x.getPrice()] = x.getQty()

            for x in state.getSellers():
                asks[x.getPrice()] = x.getQty()

            ts = state.getTimestamp().timestamp()
            d[ts] = {"bids": bids, "asks": asks}

        assert len(d) == len(self.getStates())
        self.dictBook = d

    def loadFromFile(self, file):
        import csv

        with open(file, "rt") as tsvin:
            tsvin = csv.reader(tsvin, delimiter="\t")
            for row in tsvin:
                p = float(row[1])
                vol = float(row[2])
                b1 = float(row[3])
                b2 = float(row[4])
                b3 = float(row[5])
                b4 = float(row[6])
                b5 = float(row[7])
                a1 = float(row[8])
                a2 = float(row[9])
                a3 = float(row[10])
                a4 = float(row[11])
                a5 = float(row[12])
                bq1 = float(row[13])
                bq2 = float(row[14])
                bq3 = float(row[15])
                bq4 = float(row[16])
                bq5 = float(row[17])
                aq1 = float(row[18])
                aq2 = float(row[19])
                aq3 = float(row[20])
                aq4 = float(row[21])
                aq5 = float(row[22])
                dt = parser.parse(row[24])  # trade timestamp as reference
                buyers = [
                    OrderbookEntry(b1, bq1),
                    OrderbookEntry(b2, bq2),
                    OrderbookEntry(b3, bq3),
                    OrderbookEntry(b4, bq4),
                    OrderbookEntry(b5, bq5),
                ]
                sellers = [
                    OrderbookEntry(a1, aq1),
                    OrderbookEntry(a2, aq2),
                    OrderbookEntry(a3, aq3),
                    OrderbookEntry(a4, aq4),
                    OrderbookEntry(a5, aq5),
                ]
                s = OrderbookState(tradePrice=p, timestamp=dt)
                s.addBuyers(buyers)
                s.addSellers(sellers)
                s.setVolume(vol)
                # Hand made features
                if self.extraFeatures:
                    mean60 = float(row[26])
                    vol60 = float(row[27])
                    std60 = float(row[28])
                    s.setMarketVar("mean60", mean60)
                    s.setMarketVar("vol60", vol60)
                    s.setMarketVar("std60", std60)

                self.addState(s)

    def loadFromBitfinexFile(self, file):
        import csv
        import json

        with open(file, "rt") as tsvin:
            tsvin = csv.reader(tsvin, delimiter="\t")
            for row in tsvin:
                priceBid = float(row[1])
                priceAsk = float(row[2])
                volumeBid = float(row[3])
                volumeAsk = float(row[4])
                volume = float(row[5])
                bids = json.loads(row[6])
                asks = json.loads(row[7])
                timestamp = parser.parse(row[8])

                buyers = [
                    OrderbookEntry(price=float(x["price"]), qty=float(x["amount"]))
                    for x in bids
                ]
                sellers = [
                    OrderbookEntry(price=float(x["price"]), qty=float(x["amount"]))
                    for x in asks
                ]

                s = OrderbookState(tradePrice=priceAsk, timestamp=timestamp)
                s.addBuyers(buyers)
                s.addSellers(sellers)
                s.setVolume(volume)
                if self.extraFeatures:
                    s.setMarketVar(key="volumeBid", value=volumeBid)
                    s.setMarketVar(key="volumeAsk", value=volumeAsk)
                self.addState(s)

    @staticmethod
    def generateDictFromEvents(events_pd):
        """Generates dictionary based order book.

        Book events carry the new total size at a price level, a size of 0
        removes the level. Trades are skipped. One snapshot is taken per
        timestamp, after the last event at that timestamp.

        dict :: {timestamp: state}
        state :: {'bids': {price: size}, 'asks': {price, size}}
        """
        bids = {}
        asks = {}
        orderbook = {}
        pending_ts = None
        events = zip(
            events_pd["ts"].tolist(),
            events_pd["size"].tolist(),
            events_pd["price"].tolist(),
            events_pd["is_bid"].tolist(),
            events_pd["is_trade"].tolist(),
        )
        for ts, size, price, is_bid, is_trade in events:
            if is_trade:
                continue

            side = bids if is_bid else asks
            if size == 0.0 and price not in side:
                # Removal of a level that is not in the book: no change.
                continue

            # Only book changes take snapshots, and the book does not change
            # between the last change at a timestamp and the next change, so
            # snapshotting the previous timestamp before applying a change at
            # a new one is equivalent to snapshotting after every event.
            if pending_ts is not None and ts != pending_ts:
                orderbook[pending_ts] = {"bids": dict(bids), "asks": dict(asks)}
            pending_ts = ts

            if size == 0.0:
                del side[price]
            else:
                side[price] = size

        if pending_ts is not None:
            orderbook[pending_ts] = {"bids": dict(bids), "asks": dict(asks)}
        return orderbook

    def loadFromDict(self, d):
        """Appends a state for every entry of the dict book and sets the dict
        book to the entries used.

        Entries without bids or without asks are dropped from both, so state i
        and dict book entry i always describe the same point in time.
        """
        kept = {}
        skip = 0
        for ts, state in d.items():
            if not state["bids"] or not state["asks"]:
                skip = skip + 1
                continue
            bids = sorted(state["bids"].items(), reverse=True)
            asks = sorted(state["asks"].items())
            s = OrderbookState(
                tradePrice=asks[0][0],  # best ask, as for artificial books
                timestamp=datetime.fromtimestamp(ts),
            )
            s.addBuyers([OrderbookEntry(price=float(p), qty=float(q)) for p, q in bids])
            s.addSellers([OrderbookEntry(price=float(p), qty=float(q)) for p, q in asks])
            s.setVolume(0.0)
            self.addState(s)
            kept[ts] = state
        print("Skipped dict entries: " + str(skip))
        self.dictBook = kept

    def loadFromEventsFrame(self, events_pd):
        self.dictBook = Orderbook.generateDictFromEvents(events_pd)
        self.loadFromDict(self.dictBook)
        self.trades = Orderbook.generateTradesFromEvents(events_pd)

    @staticmethod
    def generateTradesFromEvents(events_pd):
        """Generates the list of historical trades, sorted by timestamp.
        Trades sharing a timestamp keep their event order.

        list :: [trade]
        trade :: {'ts': float, 'price': float, 'size': float, 'side': int}
        side :: 0 (OrderSide.BUY) or 1 (OrderSide.SELL)
        """
        t = events_pd[events_pd["is_trade"].astype(bool)]
        order = np.argsort(t["ts"].to_numpy(), kind="stable")
        trades = zip(
            t["ts"].to_numpy()[order].tolist(),
            t["price"].to_numpy()[order].tolist(),
            t["size"].to_numpy()[order].tolist(),
            t["is_bid"].to_numpy()[order].tolist(),
        )
        return [
            {"ts": ts, "price": price, "size": size, "side": 0 if is_bid else 1}
            for ts, price, size, is_bid in trades
        ]

    def loadFromEvents(
        self,
        file,
        cols=["ts", "seq", "size", "price", "is_bid", "is_trade", "ttype"],
        clean=50,
    ):
        print("Attempt to load from cache.")
        stat = os.stat(file)
        key = "%s.v%d.%d.%d.%d" % (
            file, Orderbook.CACHE_VERSION, stat.st_mtime_ns, stat.st_size, clean
        )
        o = self.cache.get(key)
        if o is not None:
            print("Order book in cache. Load...")
            self.states = o["states"]
            self.dictBook = o["dictBook"]
            self.trades = o["trades"]
        else:
            print("Order book not in cache. Read from file...")
            events = pd.read_table(file, sep="\t", names=cols, index_col="seq")
            # Many events share a seq, a stable sort keeps their file order.
            self.loadFromEventsFrame(events.sort_index(kind="stable"))
            # We remove the first few states as they are lacking bids and asks
            self.states = self.states[clean:]
            self.dictBook = dict(islice(self.dictBook.items(), clean, None))
            # Store in cache
            print("Cache order book")
            self.cache.set(
                key,
                {"states": self.states, "dictBook": self.dictBook, "trades": self.trades},
            )

    def plot(self, show_bidask=False, max_level=-1, show=True):
        import matplotlib.pyplot as plt

        plt.figure(figsize=(24, 18))
        plt.tick_params(axis="both", which="major", labelsize=25)
        plt.tick_params(axis="both", which="minor", labelsize=25)
        price = [x.getBidAskMid() for x in self.getStates()]
        times = [x.getTimestamp() for x in self.getStates()]
        plt.plot(times, price)
        if show_bidask:
            buyer = [x.getBuyers()[max_level].getPrice() for x in self.getStates()]
            seller = [x.getSellers()[max_level].getPrice() for x in self.getStates()]
            plt.plot(times, buyer)
            plt.plot(times, seller)
        if show == True:
            plt.show()
        else:
            return plt

    def createFeatures(self):
        volumes = np.array([x.getVolume() for x in self.getStates()])
        scaler = MinMaxScaler(feature_range=(0, 5))
        volumesScaled = scaler.fit_transform(volumes.reshape(-1, 1))
        volumesScaled = volumesScaled.flatten().tolist()
        volumesRelative = list(map(round, volumesScaled))
        i = 0
        for state in self.getStates():
            state.setMarketVar("volumeRelativeTotal", volumesRelative[i])
            i = i + 1

    @staticmethod
    def _topLevelsOf(bids, asks, levels):
        """The best `levels` bids (price descending) and asks (price
        ascending) as (n, 2) arrays of [price, size]."""

        def toArray(d, descending):
            prices = np.fromiter(d.keys(), dtype=np.float64, count=len(d))
            sizes = np.fromiter(d.values(), dtype=np.float64, count=len(d))
            order = np.argsort(prices, kind="stable")
            if descending:
                order = order[::-1]
            order = order[:levels]
            return np.column_stack((prices[order], sizes[order]))

        return toArray(bids, descending=True), toArray(asks, descending=False)

    @staticmethod
    def _bidAskFeature(bids, asks, qty, normalize, levels, price_unit="ratio"):
        """Shape (2, levels, 2) feature from the arrays of _topLevelsOf."""
        if normalize is True:
            assert qty is not None
            if asks.shape[0] == 0:
                raise ValueError("Cannot normalize by best ask without asks.")
            bestAsk = asks[0, 0]
            if price_unit == "bps":
                # Distance from the best ask in basis points: 0 = best ask,
                # about −1 = best bid on a tight market. Price / best ask
                # (the "ratio") is ~1.0 ± 0.0002 at today's prices, which a
                # network cannot tell apart.
                bids = np.column_stack(((bids[:, 0] / bestAsk - 1.0) * 1e4, bids[:, 1] / qty))
                asks = np.column_stack(((asks[:, 0] / bestAsk - 1.0) * 1e4, asks[:, 1] / qty))
            else:
                bids = np.column_stack((bids[:, 0] / bestAsk, bids[:, 1] / qty))
                asks = np.column_stack((asks[:, 0] / bestAsk, asks[:, 1] / qty))

        # Missing levels are zero filled.
        feature = np.zeros((2, levels, 2), dtype=np.float64)
        feature[0, : bids.shape[0]] = bids
        feature[1, : asks.shape[0]] = asks
        return feature

    @staticmethod
    def _featureColumns(price, size):
        assert price is True or size is True
        if price is True and size is True:
            return [0, 1]
        return [0] if price is True else [1]

    def getBidAskFeature(
        self, bids, asks, qty=None, price=True, size=True, normalize=False, levels=20, price_unit="ratio"
    ):
        """Creates feature to represent bids and asks.

        The prices and sizes of the bids and asks are normalized by the provided
        (naturally current) bestAsk and the provided quantity respectively.

        Shape: (2, levels, count(features)), whereas features can be [price, size]
        [
            [
                [bid_price  bid_size]
                [...        ...     ]
            ]
            [
                [ask_price  ask_size]
                [...        ...     ]
            ]
        ]

        With only one of price or size the last axis is dropped: (2, levels).
        """
        columns = Orderbook._featureColumns(price, size)
        bids, asks = Orderbook._topLevelsOf(bids, asks, levels)
        feature = Orderbook._bidAskFeature(bids, asks, qty, normalize, levels, price_unit)
        if len(columns) == 2:
            return feature
        return feature[:, :, columns[0]]

    def _topLevelsAt(self, index, levels):
        """_topLevelsOf for the state at index, cached as states don't change."""
        key = (index, levels)
        top = self._topLevels.get(key)
        if top is None:
            state = self.getDictState(index)
            top = Orderbook._topLevelsOf(state["bids"], state["asks"], levels)
            self._topLevels[key] = top
        return top

    def getBidAskFeatures(
        self,
        state_index,
        lookback,
        qty=None,
        price=True,
        size=True,
        normalize=True,
        levels=20,
        price_unit="ratio",
    ):
        """Creates feature to represent bids and asks with a lookback of previous states.

        Covers the states state_index - lookback + 1 up to state_index, oldest
        first, two rows (bids, asks) per state.

        Shape: (2*lookback, levels, count(features))
        """
        assert state_index >= lookback
        columns = Orderbook._featureColumns(price, size)

        features = np.zeros((2 * lookback, levels, len(columns)), dtype=np.float64)
        for i in range(lookback):
            bids, asks = self._topLevelsAt(state_index - i, levels)
            feature = Orderbook._bidAskFeature(bids, asks, qty, normalize, levels, price_unit)
            features[2 * (lookback - 1 - i) : 2 * (lookback - i)] = feature[:, :, columns]

        return features

    def get_hist_trades(self, ts, lookback=20):
        """The last `lookback` trades at or before ts, most recent first."""
        if self._tradeTs is None:
            self._tradeTs = np.array([t["ts"] for t in self.trades], dtype=np.float64)
        end = int(
            np.searchsorted(self._tradeTs, ts - Orderbook.TRADE_TS_OFFSET, side="right")
        )
        return self.trades[max(0, end - lookback) : end][::-1]

    def getHistTradesFeature(
        self, ts, lookback=20, normalize=True, norm_price=None, norm_size=None
    ):
        """Shape: (count(trades), 3) of [price, size, side], most recent first."""
        trades = self.get_hist_trades(ts, lookback=lookback)
        arr = np.array(
            [[t["price"], t["size"], t["side"]] for t in trades], dtype=np.float64
        ).reshape(-1, 3)
        if normalize:
            arr = np.column_stack(
                (arr[:, 0] / norm_price, arr[:, 1] / norm_size, arr[:, 2])
            )
        return arr
