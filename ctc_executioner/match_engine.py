from ctc_executioner.trade import Trade
from ctc_executioner.order import Order
from ctc_executioner.order_type import OrderType
from ctc_executioner.order_side import OrderSide
import copy
import logging
import numpy as np


# How limit orders are filled over the states of a matching period.
#
# FILL_ORIGINAL: every state is matched as if the order had just arrived.
#   A resting order is filled at the (better) prices of the book levels that
#   cross it, and the same liquidity can fill it again in every later state.
# FILL_REALISTIC: only the state the order is placed in fills at book prices
#   (the order takes liquidity). In later states the order rests in the book,
#   so crossing liquidity fills it at its limit price. Liquidity used in a
#   matching period is not available again in that period.
FILL_ORIGINAL = "original"
FILL_REALISTIC = "realistic"

# Market impact of our own fills (FILL_REALISTIC only): how long liquidity we
# took stays unavailable. The recorded book never reflects our trades, so
# without this the same volume can fill us again.
# IMPACT_EPISODE: for the rest of the episode. A level counts again only with
#   the volume the recorded book shows beyond what we took (conservative).
# IMPACT_STEP: within one matching period (decision step) only.
# IMPACT_NONE: never; our fills do not deplete the book (no market impact).
IMPACT_EPISODE = "episode"
IMPACT_STEP = "step"
IMPACT_NONE = "none"

# Quantities below this are floating point residue (e.g. 1.0 - 8 * 0.1),
# not something an exchange would fill.
QTY_EPSILON = 1e-12


class MatchEngine(object):

    def __init__(self, orderbook, index=0, maxRuntime=100, fillModel=FILL_ORIGINAL, impact=IMPACT_STEP):
        self.orderbook = orderbook
        self.index = index
        self.maxRuntime = maxRuntime
        self.fillModel = fillModel
        self.impact = impact
        self.matches = set()
        self.recordMatches = False
        self._state_cache = {}  # Cache for orderbook states

    def _removePosition(self, side, price, qty):
        if self.recordMatches == True:
            self.matches.add((side, price, qty))

    def _isRemoved(self, side, price, qty):
        return (side, price, qty) in self.matches

    def setIndex(self, index):
        self.index = index
        self._state_cache.clear()  # Clear cache when index changes

    def matchLimitOrder(self, order, orderbookState):
        """
        Attempts to match a limit Order in an order book state.

        Parameters
        ----------
        order : Order
            Order defines the will to buy or sell under certain conditions.
        orderbookState : OrderbookState
            The state of the order book to attempt matching the provided order

        Returns
        -------
        [Trades]
            A list of the resulted trades resulted during the matching process.
        """
        if order.getSide() == OrderSide.BUY:
            bookSide = orderbookState.getSellers()
        else:
            bookSide = orderbookState.getBuyers()

        partialTrades = []
        remaining = order.getCty()
        sidePosition = 0
        orderPrice = order.getPrice()

        # Check if position matches price condition directly in loop
        while len(bookSide) > sidePosition and remaining > 0.0:
            p = bookSide[sidePosition]
            price = p.getPrice()

            # Check price matching condition
            if order.getSide() == OrderSide.BUY:
                if price > orderPrice:
                    break  # No more matching prices
            else:  # SELL
                if price < orderPrice:
                    break  # No more matching prices

            qty = p.getQty()

            # skip if position was already matched
            if self._isRemoved(side=order.getSide(), price=price, qty=qty):
                continue

            if not partialTrades and qty >= order.getCty():
                logging.debug("Full execution: " + str(qty) + " pcs available")
                t = Trade(
                    orderSide=order.getSide(),
                    orderType=OrderType.LIMIT,
                    cty=remaining,
                    price=price,
                    timestamp=orderbookState.getTimestamp(),
                )
                # self._removePosition(side=order.getSide(), price=price, qty=qty)
                return [t]
            else:
                logging.debug("Partial execution: " + str(qty) + " pcs available")
                executed_qty = min(qty, remaining)
                t = Trade(
                    orderSide=order.getSide(),
                    orderType=OrderType.LIMIT,
                    cty=executed_qty,
                    price=price,
                    timestamp=orderbookState.getTimestamp(),
                )
                partialTrades.append(t)
                # self._removePosition(side=order.getSide(), price=price, qty=qty)
                sidePosition = sidePosition + 1
                remaining = (
                    remaining - executed_qty
                )  # Fix: subtract executed quantity, not full qty

                if sidePosition == len(bookSide) - 1:
                    # At this point there is no more liquidity in this state of the order
                    # book (data) but the order price might actually be still higher than
                    # what was available. For convenience sake we assume that there would
                    # be liquidity in the subsequent levels above.
                    # Therefore we linearly interpolate and place fake orders from
                    # imaginary traders in the book with an increased price (according to
                    # derivative) and similar qty.
                    average_qty = np.mean([x.getCty() for x in partialTrades])
                    logging.debug("On average executed qty: " + str(average_qty))
                    if average_qty == 0.0:
                        average_qty = 0.5
                        logging.debug(
                            "Since no trades were executed (e.g. true average executed qty == 0.0), defaul is choosen: "
                            + str(average_qty)
                        )
                    derivative_price = abs(
                        np.mean(np.gradient([x.getPrice() for x in partialTrades]))
                    )
                    logging.debug(
                        "Derivative of price from executed trades: "
                        + str(derivative_price)
                    )
                    if derivative_price == 0.0:
                        derivative_price = 10.0
                        logging.debug(
                            "Since no trades were executed (e.g. derivative executed price == 0.0), defaul is choosen: "
                            + str(derivative_price)
                        )
                    while remaining > 0.0:
                        if order.getSide() == OrderSide.BUY:
                            price = price + derivative_price
                            if price > order.getPrice():
                                break
                        elif order.getSide() == OrderSide.SELL:
                            price = price - derivative_price
                            if price < order.getPrice():
                                break

                        qty = min(average_qty, remaining)
                        logging.debug(
                            "Partial execution: assume " + str(qty) + " available"
                        )
                        partialTrades.append(
                            Trade(
                                orderSide=order.getSide(),
                                orderType=OrderType.LIMIT,
                                cty=qty,
                                price=price,
                                timestamp=orderbookState.getTimestamp(),
                            )
                        )
                        remaining = remaining - qty

        return partialTrades

    def matchLimitOrderRealistic(self, order, orderbookState, resting, consumed):
        """Matches a limit order in a state according to FILL_REALISTIC.

        resting: whether the order was placed in an earlier state, in which
            case fills happen at the limit price rather than the book prices.
        consumed: {price: qty} already used in this matching period; updated.
        """
        if order.getSide() == OrderSide.BUY:
            bookSide = orderbookState.getSellers()
        else:
            bookSide = orderbookState.getBuyers()

        trades = []
        remaining = order.getCty()
        orderPrice = order.getPrice()
        for p in bookSide:
            if remaining <= QTY_EPSILON:
                break
            price = p.getPrice()
            if order.getSide() == OrderSide.BUY and price > orderPrice:
                break
            if order.getSide() == OrderSide.SELL and price < orderPrice:
                break
            available = p.getQty() - consumed.get(price, 0.0)
            if available <= QTY_EPSILON:
                continue
            qty = min(available, remaining)
            consumed[price] = consumed.get(price, 0.0) + qty
            remaining = remaining - qty
            trades.append(
                Trade(
                    orderSide=order.getSide(),
                    orderType=OrderType.LIMIT,
                    cty=qty,
                    price=orderPrice if resting else price,
                    timestamp=orderbookState.getTimestamp(),
                )
            )
        return trades

    def matchMarketOrderRealistic(self, order, orderbookState, consumed):
        """Matches a market order at book prices, using only liquidity not
        consumed before (see IMPACT_*); updates consumed."""
        bookSide = orderbookState.getSellers() if order.getSide() == OrderSide.BUY else orderbookState.getBuyers()
        trades = []
        remaining = order.getCty()
        for p in bookSide:
            if remaining <= QTY_EPSILON:
                break
            price = p.getPrice()
            available = p.getQty() - consumed.get(price, 0.0)
            if available <= QTY_EPSILON:
                continue
            qty = min(available, remaining)
            consumed[price] = consumed.get(price, 0.0) + qty
            remaining = remaining - qty
            trades.append(
                Trade(
                    orderSide=order.getSide(),
                    orderType=OrderType.MARKET,
                    cty=qty,
                    price=price,
                    timestamp=orderbookState.getTimestamp(),
                )
            )
        return trades

    def _consumedFor(self, consumed):
        # IMPACT_NONE: every state sees the full recorded liquidity.
        return {} if self.impact == IMPACT_NONE else consumed

    def matchMarketOrder(self, order, orderbookState):
        """
        Matches an within an order book state.

        Parameters
        ----------
        order : Order
            Order defines the will to buy or sell under certain conditions.
        orderbookState : OrderbookState
            The state of the order book to attempt matching the provided order

        Returns
        -------
        [Trades]
            A list of the resulted trades resulted during the matching process.
        """
        if order.getSide() == OrderSide.BUY:
            bookSide = orderbookState.getSellers()
        else:
            bookSide = orderbookState.getBuyers()

        partialTrades = []
        remaining = order.getCty()
        sidePosition = 0
        while len(bookSide) > sidePosition and remaining > 0.0:
            p = bookSide[sidePosition]
            price = p.getPrice()
            qty = p.getQty()
            if not partialTrades and qty >= order.getCty():
                logging.debug("Full execution: " + str(qty) + " pcs available")
                return [
                    Trade(
                        orderSide=order.getSide(),
                        orderType=OrderType.MARKET,
                        cty=remaining,
                        price=price,
                        timestamp=orderbookState.getTimestamp(),
                    )
                ]
            else:
                logging.debug("Partial execution: " + str(qty) + " pcs available")
                qtyExecute = min(qty, remaining)
                partialTrades.append(
                    Trade(
                        orderSide=order.getSide(),
                        orderType=OrderType.MARKET,
                        cty=qtyExecute,
                        price=price,
                        timestamp=orderbookState.getTimestamp(),
                    )
                )
                sidePosition = sidePosition + 1
                remaining = remaining - qtyExecute
                logging.debug("Remaining: " + str(remaining))

        return partialTrades

    def matchOrder(self, order, seconds=None, consumed=None):
        """
        Matches an Order according to its type.

        This function serves as the main interface for Order matching.
        Orders are being matched differently according to their OrderType.
        In addition, an optional time interval can be defines from how long the
        matching process should run and therefore simulates what is generally
        known as *Good Till Time (GTT)*.
        After the time is consumed, the order is either removed (e.g. neglected)
        in case of a standard OrderType.LIMIT or a matching on market follows in
        case OrderType.LIMIT_T_MARKET was defined.

        Parameters
        ----------
        order : Order
            Order defines the will to buy or sell under certain conditions.
        seconds : int
            Good Till Time (GTT)

        Returns
        -------
        [Trades]
            A list of the resulted trades resulted during the matching process.
        float
            Quantity of unexecuted assets.
        int
            Index of order book where matching stopped.
        """
        order = copy.deepcopy(order)  # Do not modify original order!
        i = self.index
        remaining = order.getCty()
        trades = []
        # Liquidity we used, for FILL_REALISTIC: passed in to carry it over
        # the episode (IMPACT_EPISODE), otherwise for this period only.
        if consumed is None:
            consumed = {}

        # Cache start state timestamp for time calculations
        start_state = self.orderbook.getState(self.index)
        t_start = start_state.getTimestamp()

        while len(self.orderbook.getStates()) - 1 > i and remaining > 0:
            # Use cached state if available, otherwise fetch and cache
            if i not in self._state_cache:
                self._state_cache[i] = self.orderbook.getState(i)
            orderbookState = self._state_cache[i]
            logging.debug("Evaluate state %d:\n%s", i, orderbookState)

            # Stop matching process after defined seconds are consumed
            if seconds is not None:
                t_now = orderbookState.getTimestamp()
                t_delta = (t_now - t_start).total_seconds()
                logging.debug(str(t_delta) + " of " + str(seconds) + " consumed.")
                if t_delta >= seconds:
                    logging.debug("Time delta consumed, stop matching.\n")
                    break

            if (
                order.getType() in (OrderType.LIMIT, OrderType.LIMIT_T_MARKET)
                and self.fillModel == FILL_REALISTIC
            ):
                if order.getType() == OrderType.LIMIT_T_MARKET and seconds is None:
                    raise Exception(
                        str(OrderType.LIMIT_T_MARKET) + " requires a time limit."
                    )
                counterTrades = self.matchLimitOrderRealistic(
                    order, orderbookState, resting=i != self.index, consumed=self._consumedFor(consumed)
                )
            elif order.getType() == OrderType.LIMIT:
                counterTrades = self.matchLimitOrder(order, orderbookState)
            elif order.getType() == OrderType.MARKET and self.fillModel == FILL_REALISTIC:
                counterTrades = self.matchMarketOrderRealistic(order, orderbookState, self._consumedFor(consumed))
            elif order.getType() == OrderType.MARKET:
                counterTrades = self.matchMarketOrder(order, orderbookState)
            elif order.getType() == OrderType.LIMIT_T_MARKET:
                if seconds is None:
                    raise Exception(
                        str(OrderType.LIMIT_T_MARKET) + " requires a time limit."
                    )
                counterTrades = self.matchLimitOrder(order, orderbookState)
            else:
                raise Exception("Order type not known or not implemented yet.")

            if counterTrades:
                trades = trades + counterTrades
                logging.debug("Trades executed:")
                for counterTrade in counterTrades:
                    logging.debug(counterTrade)
                    remaining = remaining - counterTrade.getCty()
                order.setCty(remaining)
                logging.debug("Remaining: " + str(remaining) + "\n")
            else:
                logging.debug("No orders matched.\n")
            i = i + 1

        # Execute remaining qty as market if LIMIT_T_MARKET
        if remaining > 0.0 and (
            order.getType() == OrderType.LIMIT_T_MARKET
            or order.getType() == OrderType.MARKET
        ):
            logging.debug("Execute remaining as MARKET order.")
            # i = i - 1  # back to previous state
            if not len(self.orderbook.getStates()) > i:
                raise Exception("Not enough data for following market order.")

            # Use cached state if available
            if i not in self._state_cache:
                self._state_cache[i] = self.orderbook.getState(i)
            orderbookState = self._state_cache[i]
            logging.debug("Evaluate state %d:\n%s", i, orderbookState)
            if self.fillModel == FILL_REALISTIC:
                # May fill only partly when we used up the visible book;
                # the rest then stays unexecuted.
                counterTrades = self.matchMarketOrderRealistic(order, orderbookState, self._consumedFor(consumed))
            else:
                counterTrades = self.matchMarketOrder(order, orderbookState)
                if not counterTrades:
                    raise Exception("Remaining market order matching failed.")
            trades = trades + counterTrades
            logging.debug("Trades executed:")
            for counterTrade in counterTrades:
                logging.debug(counterTrade)
                remaining = remaining - counterTrade.getCty()
            order.setCty(remaining)
            logging.debug("Remaining: " + str(remaining) + "\n")

        logging.debug("Total number of trades: " + str(len(trades)))
        logging.debug("Remaining qty of order: " + str(remaining))
        logging.debug("Index at end of match period: " + str(i))
        return trades, remaining, i - 1


# logging.basicConfig(level=logging.DEBUG)
# from orderbook import Orderbook
# orderbook = Orderbook(extraFeatures=False)
# orderbook.loadFromFile('query_result_small.tsv')
# engine = MatchEngine(orderbook, index=0)
#
# #order = Order(orderType=OrderType.LIMIT, orderSide=OrderSide.BUY, cty=11.0, price=16559.0)
# #order = Order(orderType=OrderType.MARKET, orderSide=OrderSide.BUY, cty=25.5, price=None)
# order = Order(orderType=OrderType.LIMIT_T_MARKET, orderSide=OrderSide.SELL, cty=1.0, price=16559.0)
# trades, remaining, i = engine.matchOrder(order, seconds=1.0)
# c = 0.0
# for trade in trades:
#     c = c + trade.getCty()
# print(c)
