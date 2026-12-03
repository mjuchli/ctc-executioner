"""MarketDataSource adapter for every venue ccxt supports (WebSocket via ccxt.pro).

ccxt normalizes symbols, order books and trades across ~80 venues, but not
everything: e.g. which book depths a venue accepts differs. Such quirks live
in VENUE_PROFILES; a venue without a profile uses DEFAULT_PROFILE.
"""

import time

import ccxt.pro as ccxtpro
from ccxt.base.decimal_to_precision import TICK_SIZE

from ctc_app.venues.base import BookState, Instrument, MarketDataSource, Trade

DEFAULT_PROFILE = {"depths": (25, 50, 100), "book_params": {}}

VENUE_PROFILES = {
    # Verified 2026-12-01: ccxt accepts only these depths for Bitfinex books.
    "bitfinex": {"depths": (25, 100), "book_params": {}},
    "kraken": {"depths": (10, 25, 100, 500, 1000), "book_params": {}},
    "bybit": {"depths": (1, 50, 200, 1000), "book_params": {}},
}


def _now_us():
    return int(time.time() * 1e6)


class CcxtMarketDataSource(MarketDataSource):
    def __init__(self, venue, options=None):
        if venue not in ccxtpro.exchanges:
            raise ValueError("ccxt has no WebSocket support for %r" % venue)
        self.venue = venue
        self.profile = VENUE_PROFILES.get(venue, DEFAULT_PROFILE)
        self.exchange = getattr(ccxtpro, venue)({"enableRateLimit": True, **(options or {})})
        self._seen_trades = []  # recent trade ids, to drop repeats after reconnects

    def depths(self):
        return tuple(self.profile["depths"])

    async def instrument(self, symbol):
        await self.exchange.load_markets()
        m = self.exchange.market(symbol)
        tick = m["precision"]["price"] if self.exchange.precisionMode == TICK_SIZE else None
        return Instrument(
            venue=self.venue, symbol=symbol, price_tick=tick,
            price_precision={"mode": self.exchange.precisionMode, "price": m["precision"]["price"]},
            amount_min=(m.get("limits") or {}).get("amount", {}).get("min"),
        )

    async def watch_book(self, symbol, depth):
        if depth not in self.depths():
            raise ValueError("%s accepts book depths %s, not %d" % (self.venue, self.depths(), depth))
        ob = await self.exchange.watch_order_book(symbol, depth, self.profile["book_params"])
        ts = ob.get("timestamp")
        return BookState(
            venue=self.venue, symbol=symbol,
            timestamp_us=int(ts * 1000) if ts else None, local_timestamp_us=_now_us(),
            bids=[(float(e[0]), float(e[1])) for e in ob["bids"][:depth]],
            asks=[(float(e[0]), float(e[1])) for e in ob["asks"][:depth]],
        )

    async def watch_trades(self, symbol):
        raw = await self.exchange.watch_trades(symbol)
        now = _now_us()
        out = []
        for t in raw:
            tid = str(t.get("id"))
            if tid in self._seen_trades:
                continue
            self._seen_trades.append(tid)
            ts = t.get("timestamp")
            out.append(Trade(
                venue=self.venue, symbol=symbol, id=tid,
                timestamp_us=int(ts * 1000) if ts else None, local_timestamp_us=now,
                is_buy=t.get("side") == "buy", price=float(t["price"]), amount=float(t["amount"]),
            ))
        del self._seen_trades[:-5000]
        return out

    async def close(self):
        await self.exchange.close()
