"""Venue interfaces: how the app talks to exchanges and data providers.

The rest of the app only uses these types; each exchange (or library such as
ccxt) is wrapped in an adapter implementing them. Supporting another venue
means adding an adapter (or, for ccxt venues, a profile in ccxt_venue.py).

    MarketDataSource   live order books and trades of a symbol
    Broker             placing, changing and cancelling orders (paper / live)
                       -- defined here, implemented later
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Instrument:
    venue: str
    symbol: str  # unified, e.g. "BTC/USD"
    price_tick: float | None = None  # None: venue uses significant digits (see price_precision)
    price_precision: dict = field(default_factory=dict)  # raw precision info from the venue
    amount_min: float | None = None


@dataclass
class BookState:
    """The top of the book at one moment (levels best first)."""
    venue: str
    symbol: str
    timestamp_us: int | None  # exchange time, if the venue provides it
    local_timestamp_us: int  # when we received it
    bids: list  # [(price, amount)], best (highest) first
    asks: list  # [(price, amount)], best (lowest) first


@dataclass
class Trade:
    venue: str
    symbol: str
    id: str
    timestamp_us: int | None
    local_timestamp_us: int
    is_buy: bool  # the aggressor bought
    price: float
    amount: float


class MarketDataSource(ABC):
    """Live market data of one venue."""

    venue: str

    @abstractmethod
    async def instrument(self, symbol: str) -> Instrument:
        """Static information about a symbol (ticks, minimum size)."""

    @abstractmethod
    def depths(self) -> tuple:
        """Book depths the venue accepts for subscriptions."""

    @abstractmethod
    async def watch_book(self, symbol: str, depth: int) -> BookState:
        """Waits for the next book update and returns the current book."""

    @abstractmethod
    async def watch_trades(self, symbol: str) -> list:
        """Waits for and returns the next new trades (list of Trade)."""

    @abstractmethod
    async def close(self):
        """Closes the connections."""


class Broker(ABC):
    """Order placement on one venue (paper trading and live trading).
    Not implemented yet; see docs/DESIGN_MARKET_DATA.md."""

    @abstractmethod
    async def place_limit(self, symbol, side, amount, price, client_id): ...

    @abstractmethod
    async def amend(self, order_id, price=None, amount=None): ...

    @abstractmethod
    async def cancel(self, order_id): ...
