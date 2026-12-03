"""Exchange access through adapters (see base.py).

    get_source("bitfinex") -> MarketDataSource for that venue

Venues are served by the ccxt adapter unless a dedicated adapter is
registered in ADAPTERS (for venues or data providers ccxt does not cover).
"""

ADAPTERS = {}  # venue name -> factory returning a MarketDataSource


def get_source(venue, **options):
    if venue in ADAPTERS:
        return ADAPTERS[venue](**options)
    from ctc_app.venues.ccxt_venue import CcxtMarketDataSource

    return CcxtMarketDataSource(venue, options or None)


def available_venues():
    """Venues with live market data support."""
    import ccxt.pro as ccxtpro

    return sorted(set(ccxtpro.exchanges) | set(ADAPTERS))
