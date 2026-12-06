"""On-disk layout and schema of market data.

data/market/<venue>/<SYMBOL>/<kind>/<YYYY-MM-DD>/<HH>.parquet

kind "book": L2 order book events, Tardis `incremental_book_L2` compatible:
    timestamp (int64, µs, exchange time), local_timestamp (int64, µs, receive
    time), is_snapshot (bool, part of a full book snapshot), is_bid (bool),
    price (float64), amount (float64, new absolute size of the level,
    0 = level removed).
kind "trades": timestamp, local_timestamp, id (string), is_buy (bool, the
    aggressor bought), price, amount.

Every source (Tardis import, live collector, exchange backfill) writes this
format, so the loader does not care where data came from. Hourly files keep
writes and reads streamable.
"""

import os
from datetime import datetime, timezone

import pyarrow as pa

ROOT = os.environ.get("CTC_MARKET_DATA", os.path.join("data", "market"))

BOOK_SCHEMA = pa.schema([
    ("timestamp", pa.int64()),
    ("local_timestamp", pa.int64()),
    ("is_snapshot", pa.bool_()),
    ("is_bid", pa.bool_()),
    ("price", pa.float64()),
    ("amount", pa.float64()),
])
TRADES_SCHEMA = pa.schema([
    ("timestamp", pa.int64()),
    ("local_timestamp", pa.int64()),
    ("id", pa.string()),
    ("is_buy", pa.bool_()),
    ("price", pa.float64()),
    ("amount", pa.float64()),
])
SCHEMAS = {"book": BOOK_SCHEMA, "trades": TRADES_SCHEMA}


def symbol_dir(venue, symbol, root=None):
    return os.path.join(root or ROOT, venue, symbol.replace("/", "-").upper())


def hour_path(venue, symbol, kind, hour_start_us, root=None):
    t = datetime.fromtimestamp(hour_start_us / 1e6, tz=timezone.utc)
    return os.path.join(symbol_dir(venue, symbol, root), kind, t.strftime("%Y-%m-%d"), t.strftime("%H") + ".parquet")


def hour_files(venue, symbol, kind, root=None):
    """All hourly files of a kind, in time order."""
    base = os.path.join(symbol_dir(venue, symbol, root), kind)
    if not os.path.isdir(base):
        return []
    out = []
    for day in sorted(os.listdir(base)):
        d = os.path.join(base, day)
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".parquet")]
    return out
