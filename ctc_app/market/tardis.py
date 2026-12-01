"""Import of historical data from Tardis.dev into the market data storage.

Downloads Tardis' normalized daily CSV files (`incremental_book_L2`,
`trades`) and writes them as hourly Parquet files (see storage.py). The
download is streamed and parsed in chunks, so a day never has to fit into
memory. Finished days are marked with `_SOURCE.json` and skipped on the next
run, so an interrupted import can simply be restarted.
"""

import gzip
import json
import os
import time
import urllib.request
from datetime import date, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ctc_app.market import storage
from ctc_app.market.secrets import tardis_api_key

DATASETS = {"book": "incremental_book_L2", "trades": "trades"}
URL = "https://datasets.tardis.dev/v1/{exchange}/{dataset}/{y:04d}/{m:02d}/{d:02d}/{symbol}.csv.gz"
HOUR_US = 3_600_000_000
CHUNK_ROWS = 500_000


def _convert(kind, df):
    if kind == "book":
        return pa.table({
            "timestamp": df["timestamp"].to_numpy("int64"),
            "local_timestamp": df["local_timestamp"].to_numpy("int64"),
            "is_snapshot": df["is_snapshot"].astype(str).str.lower().eq("true").to_numpy(),
            "is_bid": df["side"].eq("bid").to_numpy(),
            "price": df["price"].to_numpy("float64"),
            "amount": df["amount"].to_numpy("float64"),
        }, schema=storage.BOOK_SCHEMA)
    return pa.table({
        "timestamp": df["timestamp"].to_numpy("int64"),
        "local_timestamp": df["local_timestamp"].to_numpy("int64"),
        "id": df["id"].astype(str).to_numpy(),
        "is_buy": df["side"].eq("buy").to_numpy(),
        "price": df["price"].to_numpy("float64"),
        "amount": df["amount"].to_numpy("float64"),
    }, schema=storage.TRADES_SCHEMA)


class _HourWriter:
    """Writes rows into hourly files (by local_timestamp, which is the order
    Tardis files are sorted in), atomically: temp file, then rename."""

    def __init__(self, venue, symbol, kind):
        self.venue, self.symbol, self.kind = venue, symbol, kind
        self.hour = None
        self.writer = None
        self.tmp = None
        self.rows = 0

    def write(self, table):
        hours = pa.compute.divide(table["local_timestamp"], HOUR_US).to_numpy()
        start = 0
        while start < len(hours):
            hour = hours[start]
            end = start + int((hours[start:] == hour).argmin()) if (hours[start:] != hour).any() else len(hours)
            if hour != self.hour:
                self._close()
                self.hour = hour
                path = storage.hour_path(self.venue, self.symbol, self.kind, int(hour) * HOUR_US)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                self.tmp = path + ".partial"
                self.writer = pq.ParquetWriter(self.tmp, storage.SCHEMAS[self.kind], compression="zstd")
            self.writer.write_table(table.slice(start, end - start))
            self.rows += end - start
            start = end

    def _close(self):
        if self.writer is not None:
            self.writer.close()
            os.replace(self.tmp, self.tmp[: -len(".partial")])
            self.writer = None

    def close(self):
        self._close()


def import_day(venue, symbol, tardis_symbol, kind, day, api_key=None, progress=print):
    """Imports one UTC day; returns the number of rows (0 if already done)."""
    day_dir = os.path.join(storage.symbol_dir(venue, symbol), kind, day.isoformat())
    marker = os.path.join(day_dir, "_SOURCE.json")
    if os.path.exists(marker):
        progress("%s %s %s: already imported" % (venue, kind, day))
        return 0
    url = URL.format(exchange=venue, dataset=DATASETS[kind], y=day.year, m=day.month, d=day.day, symbol=tardis_symbol)
    request = urllib.request.Request(url, headers={"Authorization": "Bearer " + (api_key or tardis_api_key() or "")})
    t0 = time.time()
    writer = _HourWriter(venue, symbol, kind)
    with urllib.request.urlopen(request, timeout=300) as response:
        downloaded = response.headers.get("Content-Length")
        with gzip.GzipFile(fileobj=response) as stream:
            for chunk in pd.read_csv(stream, chunksize=CHUNK_ROWS):
                writer.write(_convert(kind, chunk))
    writer.close()
    with open(marker, "w") as f:
        json.dump({"source": "tardis", "url": url.split("?")[0], "rows": writer.rows,
                   "imported_at": time.time(), "seconds": round(time.time() - t0, 1)}, f)
    progress("%s %s %s: %s rows in %.0f s" % (venue, kind, day, "{:,}".format(writer.rows), time.time() - t0))
    return writer.rows


def import_range(venue, symbol, tardis_symbol, first, last, kinds=("book", "trades"), api_key=None, progress=print):
    """Imports the UTC days first..last (inclusive)."""
    day = first
    while day <= last:
        for kind in kinds:
            import_day(venue, symbol, tardis_symbol, kind, day, api_key, progress)
        day += timedelta(days=1)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Import Tardis.dev history into data/market")
    p.add_argument("--venue", default="bitfinex")
    p.add_argument("--symbol", default="BTC/USD")
    p.add_argument("--tardis-symbol", default="BTCUSD")
    p.add_argument("--from", dest="first", required=True, type=date.fromisoformat)
    p.add_argument("--to", dest="last", required=True, type=date.fromisoformat)
    p.add_argument("--kinds", default="book,trades")
    a = p.parse_args()
    import_range(a.venue, a.symbol, a.tardis_symbol, a.first, a.last, tuple(a.kinds.split(",")))
