"""Live market data collector: venue adapter -> book diffs + trades -> Parquet.

    python -m ctc_app.market.collector --venue bitfinex --symbol BTC/USD --depth 100

Writes the same format as the Tardis import (storage.py), so collected data
appears in the app's Data panel like imported history:
- book: every update becomes rows for the levels that changed (new absolute
  size, 0 = level removed); a full snapshot (is_snapshot rows) is written at
  the start, every `snapshot_s` seconds and after every reconnect, so a replay
  can start anywhere and recovers from gaps.
- trades: one row per trade (duplicates after reconnects removed).
Rows are buffered and written every `flush_s` seconds as chunk files
(<HH>_<MMSS>.parquet, atomically), so a crash loses at most one chunk.
Levels beyond `depth` are not seen: a level leaving the top `depth` is
recorded as removed.

A status file (status.json, every flush) and a pid file (collector.json, while
running) in data/market/<venue>/<SYMBOL>/ let the app show and stop collectors.
"""

import argparse
import asyncio
import json
import os
import signal
import time

import pyarrow as pa
import pyarrow.parquet as pq

from ctc_app.market import storage

STATUS_FILE = "status.json"
PID_FILE = "collector.json"


class BookDiffer:
    """Turns full book states into level changes."""

    def __init__(self):
        self.levels = {}  # (is_bid, price) -> amount

    def snapshot(self, state):
        self.levels = {(True, p): a for p, a in state.bids}
        self.levels.update({(False, p): a for p, a in state.asks})
        return [(True, b, p, a) for (b, p), a in self.levels.items()]

    def diff(self, state):
        new = {(True, p): a for p, a in state.bids}
        new.update({(False, p): a for p, a in state.asks})
        rows = [(False, b, p, a) for (b, p), a in new.items() if self.levels.get((b, p)) != a]
        rows += [(False, b, p, 0.0) for (b, p) in self.levels if (b, p) not in new]
        self.levels = new
        return rows


class ChunkWriter:
    """Buffers rows of one kind and writes them as chunk files per hour."""

    def __init__(self, venue, symbol, kind, root=None):
        self.venue, self.symbol, self.kind, self.root = venue, symbol, kind, root
        self.rows = []
        self.written = 0
        self.files = 0

    def add(self, row):
        self.rows.append(row)

    def flush(self):
        if not self.rows:
            return
        rows, self.rows = self.rows, []
        by_hour = {}
        for r in rows:
            by_hour.setdefault(r[1] // 3_600_000_000, []).append(r)  # by local timestamp
        for hour, part in by_hour.items():
            first = part[0][1]
            path = storage.hour_path(self.venue, self.symbol, self.kind, hour * 3_600_000_000, root=self.root)
            base = path[: -len(".parquet")] + "_" + time.strftime("%M%S", time.gmtime(first / 1e6))
            path, n = base + ".parquet", 1
            while os.path.exists(path):  # two flushes within the same second
                path, n = "%s-%d.parquet" % (base, n), n + 1
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cols = list(zip(*part))
            names = [f.name for f in storage.SCHEMAS[self.kind]]
            table = pa.table({name: list(col) for name, col in zip(names, cols)}, schema=storage.SCHEMAS[self.kind])
            pq.write_table(table, path + ".partial", compression="zstd")
            os.replace(path + ".partial", path)
            self.written += len(part)
            self.files += 1


class Collector:
    def __init__(self, source, symbol, depth=100, flush_s=60.0, snapshot_s=60.0, root=None, log=print):
        self.source, self.symbol, self.depth = source, symbol, depth
        self.flush_s, self.snapshot_s = flush_s, snapshot_s
        self.root, self.log = root, log
        self.book = ChunkWriter(source.venue, symbol, "book", root)
        self.trades = ChunkWriter(source.venue, symbol, "trades", root)
        self.differ = BookDiffer()
        self.stop = asyncio.Event()
        self.need_snapshot = True
        self.last_snapshot = 0.0
        self.status = {
            "venue": source.venue, "symbol": symbol, "depth": depth, "pid": os.getpid(),
            "started": time.time(), "book_updates": 0, "trades": 0, "reconnects": 0, "gaps": [],
            "last_book_us": None, "last_trade_us": None, "errors": [],
        }

    @property
    def folder(self):
        return storage.symbol_dir(self.source.venue, self.symbol, self.root)

    async def _book_loop(self):
        backoff = 1.0
        while not self.stop.is_set():
            try:
                state = await asyncio.wait_for(self.source.watch_book(self.symbol, self.depth), 60)
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network trouble: ccxt reconnects on the next call
                self._gap("book", e)
                await self._sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            now = time.time()
            ts = state.timestamp_us or state.local_timestamp_us
            if self.need_snapshot or now - self.last_snapshot >= self.snapshot_s:
                rows = self.differ.snapshot(state)
                self.need_snapshot, self.last_snapshot = False, now
            else:
                rows = self.differ.diff(state)
            for snap, is_bid, price, amount in rows:
                self.book.add((ts, state.local_timestamp_us, snap, is_bid, price, amount))
            self.status["book_updates"] += 1
            self.status["last_book_us"] = state.local_timestamp_us

    async def _trade_loop(self):
        backoff = 1.0
        while not self.stop.is_set():
            try:
                trades = await asyncio.wait_for(self.source.watch_trades(self.symbol), 300)
                backoff = 1.0
            except asyncio.TimeoutError:
                continue  # no trades for a while is normal
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._gap("trades", e)
                await self._sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            for t in trades:
                self.trades.add((t.timestamp_us or t.local_timestamp_us, t.local_timestamp_us, t.id, t.is_buy, t.price, t.amount))
            self.status["trades"] += len(trades)
            if trades:
                self.status["last_trade_us"] = trades[-1].local_timestamp_us

    async def _flush_loop(self):
        while not self.stop.is_set():
            await self._sleep(self.flush_s)
            self.flush()

    def flush(self):
        self.book.flush()
        self.trades.flush()
        self.status.update(updated=time.time(), rows_written=self.book.written + self.trades.written,
                           files=self.book.files + self.trades.files)
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, STATUS_FILE) + ".partial", "w") as f:
            json.dump(self.status, f, indent=1)
        os.replace(os.path.join(self.folder, STATUS_FILE) + ".partial", os.path.join(self.folder, STATUS_FILE))

    def _gap(self, what, error):
        self.need_snapshot = True
        self.status["reconnects"] += 1
        self.status["gaps"] = (self.status["gaps"] + [{"at": time.time(), "stream": what, "error": str(error)[:200]}])[-50:]
        self.log("%s stream error (%s); reconnecting" % (what, error))

    async def _sleep(self, seconds):
        try:
            await asyncio.wait_for(self.stop.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    async def run(self, duration_s=None):
        os.makedirs(self.folder, exist_ok=True)
        pid_file = os.path.join(self.folder, PID_FILE)
        with open(pid_file, "w") as f:
            json.dump({"pid": os.getpid(), "started": time.time(), "depth": self.depth}, f)
        tasks = [asyncio.create_task(c) for c in (self._book_loop(), self._trade_loop(), self._flush_loop())]
        try:
            if duration_s:
                await self._sleep(duration_s)
                self.stop.set()
            else:
                await self.stop.wait()
        finally:
            self.stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.flush()
            await self.source.close()
            try:
                os.remove(pid_file)
            except OSError:
                pass
            self.log("stopped: %d book updates, %d trades, %d rows in %d files"
                     % (self.status["book_updates"], self.status["trades"], self.status["rows_written"], self.status["files"]))


def main():
    from ctc_app.venues import get_source

    p = argparse.ArgumentParser(description="Collect live order books and trades into data/market.")
    p.add_argument("--venue", default="bitfinex")
    p.add_argument("--symbol", default="BTC/USD")
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--flush", type=float, default=60.0, help="seconds between writes")
    p.add_argument("--snapshot", type=float, default=60.0, help="seconds between full book snapshots")
    p.add_argument("--duration", type=float, default=None, help="stop after this many seconds (default: run until stopped)")
    a = p.parse_args()

    async def run():
        collector = Collector(get_source(a.venue), a.symbol, a.depth, a.flush, a.snapshot,
                              log=lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True))
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, collector.stop.set)
        print("collecting %s %s (depth %d) into %s — stop with Ctrl+C" % (a.venue, a.symbol, a.depth, collector.folder), flush=True)
        await collector.run(a.duration)

    asyncio.run(run())


if __name__ == "__main__":
    main()
