"""Historical order book files: discovery, loading and episode sampling."""

import os
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from ctc_executioner.orderbook import Orderbook

EXTENSIONS = (".tsv",)


@dataclass
class DatasetFile:
    path: str
    name: str
    size_bytes: int


def scan_folder(folder):
    """Order book event files directly inside folder, sorted by name."""
    if not os.path.isdir(folder):
        return []
    files = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and name.lower().endswith(EXTENSIONS):
            files.append(DatasetFile(path=path, name=name, size_bytes=os.path.getsize(path)))
    return files


_books = {}

MARKET_PREFIX = "market:"
SYNTHETIC_PREFIX = "synthetic:"


def market_key(venue, symbol, start, end, interval_ms, depth):
    """Dataset key of collected/imported market data: venue, symbol, UTC time
    range [start, end) as "YYYY-MM-DD HH:MM", sample interval and depth."""
    return MARKET_PREFIX + "|".join([venue, symbol, start, end, str(interval_ms), str(depth)])


def parse_market_key(key):
    venue, symbol, start, end, interval_ms, depth = key[len(MARKET_PREFIX):].split("|")
    return venue, symbol, start, end, int(interval_ms), int(depth)


def utc_us(text):
    """Microseconds since the epoch of a UTC time "YYYY-MM-DD[ HH:MM]"."""
    t = datetime.fromisoformat(text.strip()).replace(tzinfo=timezone.utc)
    return int(t.timestamp()) * 1_000_000


def synthetic_key(trend, amplitude, period, noise, seed, start_s, hours):
    """Dataset key of a synthetic market part (see ctc_app.market.synthetic)."""
    return SYNTHETIC_PREFIX + "|".join(str(v) for v in (trend, amplitude, period, noise, seed, start_s, hours))


def parse_synthetic_key(key):
    trend, amplitude, period, noise, seed, start_s, hours = key[len(SYNTHETIC_PREFIX):].split("|")
    return float(trend), float(amplitude), float(period), float(noise), int(seed), int(start_s), float(hours)


def display_name(key):
    if key.startswith(SYNTHETIC_PREFIX):
        trend, amplitude, period, noise, seed, start_s, hours = parse_synthetic_key(key)
        return "synthetic (trend %g, wave ±%g bps / %g s, noise %g, seed %d), %g h from %g h" % (
            trend, amplitude, period, noise, seed, hours, start_s / 3600)
    if key.startswith(MARKET_PREFIX):
        venue, symbol, start, end, interval_ms, _ = parse_market_key(key)
        return "%s %s %s → %s" % (venue, symbol, start, end)
    return os.path.basename(key)


def load_book(path, progress=None):
    """The order book of a dataset key, loaded once per process.

    Event files (.tsv): Orderbook.loadFromEvents caches the parsed book on
    disk. Market data keys: the replay cache is built on first use (streamed,
    see ctc_app.market.replay) and memory-mapped afterwards.
    """
    key = path if path.startswith((MARKET_PREFIX, SYNTHETIC_PREFIX)) else os.path.abspath(path)
    book = _books.get(key)
    if book is None and key.startswith(SYNTHETIC_PREFIX):
        from ctc_app.market import synthetic
        from ctc_app.market.book import ArrayOrderbook

        book = ArrayOrderbook(synthetic.build(*parse_synthetic_key(key)))
        _books[key] = book
    if book is None:
        if key.startswith(MARKET_PREFIX):
            from ctc_app.market import replay
            from ctc_app.market.book import ArrayOrderbook

            venue, symbol, start, end, interval_ms, depth = parse_market_key(key)
            cache = replay.build(venue, symbol, utc_us(start), utc_us(end), interval_ms, depth, progress=progress)
            book = ArrayOrderbook(cache)
        else:
            book = Orderbook()
            book.loadFromEvents(path)
        _books[key] = book
    return book


def book_stats(book):
    if hasattr(book, "meta"):
        m = book.meta
        start = datetime.fromtimestamp(m["start_us"] / 1e6, tz=timezone.utc)
        end = datetime.fromtimestamp(m["end_us"] / 1e6, tz=timezone.utc)
        valid = np.flatnonzero(book.valid)
        mid = lambda i: (book.bid_px[i, 0] + book.ask_px[i, 0]) / 2
        return {
            "states": book.n,
            "valid": int(book.valid.sum()),
            "start": start.isoformat(sep=" ", timespec="seconds"),
            "end": end.isoformat(sep=" ", timespec="seconds"),
            "duration_s": (end - start).total_seconds(),
            "trades": len(book.trades),
            "first_mid": float(mid(valid[0])) if valid.size else float("nan"),
            "last_mid": float(mid(valid[-1])) if valid.size else float("nan"),
        }
    states = book.getStates()
    start = states[0].getTimestamp()
    end = states[-1].getTimestamp()
    return {
        "states": len(states),
        "start": start.isoformat(sep=" ", timespec="seconds"),
        "end": end.isoformat(sep=" ", timespec="seconds"),
        "duration_s": (end - start).total_seconds(),
        "trades": len(book.trades),
        "first_mid": states[0].getBidAskMid(),
        "last_mid": states[-1].getBidAskMid(),
    }


def episode_start_range(book, horizon, lookback):
    """Start indices [first, last) the environment can use for an episode.

    Matches ExecutionEnv's random sampling: enough history for the lookback
    window and enough data after the start for the full horizon.
    """
    first = lookback
    last = book.getOffsetTail(offset=horizon)
    return first, last


def count_episode_starts(book, horizon, lookback):
    if hasattr(book, "episodeStarts"):
        return len(book.episodeStarts(horizon, lookback))
    first, last = episode_start_range(book, horizon, lookback)
    return max(0, last - first)


def sample_episode_starts(books, horizon, lookback, n, rng):
    """n (book_key, start_index) pairs, books weighted by their usable starts.

    books is a dict {key: Orderbook}. rng is a numpy Generator. Market data
    books only start episodes where the data is valid (no gaps).
    """
    keys = sorted(books)
    sizes = [count_episode_starts(books[k], horizon, lookback) for k in keys]
    total = sum(sizes)
    if total == 0:
        raise ValueError("No dataset has enough data for the horizon and lookback.")
    weights = [s / total for s in sizes]
    starts = []
    for _ in range(n):
        j = int(rng.choice(len(keys), p=weights))
        book = books[keys[j]]
        if hasattr(book, "episodeStarts"):
            valid = book.episodeStarts(horizon, lookback)
            starts.append((keys[j], int(valid[rng.integers(len(valid))])))
        else:
            first, last = episode_start_range(book, horizon, lookback)
            starts.append((keys[j], int(rng.integers(first, last))))
    return starts
