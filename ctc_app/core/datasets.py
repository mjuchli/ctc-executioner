"""Historical order book files: discovery, loading and episode sampling."""

import os
from dataclasses import dataclass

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


def load_book(path):
    """The order book of an event file, loaded once per process.

    Orderbook.loadFromEvents also caches the parsed book on disk, so only the
    first load of a file is slow.
    """
    key = os.path.abspath(path)
    book = _books.get(key)
    if book is None:
        book = Orderbook()
        book.loadFromEvents(path)
        _books[key] = book
    return book


def book_stats(book):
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


def sample_episode_starts(books, horizon, lookback, n, rng):
    """n (book_key, start_index) pairs, books weighted by their usable starts.

    books is a dict {key: Orderbook}. rng is a numpy Generator.
    """
    keys = sorted(books)
    ranges = [episode_start_range(books[k], horizon, lookback) for k in keys]
    sizes = [max(0, last - first) for first, last in ranges]
    total = sum(sizes)
    if total == 0:
        raise ValueError("No file has enough data for the horizon and lookback.")
    weights = [s / total for s in sizes]
    starts = []
    for _ in range(n):
        j = int(rng.choice(len(keys), p=weights))
        first, last = ranges[j]
        starts.append((keys[j], int(rng.integers(first, last))))
    return starts
