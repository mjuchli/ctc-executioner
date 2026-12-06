"""Starting, finding and stopping collectors (used by the app).

A collector runs as its own process (`python -m ctc_app.market.collector`),
detached from the app, so collection continues when the app is closed. It
announces itself with collector.json (pid) and reports in status.json, both
in data/market/<venue>/<SYMBOL>/; its output goes to collector.log there.
"""

import glob
import json
import os
import signal
import subprocess
import sys
import time

import psutil

from ctc_app.market import storage
from ctc_app.market.collector import PID_FILE, STATUS_FILE


def _is_collector(pid):
    try:
        p = psutil.Process(pid)
        return p.is_running() and "ctc_app.market.collector" in " ".join(p.cmdline())
    except psutil.Error:
        return False


def running_pid(venue, symbol):
    """pid of the collector of venue/symbol if it runs, else None."""
    path = os.path.join(storage.symbol_dir(venue, symbol), PID_FILE)
    try:
        with open(path) as f:
            pid = json.load(f)["pid"]
    except (OSError, ValueError, KeyError):
        return None
    return pid if _is_collector(pid) else None


def status(venue, symbol):
    try:
        with open(os.path.join(storage.symbol_dir(venue, symbol), STATUS_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def start(venue, symbol, depth, flush_s=60, snapshot_s=60):
    if running_pid(venue, symbol):
        raise RuntimeError("A collector for %s %s is already running." % (venue, symbol))
    folder = storage.symbol_dir(venue, symbol)
    os.makedirs(folder, exist_ok=True)
    log = open(os.path.join(folder, "collector.log"), "a")
    project = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.Popen(
        [sys.executable, "-m", "ctc_app.market.collector", "--venue", venue, "--symbol", symbol,
         "--depth", str(depth), "--flush", str(flush_s), "--snapshot", str(snapshot_s)],
        cwd=project, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        env={**os.environ, "CTC_MARKET_DATA": os.path.abspath(storage.ROOT)},
    )
    return proc.pid


def stop(venue, symbol, timeout=10):
    """Asks the collector to stop (it writes its buffer first)."""
    pid = running_pid(venue, symbol)
    if pid is None:
        return False
    os.kill(pid, signal.SIGTERM)
    try:
        psutil.Process(pid).wait(timeout=timeout)
    except (psutil.Error, psutil.TimeoutExpired):
        pass
    return True


def running_collectors():
    """[(venue, symbol, pid)] of all running collectors."""
    out = []
    for path in glob.glob(os.path.join(storage.ROOT, "*", "*", PID_FILE)):
        venue = os.path.basename(os.path.dirname(os.path.dirname(path)))
        symbol = os.path.basename(os.path.dirname(path)).replace("-", "/")
        pid = running_pid(venue, symbol)
        if pid:
            out.append((venue, symbol, pid))
    return out


def describe(venue, symbol):
    """One line for the UI."""
    pid = running_pid(venue, symbol)
    s = status(venue, symbol)
    if pid is None:
        if s and s.get("updated"):
            return "Not collecting. Last run ended %s; %s book updates, %s trades." % (
                time.strftime("%Y-%m-%d %H:%M", time.localtime(s["updated"])), "{:,}".format(s["book_updates"]),
                "{:,}".format(s["trades"]))
        return "Not collecting."
    if not s or s.get("pid") != pid:
        return "● Collecting (pid %d), waiting for the first status…" % pid
    age = time.time() - (s.get("last_book_us") or 0) / 1e6
    rate = s["book_updates"] / max(1.0, s["updated"] - s["started"])
    warn = " ⚠ no book update for %.0f s" % age if age > 60 else ""
    return "● Collecting (pid %d) since %s: %.1f book updates/s, %s trades, %s rows written, %d reconnects%s" % (
        pid, time.strftime("%H:%M", time.localtime(s["started"])), rate, "{:,}".format(s["trades"]),
        "{:,}".format(s.get("rows_written", 0)), s["reconnects"], warn)
