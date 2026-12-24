"""Job queue: runs training/evaluation jobs one after another (or a few at a
time), tracks their progress and resource use, and finds jobs left running
by an earlier session of the app (e.g. after a crash).

Qt-free; the UI calls tick() periodically and gets the events of all jobs.
"""

import glob
import itertools
import json
import os
import time

import psutil

from ctc_app.core.runs import RUNS_DIR, Run
from ctc_app.core.worker import JOB_FILE, Job

QUEUED = "queued"
RUNNING = "running"
STOPPING = "stopping"
FINISHED = "finished"
STOPPED = "stopped"
FAILED = "failed"
KILLED = "killed"
CANCELLED = "cancelled"
ORPHANED = "orphaned"

ACTIVE = (RUNNING, STOPPING)
DONE = (FINISHED, STOPPED, FAILED, KILLED, CANCELLED)

_ids = itertools.count(1)


class JobEntry:
    def __init__(self, kind, config, model_path=None):
        self.id = next(_ids)
        self.kind = kind
        self.config = config
        self.model_path = model_path
        self.status = QUEUED
        self.run = None
        self.job = None
        self.pid = None
        self.created = time.time()
        self.started = None
        self.ended = None
        self.stop_requested = None
        self.train_records = []
        self.train_target = config.train.episodes if kind in ("train", "train_evaluate") else 0
        self.eval_done = 0
        self.eval_total = config.eval.episodes if kind in ("evaluate", "train_evaluate") else 0
        self.paper_view = None  # newest live view of a paper trading job
        self.paper_done = 0
        self.eval_result = None
        self.error = None
        self._process = None  # psutil.Process, for resource usage

    @property
    def name(self):
        return self.run.name if self.run else self.config.name

    def progress_text(self):
        parts = []
        if self.train_target:
            parts.append("train %d/%d" % (len(self.train_records), self.train_target))
        if self.eval_total:
            parts.append("eval %d/%d" % (self.eval_done, self.eval_total))
        if self.kind == "paper":
            once = self.config.paper.mode == "once"
            parts.append("%d/1 execution" % self.paper_done if once else "%d executions" % self.paper_done)
        return ", ".join(parts) or "–"

    def progress(self):
        """0..1 over all phases of the job."""
        if self.kind == "paper":
            return min(1.0, float(self.paper_done)) if self.config.paper.mode == "once" else 0.0
        total = self.train_target + self.eval_total
        if total == 0:
            return 0.0
        return min(1.0, (len(self.train_records) + self.eval_done) / total)

    def elapsed(self):
        if self.started is None:
            return 0.0
        return (self.ended or time.time()) - self.started

    def usage(self):
        """(cpu %, resident memory in bytes) of the job process, or None."""
        if self.pid is None or self.status not in ACTIVE + (ORPHANED,):
            return None
        try:
            if self._process is None or self._process.pid != self.pid:
                self._process = psutil.Process(self.pid)
                self._process.cpu_percent(None)  # first call starts the measurement
            return self._process.cpu_percent(None), self._process.memory_info().rss
        except psutil.Error:
            return None


def _is_job_process(pid):
    """Whether pid is a live job process started by this app (guards
    against the pid having been reused by an unrelated process)."""
    try:
        p = psutil.Process(pid)
        cmd = " ".join(p.cmdline())
        return p.is_running() and "multiprocessing" in cmd and "python" in cmd.lower()
    except psutil.Error:
        return False


class JobManager:
    def __init__(self, runs_root=RUNS_DIR, max_parallel=1):
        self.runs_root = runs_root
        self.max_parallel = max_parallel
        self.entries = []

    # Submitting and controlling ---------------------------------------------

    def submit(self, kind, config, model_path=None):
        entry = JobEntry(kind, config, model_path)
        self.entries.append(entry)
        return entry

    def stop(self, entry):
        """Cancels a queued job, or asks a running one to stop after its
        current episode (it then saves what it has)."""
        if entry.status == QUEUED:
            entry.status = CANCELLED
            entry.ended = time.time()
        elif entry.status == RUNNING:
            entry.job.stop()
            entry.status = STOPPING
            entry.stop_requested = time.time()

    def force_stop(self, entry):
        """Kills a running job immediately. Episodes recorded so far stay in
        the run folder; a model is only there if training had finished."""
        if entry.status in ACTIVE:
            entry.job.kill()
            self._remove_job_file(entry)
            entry.status = KILLED
            entry.ended = time.time()
        elif entry.status == ORPHANED:
            self._kill_pid(entry.pid)
            self._remove_job_file(entry)
            entry.status = KILLED
            entry.ended = time.time()

    def stop_all(self):
        for entry in self.entries:
            if entry.status == QUEUED:
                self.stop(entry)
            elif entry.status in ACTIVE:
                self.force_stop(entry)

    def remove(self, entry):
        if entry.status in DONE:
            self.entries.remove(entry)

    def move(self, entry, delta):
        """Moves a queued job up (-1) or down (+1) among the queued jobs."""
        queued = [e for e in self.entries if e.status == QUEUED]
        if entry not in queued:
            return
        i = queued.index(entry)
        j = i + delta
        if 0 <= j < len(queued):
            a, b = self.entries.index(queued[i]), self.entries.index(queued[j])
            self.entries[a], self.entries[b] = self.entries[b], self.entries[a]

    # State ------------------------------------------------------------------

    def active(self):
        return [e for e in self.entries if e.status in ACTIVE]

    def queued(self):
        return [e for e in self.entries if e.status == QUEUED]

    def orphans(self):
        return [e for e in self.entries if e.status == ORPHANED]

    # Driving ----------------------------------------------------------------

    def tick(self):
        """Polls running jobs, detects ended ones, starts queued jobs.
        Returns [(entry, event)] in arrival order, including synthetic
        {"type": "started"} and {"type": "ended"} events."""
        out = []
        for entry in list(self.active()):
            for event in entry.job.poll():
                self._apply(entry, event)
                out.append((entry, event))
            if entry.status in ACTIVE and not entry.job.is_alive():
                for event in entry.job.poll():  # drain
                    self._apply(entry, event)
                    out.append((entry, event))
                if entry.status in ACTIVE:
                    entry.status = FAILED
                    entry.error = "The job process exited unexpectedly (exit code %s)." % entry.job.process.exitcode
                    entry.ended = time.time()
                    self._remove_job_file(entry)
                out.append((entry, {"type": "ended"}))
        for entry in self.orphans():
            # No events from jobs of earlier sessions: read their progress
            # from the run folder every few seconds instead.
            if time.time() - getattr(entry, "_read_at", 0) > 3:
                entry._read_at = time.time()
                entry.train_records = entry.run.train_episodes()
            if not _is_job_process(entry.pid):
                entry.status = STOPPED
                entry.ended = time.time()
                self._remove_job_file(entry)
                out.append((entry, {"type": "ended"}))
        while len(self.active()) < self.max_parallel and self.queued():
            entry = self.queued()[0]
            self._start(entry)
            out.append((entry, {"type": "started"}))
        return out

    def _start(self, entry):
        entry.run = Run.create(entry.config, root=self.runs_root)
        entry.job = Job(entry.kind, entry.config.to_dict(), entry.run.path, entry.model_path)
        entry.job.start()
        entry.pid = entry.job.process.pid
        entry.status = RUNNING
        entry.started = time.time()

    def _apply(self, entry, event):
        kind = event["type"]
        if kind == "train_episode":
            entry.train_records.append(event["record"])
        elif kind == "train_done" and event.get("stopped"):
            entry.eval_total = 0
        elif kind == "eval_progress":
            entry.eval_done = event["done"]
            entry.eval_total = event["total"]
        elif kind == "eval_done":
            entry.eval_result = event["result"]
        elif kind == "paper_view":
            entry.paper_view = event
        elif kind == "paper_episode":
            entry.eval_result = event["result"]
            entry.paper_done = event["done"]
        elif kind == "error":
            entry.status = FAILED
            entry.error = event["traceback"]
            entry.ended = time.time()
        elif kind == "finished":
            entry.status = STOPPED if entry.stop_requested else FINISHED
            entry.ended = time.time()

    # Jobs of earlier sessions -------------------------------------------------

    def scan_orphans(self):
        """Adds jobs that an earlier session left running. Removes job files
        of jobs that are gone. Returns the new orphan entries."""
        known = {e.pid for e in self.entries if e.pid}
        found = []
        for path in glob.glob(os.path.join(self.runs_root, "*", JOB_FILE)):
            try:
                with open(path) as f:
                    info = json.load(f)
            except (OSError, ValueError):
                continue
            pid = info.get("pid")
            if pid in known:
                continue
            if not pid or not _is_job_process(pid):
                try:
                    os.remove(path)
                except OSError:
                    pass
                continue
            run = Run(os.path.dirname(path))
            try:
                config = run.config()
            except Exception:
                continue
            entry = JobEntry(info.get("kind", "?"), config)
            entry.run = run
            entry.pid = pid
            entry.status = ORPHANED
            entry.started = info.get("started")
            entry.train_records = run.train_episodes()
            self.entries.append(entry)
            found.append(entry)
        return found

    def _kill_pid(self, pid):
        try:
            p = psutil.Process(pid)
            p.terminate()
            try:
                p.wait(timeout=3)
            except psutil.TimeoutExpired:
                p.kill()
        except psutil.Error:
            pass

    def _remove_job_file(self, entry):
        if entry.run is not None:
            try:
                os.remove(entry.run.file(JOB_FILE))
            except OSError:
                pass
