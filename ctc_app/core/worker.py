"""Runs training/evaluation jobs in a separate process.

The UI stays responsive and a crashing job cannot take the app down. Events
(see engine.py) arrive through a queue; the UI polls it. Stopping is
cooperative: the job finishes its current episode, saves what it has and
then emits "finished".

Extra events emitted here:
    {"type": "finished"}
    {"type": "error", "traceback": str}
"""

import json
import multiprocessing as mp
import os
import queue as queue_module
import time
import traceback

TRAIN = "train"
EVALUATE = "evaluate"
TRAIN_EVALUATE = "train_evaluate"
PAPER = "paper"

# Written into the run folder while the job process runs, so that a later
# session of the app can find jobs left running (see jobs.JobManager).
JOB_FILE = "job.json"


def _job_main(kind, config, run_dir, model_path, events, stop_event):
    job_file = os.path.join(run_dir, JOB_FILE)
    with open(job_file, "w") as f:
        json.dump({"pid": os.getpid(), "kind": kind, "started": time.time()}, f)
    try:
        _run_job(kind, config, run_dir, model_path, events, stop_event)
    finally:
        try:
            os.remove(job_file)
        except OSError:
            pass


def _run_job(kind, config, run_dir, model_path, events, stop_event):
    try:
        from ctc_app.core import engine
        from ctc_app.core.config import RunConfig
        from ctc_app.core.runs import Run

        cfg = RunConfig.from_dict(config)
        run = Run(run_dir)

        def emit(event):
            if event["type"] == "log":
                run.log(event["message"])
            events.put(event)

        model = None
        if kind in (TRAIN, TRAIN_EVALUATE):
            model = engine.train(cfg, run, emit, stop_event.is_set)
        elif model_path:
            emit({"type": "log", "message": "Loading model %s" % model_path})
            model = engine.load_model(model_path, cfg.train)
        if kind in (EVALUATE, TRAIN_EVALUATE) and not stop_event.is_set():
            engine.evaluate(cfg, run, emit, model, stop_event.is_set)
        if kind == PAPER:
            from ctc_app.core import paper

            paper.run_job(cfg, run, model, emit, stop_event.is_set)
        events.put({"type": "finished"})
    except Exception:
        tb = traceback.format_exc()
        try:
            from ctc_app.core.runs import Run

            Run(run_dir).log(tb)
        except Exception:
            pass
        events.put({"type": "error", "traceback": tb})


class Job:
    def __init__(self, kind, config, run_dir, model_path=None):
        ctx = mp.get_context("spawn")
        self.kind = kind
        self.run_dir = run_dir
        self.events = ctx.Queue()
        self.stop_event = ctx.Event()
        self.process = ctx.Process(
            target=_job_main,
            args=(kind, config, run_dir, model_path, self.events, self.stop_event),
            daemon=True,
        )

    def start(self):
        self.process.start()

    def stop(self):
        """Asks the job to stop after the current episode."""
        self.stop_event.set()

    def kill(self):
        """Ends the process immediately (terminate, then kill if needed)."""
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=3)

    def is_alive(self):
        return self.process.is_alive()

    def poll(self, limit=1000):
        """Events received since the last poll."""
        out = []
        while len(out) < limit:
            try:
                out.append(self.events.get_nowait())
            except queue_module.Empty:
                break
        return out
