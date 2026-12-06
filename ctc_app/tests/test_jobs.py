"""Job queue tests with real job processes. Run: python -m pytest ctc_app/tests"""

import os
import time

import psutil
import pytest

from ctc_app.core import jobs
from ctc_app.core.config import RunConfig
from ctc_app.core.worker import EVALUATE, JOB_FILE, TRAIN, Job
from ctc_app.core.runs import Run

TEST_FILE = "data/events/ob-test.tsv"
TRAIN_FILE = "data/events/ob-train.tsv"


def config(name, episodes=20):
    cfg = RunConfig(name=name)
    cfg.data.train_files = [TRAIN_FILE]
    cfg.data.test_files = [TEST_FILE]
    cfg.eval.episodes = episodes
    cfg.train.episodes = 100_000  # long enough to still be running when stopped
    cfg.train.lstm_units = 16
    return cfg


def run_until(manager, condition, timeout=120):
    t = time.time()
    events = []
    while not condition() and time.time() - t < timeout:
        events += manager.tick()
        time.sleep(0.05)
    assert condition(), "timed out"
    return events


def test_queue_runs_jobs_in_order_one_at_a_time(tmp_path):
    m = jobs.JobManager(runs_root=str(tmp_path), max_parallel=1)
    a = m.submit(EVALUATE, config("a"))
    b = m.submit(EVALUATE, config("b"))
    c = m.submit(EVALUATE, config("c"))
    m.stop(c)  # cancel while queued
    m.tick()
    assert a.status == jobs.RUNNING and b.status == jobs.QUEUED and c.status == jobs.CANCELLED
    events = run_until(m, lambda: a.status in jobs.DONE and b.status in jobs.DONE)
    assert a.status == jobs.FINISHED and b.status == jobs.FINISHED
    started = [e.id for e, ev in events if ev["type"] == "started"]
    assert started == [b.id]  # a was started by the first tick
    assert a.ended <= b.started
    assert c.run is None  # never started
    for entry in (a, b):
        assert entry.eval_result is not None
        assert not os.path.exists(entry.run.file(JOB_FILE))


def test_force_stop_ends_the_process(tmp_path):
    m = jobs.JobManager(runs_root=str(tmp_path))
    e = m.submit(TRAIN, config("long"))
    run_until(m, lambda: len(e.train_records) >= 3)
    pid = e.pid
    assert os.path.exists(e.run.file(JOB_FILE))
    assert e.usage() is not None
    m.force_stop(e)
    assert e.status == jobs.KILLED
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert not os.path.exists(e.run.file(JOB_FILE))
    assert len(Run(e.run.path).train_episodes()) >= 3  # recorded episodes are kept


def test_graceful_stop_saves_the_model(tmp_path):
    m = jobs.JobManager(runs_root=str(tmp_path))
    e = m.submit(TRAIN, config("graceful"))
    run_until(m, lambda: len(e.train_records) >= 3)
    m.stop(e)
    assert e.status == jobs.STOPPING
    run_until(m, lambda: e.status in jobs.DONE)
    assert e.status == jobs.STOPPED
    assert e.run.has_model()


def test_jobs_of_an_earlier_session_are_found_and_killed(tmp_path):
    cfg = config("orphan")
    run = Run.create(cfg, root=str(tmp_path))
    job = Job(TRAIN, cfg.to_dict(), run.path)  # started outside any manager
    job.start()
    try:
        t = time.time()
        while not os.path.exists(run.file(JOB_FILE)) and time.time() - t < 30:
            time.sleep(0.05)
        # A stale job file of a process that no longer exists is cleaned up.
        stale = Run.create(config("stale"), root=str(tmp_path))
        with open(stale.file(JOB_FILE), "w") as f:
            f.write('{"pid": 999999, "kind": "train"}')

        m = jobs.JobManager(runs_root=str(tmp_path))
        found = m.scan_orphans()
        assert [e.pid for e in found] == [job.process.pid]
        assert found[0].status == jobs.ORPHANED
        assert not os.path.exists(stale.file(JOB_FILE))
        assert m.scan_orphans() == []  # not added twice

        pid = job.process.pid
        m.force_stop(found[0])
        # (Here the orphan is our own child, which psutil reaps, so
        # multiprocessing cannot report its exit; check the pid instead.)
        assert not psutil.pid_exists(pid)
        assert found[0].status == jobs.KILLED
    finally:
        job.kill()


def test_model_compatibility_check(tmp_path):
    from ctc_app.core import engine
    from ctc_app.core.compat import check_model

    cfg = config("model")
    cfg.train.episodes = 3
    run = Run.create(cfg, root=str(tmp_path))
    engine.train(cfg, run, lambda e: None)

    assert check_model(run.model_path, cfg) == ([], [])

    other = config("other")
    other.train.lstm_units = cfg.train.lstm_units
    other.env.level_min, other.env.level_max = -50, 50  # 101 instead of 21 actions
    errors, _ = check_model(run.model_path, other)
    assert any("21 price levels" in e and "give 101" in e for e in errors)

    other = config("other")
    other.env.lookback = 30
    errors, _ = check_model(run.model_path, other)
    assert any("lookback 30" in e for e in errors)

    other = config("other")
    other.env.step_seconds, other.env.level_unit = 5, "usd"
    errors, warnings = check_model(run.model_path, other)
    assert errors == []
    assert any("decision interval 10" in w for w in warnings) and any("price level unit bps" in w for w in warnings)

    # Continuing training refuses an incompatible model with a readable error.
    other = config("other")
    other.env.level_min = -20
    other.train.init_model = run.model_path
    with pytest.raises(ValueError, match="price levels"):
        engine.train(other, None, lambda e: None)


def test_continuing_applies_the_current_training_settings(tmp_path):
    from ctc_app.core import engine

    cfg = config("first")
    cfg.train.episodes = 30
    cfg.train.learning_rate = 1e-3
    run = Run.create(cfg, root=str(tmp_path))
    engine.train(cfg, run, lambda e: None)

    more = config("second")
    more.train.episodes = 5
    more.train.init_model = run.model_path
    more.train.learning_rate = 1e-5
    more.train.exploration_initial = more.train.exploration_final = 0.2
    more.train.buffer_size = 1234
    eps = []
    model = engine.train(more, None, lambda e: e["type"] == "train_episode" and eps.append(e["record"]["epsilon"]))
    assert model.learning_rate == 1e-5
    assert model.lr_schedule(1.0) == pytest.approx(1e-5)
    assert model.replay_buffer.buffer_size == 1234
    assert eps and all(e == pytest.approx(0.2) for e in eps)


def test_models_of_an_older_simulator_are_refused(tmp_path):
    import json

    from ctc_app.core.compat import check_model, check_trained_config

    cfg = config("model")
    cfg.train.episodes = 3
    run = Run.create(cfg, root=str(tmp_path))
    from ctc_app.core import engine

    engine.train(cfg, run, lambda e: None)
    with open(run.file("config.json")) as f:
        saved = json.load(f)
    assert check_trained_config(saved, cfg) == ([], [])
    saved.pop("sim_version")  # as in runs from before versioning
    errors, _ = check_trained_config(saved, cfg)
    assert any("older simulator" in e for e in errors)
    with open(run.file("config.json"), "w") as f:
        json.dump(saved, f)
    errors, _ = check_model(run.model_path, cfg)
    assert any("older simulator" in e for e in errors)
