"""The Run page's pipeline: what is switched on decides what starts. Runs offscreen; settings, runs and
market data are redirected to a temporary folder, and no job is started."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from ctc_app.core import jobs, runs
from ctc_app.core.config import RunConfig
from ctc_app.core.runs import Run
from ctc_app.core.worker import EVALUATE, PAPER, TRAIN, TRAIN_EVALUATE
from ctc_app.market import storage
from ctc_app.ui.pipeline import PLACED, Plan, paper_job_config
from ctc_app.ui.settings_panel import Settings


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("CTC_APP_SETTINGS", str(tmp_path / "settings.ini"))
    (tmp_path / "runs").mkdir()
    (tmp_path / "market").mkdir()
    monkeypatch.setattr(storage, "ROOT", str(tmp_path / "market"))
    monkeypatch.setattr(runs.list_runs, "__defaults__", (str(tmp_path / "runs"),))
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)

    from ctc_app.ui.main_window import MainWindow

    w = MainWindow()
    w.jobs.runs_root = str(tmp_path / "runs")
    w.warnings_shown = shown
    w.runs_dir = str(tmp_path / "runs")
    w.submitted = []
    w.jobs.submit = lambda kind, cfg, model=None: w.submitted.append((kind, cfg, model)) or _Entry(len(w.submitted))
    w._tick = lambda: None
    w._model_fits = lambda *a, **k: True  # the models in these tests are placeholders
    yield w
    w._poll.stop()
    w._panel_timer.stop()
    w.data_page._timer.stop()
    w.close()


class _Entry:
    def __init__(self, id):
        self.id = id


def make_model(window, name="saved", **env):
    """A run folder with a (placeholder) model of the current simulator."""
    cfg = RunConfig(name=name)
    cfg.train.algorithm = "DQN"
    for k, v in env.items():
        setattr(cfg.env, k, v)
    run = Run.create(cfg, root=window.runs_dir)
    write_placeholder_model(run.model_path)
    window.pipeline.refresh_models()
    return run


def write_placeholder_model(path):
    """The layout of a stable-baselines3 archive, without a network in it."""
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data", "{}")
        z.writestr("policy.pth", b"x")


def synthetic(window):
    """Data that needs no files: the periods of market data would have to be typed in."""
    window.source.source.setCurrentIndex(window.source.source.findData("synthetic"))


def test_every_setting_is_placed_in_exactly_one_card():
    assert len(PLACED) == len(set(PLACED))
    assert set(PLACED) == set(Settings.all_keys())


def test_plan_labels():
    assert Plan(train=True, evaluate=True).label() == "Train + Evaluate"
    assert Plan(train=True, evaluate=False).label() == "Train"
    assert Plan(model="existing", train=False, evaluate=True).label() == "Evaluate"
    assert Plan(model="baselines", train=False, evaluate=True).label() == "Evaluate baselines"
    assert Plan(model="baselines", train=False, evaluate=True, source="paper").label() == "Paper trade"
    assert Plan(train=True, evaluate=True, source="paper").label() == "Train + Paper trade"
    assert Plan(train=False, evaluate=False).label() == ""


def test_a_new_model_has_to_be_trained_and_baselines_cannot(window):
    p = window.pipeline
    assert p.plan().model == "new" and p.plan().train
    assert not p.training_card.check.isEnabled()  # locked on
    p.model_baselines.setChecked(True)
    assert not p.plan().train and not p.training_card.check.isEnabled()
    assert p.run_button.text().endswith("Evaluate baselines")
    p.evaluation_card.check.setChecked(False)
    assert not p.run_button.isEnabled()
    p.model_new.setChecked(True)
    assert p.plan().train


def test_no_saved_model_means_nothing_to_select(window):
    assert not window.pipeline.model_existing.isEnabled()


def test_only_models_of_the_current_simulator_are_offered(window):
    make_model(window, "current")
    old = Run.create(RunConfig(name="old"), root=window.runs_dir)
    write_placeholder_model(old.model_path)
    cfg = old.config().to_dict()
    cfg["sim_version"] = 1
    import json

    with open(old.file("config.json"), "w") as f:
        json.dump(cfg, f)
    window.pipeline.refresh_models()
    assert window.pipeline.model_combo.count() == 1


def test_a_model_left_incomplete_by_a_killed_job_is_not_offered(window):
    import torch

    good = make_model(window, "good")
    broken = Run.create(RunConfig(name="broken"), root=window.runs_dir)
    # What the user's run 20261210-154824 contained: only the optimizer state at the end of the archive.
    torch.save({"state": {}, "param_groups": []}, broken.model_path)
    window.pipeline.refresh_models()
    offered = [window.pipeline.model_combo.itemData(i) for i in range(window.pipeline.model_combo.count())]
    assert offered == [good.model_path]


def test_checking_an_incomplete_model_reports_it_instead_of_crashing(tmp_path):
    import torch

    from ctc_app.core.compat import check_model, model_file_problem

    path = str(tmp_path / "model.zip")
    torch.save({"state": {}, "param_groups": []}, path)
    assert "incomplete" in model_file_problem(path)
    errors, warnings = check_model(path, RunConfig())
    assert errors and "incomplete" in errors[0] and "stopped while saving" in errors[0]
    with open(path, "wb") as f:
        f.write(b"not a zip")
    assert "not a readable archive" in model_file_problem(path)
    assert model_file_problem(str(tmp_path / "missing.zip")).startswith("not a readable")
    write_placeholder_model(path)
    assert model_file_problem(path) == ""


def test_a_model_that_cannot_be_checked_gives_a_message_not_a_crash(window, monkeypatch):
    from ctc_app.core import compat
    from ctc_app.ui.main_window import MainWindow

    def boom(path, cfg):
        raise RuntimeError("cannot open")

    monkeypatch.setattr(compat, "check_model", boom)
    assert MainWindow._model_fits(window, "some/model.zip", RunConfig(), continuing=False) is False
    assert any("cannot open" in text for text in window.warnings_shown)


def test_selecting_a_model_loads_and_locks_its_settings(window):
    run = make_model(window, side="BUY", inventory=2.0)
    p = window.pipeline
    assert p.model_existing.isEnabled()
    p.model_existing.setChecked(True)
    cfg, _ = p.current_config()
    assert cfg.train.init_model == run.model_path
    assert cfg.env.side == "BUY" and cfg.env.inventory == 2.0 and cfg.train.algorithm == "DQN"
    assert not window.settings.editor("env", "side").isEnabled()  # defines the model
    assert window.settings.editor("env", "inventory").isEnabled()
    p.model_new.setChecked(True)
    assert window.settings.editor("env", "side").isEnabled()
    assert p.current_config()[0].train.init_model == ""


def test_config_survives_a_round_trip(window):
    p = window.pipeline
    cfg = RunConfig(name="roundtrip")
    cfg.env.side, cfg.env.inventory, cfg.train.episodes, cfg.eval.limit_levels = "BUY", 0.5, 123, [-3, 3]
    cfg.paper.venue, cfg.paper.symbol, cfg.paper.mode, cfg.paper.every_min = "kraken", "ETH/USD", "repeat", 7.5
    cfg.data.source = "synthetic"
    p.set_config(cfg)
    got, errors = p.current_config()
    assert not errors
    assert (got.name, got.env.side, got.env.inventory, got.train.episodes, got.eval.limit_levels) == (
        "roundtrip", "BUY", 0.5, 123, [-3, 3])
    assert (got.paper.venue, got.paper.symbol, got.paper.mode, got.paper.every_min) == (
        "kraken", "eth/usd".upper(), "repeat", 7.5)
    assert got.data.source == "synthetic" and got.strategy == "execution"


def test_file_sources_are_shown_as_market_data(window):
    cfg = RunConfig()
    assert cfg.data.source == "files"
    window.pipeline.set_config(cfg)
    assert window.pipeline.current_config()[0].data.source == "market"


def test_state_is_restored(window):
    run = make_model(window)
    p = window.pipeline
    p.show_evaluate(run)
    state = p.state()
    assert state == {"model": "existing", "train": False, "evaluate": True, "source": "market"}
    cfg, _ = p.current_config()
    p.set_config(RunConfig())
    p.set_config(cfg, state)
    assert p.state() == state


def test_a_model_that_is_gone_is_never_replaced_by_another(window):
    make_model(window, "other")
    cfg = RunConfig()
    cfg.train.init_model = os.path.join(window.runs_dir, "missing", "model.zip")
    window.pipeline.set_config(cfg, {"model": "existing", "train": False, "evaluate": True, "source": "market"})
    assert window.pipeline.plan().model == "new" and window.pipeline.plan().train


def test_start_run_queues_what_is_switched_on(window):
    synthetic(window)
    p = window.pipeline
    window.start_run()
    assert [k for k, _, _ in window.submitted] == [TRAIN_EVALUATE]

    p.evaluation_card.check.setChecked(False)
    window.start_run()
    assert window.submitted[-1][0] == TRAIN

    p.evaluation_card.check.setChecked(True)
    p.model_baselines.setChecked(True)
    window.start_run()
    kind, cfg, model = window.submitted[-1]
    assert kind == EVALUATE and model is None and cfg.train.init_model == ""


def test_start_run_evaluates_the_selected_model_without_training(window):
    synthetic(window)
    run = make_model(window)
    p = window.pipeline
    p.model_existing.setChecked(True)
    p.training_card.check.setChecked(False)
    window.start_run()
    kind, cfg, model = window.submitted[-1]
    assert kind == EVALUATE and model == run.model_path


def test_start_run_continues_training_the_selected_model(window):
    synthetic(window)
    run = make_model(window)
    window.pipeline.model_existing.setChecked(True)
    window.start_run()
    kind, cfg, model = window.submitted[-1]
    assert kind == TRAIN_EVALUATE and model is None and cfg.train.init_model == run.model_path


def test_paper_trading_the_baselines(window):
    p = window.pipeline
    p.model_baselines.setChecked(True)
    p.eval_paper.setChecked(True)
    p.paper_venue.setCurrentText("kraken")
    p.paper_symbol.setCurrentText("btc/usd")
    window.start_run()
    kind, cfg, model = window.submitted[-1]
    assert kind == PAPER and model is None
    assert (cfg.data.source, cfg.data.venue, cfg.data.symbol) == ("market", "kraken", "BTC/USD")
    assert cfg.paper.model == "" and cfg.paper.baselines


def test_training_then_paper_trading_follows_a_finished_training(window):
    synthetic(window)
    p = window.pipeline
    p.eval_paper.setChecked(True)
    assert p.run_button.text().endswith("Train + Paper trade")
    window.start_run()
    kind, cfg, _ = window.submitted[-1]
    assert kind == TRAIN and window._chains  # paper trading waits for the training
    entry_id = next(iter(window._chains))

    trained = make_model(window, "trained")
    entry = type("E", (), {"id": entry_id, "status": jobs.FINISHED, "run": trained})()
    before = len(window.submitted)
    window._after_training(entry)
    kind, pcfg, model = window.submitted[-1]
    assert len(window.submitted) == before + 1
    assert kind == PAPER and model == trained.model_path and pcfg.paper.model == trained.model_path


def test_no_paper_trading_after_a_stopped_training(window):
    window._chains[5] = RunConfig()
    entry = type("E", (), {"id": 5, "status": jobs.STOPPED, "run": make_model(window)})()
    window._after_training(entry)
    assert not window.submitted and not window._chains


def test_paper_job_config_takes_the_models_trade(window):
    run = make_model(window, side="BUY", inventory=3.0, horizon=60, step_seconds=10)
    current = RunConfig()
    current.paper.venue, current.paper.symbol = "bitfinex", "BTC/USD"
    current.eval.limit_levels = [-1, 1]
    cfg, problems = paper_job_config(current, run.model_path)
    assert not problems
    assert (cfg.env.side, cfg.env.inventory, cfg.env.horizon) == ("BUY", 3.0, 60)
    assert cfg.eval.limit_levels == [-1, 1] and cfg.paper.side == "BUY" and cfg.paper.inventory == 3.0
    assert cfg.name == "paper-" + run.name


def test_paper_job_config_needs_a_market():
    cfg, problems = paper_job_config(RunConfig(), None)
    assert any("market" in p for p in problems)


def test_runs_page_actions_set_the_pipeline_up(window):
    run = make_model(window)
    window.evaluate_run(run)
    assert window.pages.currentWidget() is window.run_page
    assert window.pipeline.state() == {"model": "existing", "train": False, "evaluate": True, "source": "market"}
    window.paper_run(run)
    assert window.pipeline.state() == {"model": "existing", "train": False, "evaluate": True, "source": "paper"}
    window.use_run_settings(run)
    assert window.pipeline.plan().model == "new" and window.pipeline.plan().train


def test_the_split_is_by_hours_of_data_not_by_time(window):
    hour = 3_600_000_000
    window.source._ranges = [(0, 100 * hour), (1000 * hour, 1001 * hour)]  # a long gap, then an hour
    start, cut, end = window.source._split_point()
    assert (start, end) == (0, 1001 * hour)
    assert cut == int(70.7 * hour) // 60_000_000 * 60_000_000  # 70% of the 101 hours of data


def test_a_period_that_ends_before_it_starts_is_reported_only_when_it_matters(window):
    p = window.pipeline
    window.source.source.setCurrentIndex(window.source.source.findData("market"))
    window.source.train_start.set_text("2026-11-02 00:00")
    window.source.train_end.set_text("2026-11-01 00:00")
    window.source.test_start.set_text("2026-11-03 00:00")
    window.source.test_end.set_text("2026-11-04 00:00")
    assert "training period" in p.problems.text()
    p.model_baselines.setChecked(True)  # no training, so its period does not matter
    assert "training period" not in p.problems.text()
