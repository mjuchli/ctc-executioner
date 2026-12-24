"""Main window: panels, run controls and job event handling."""

import copy
import json
import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
    QToolBar,
)

from ctc_app.core import jobs
from ctc_app.core.config import RunConfig
from ctc_app.core.episodes import AGENT
from ctc_app.core.worker import EVALUATE, PAPER, TRAIN, TRAIN_EVALUATE
from ctc_app.ui.common import app_settings
from ctc_app.ui.data_panel import DataPanel
from ctc_app.ui.evaluation_view import EvaluationView
from ctc_app.ui.jobs_panel import KIND_NAMES, JobsPanel
from ctc_app.ui.paper_setup import PaperSetup
from ctc_app.ui.paper_view import PaperView
from ctc_app.ui.replay_view import ReplayView
from ctc_app.ui.runs_view import RunsView
from ctc_app.ui.settings_panel import SettingsPanel
from ctc_app.ui.training_view import TrainingView

DEFAULT_TRAIN = "data/events/ob-train.tsv"
DEFAULT_TEST = "data/events/ob-test.tsv"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CTC Executioner — Backtesting")
        self.resize(1500, 950)
        self.jobs = jobs.JobManager()
        self.shown = None  # the job whose progress the views show

        self.data = DataPanel()
        self.settings = SettingsPanel()
        self.settings.data_provider = self.data.apply_to
        self.model_choice = self.settings._editors[("train", "init_model")][0]
        self.model_choice.config_provider = lambda: self.current_config()[0]
        self.training = TrainingView()
        self.evaluation = EvaluationView()
        self.replay = ReplayView()
        self.runs = RunsView()
        self.paper = PaperView()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)

        side = QTabWidget()
        side.addTab(self.data, "Data")
        side.addTab(self.settings, "Settings")
        self.paper_setup = PaperSetup(self.data.market.live_pair)
        side.addTab(self.paper_setup, "Paper")
        dock = QDockWidget("Setup")
        dock.setObjectName("setup")
        dock.setWidget(side)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        dock.setMinimumWidth(440)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.training, "Training")
        self.tabs.addTab(self.evaluation, "Evaluation")
        self.tabs.addTab(self.replay, "Episode replay")
        self.tabs.addTab(self.paper, "Paper trading")
        self.tabs.addTab(self.runs, "Runs")
        self.tabs.addTab(self.log_view, "Log")
        self.setCentralWidget(self.tabs)
        self.tabs.currentChanged.connect(self._tab_changed)

        self.jobs_panel = JobsPanel(self.jobs)
        self.jobs_panel.showRequested.connect(self.show_job)
        self.jobs_dock = QDockWidget("Jobs")
        self.jobs_dock.setObjectName("jobs")
        self.jobs_dock.setWidget(self.jobs_panel)
        self.jobs_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.jobs_dock)
        self.resizeDocks([self.jobs_dock], [170], Qt.Orientation.Vertical)

        view = self.menuBar().addMenu("View")
        toggle_jobs = self.jobs_dock.toggleViewAction()
        toggle_jobs.setText("Jobs panel")
        toggle_jobs.setShortcut(QKeySequence("Ctrl+J"))
        view.addAction(toggle_jobs)
        toggle_setup = dock.toggleViewAction()
        toggle_setup.setText("Setup panel (data and settings)")
        view.addAction(toggle_setup)

        self._build_toolbar()
        self.state_label = QLabel("Idle")
        self.statusBar().addPermanentWidget(self.state_label)

        self.data.changed.connect(self._validate)
        self.data.log.connect(self.log)
        self.settings.changed.connect(self._validate)
        self.settings.presetLoaded.connect(lambda cfg: self.data.set_config(cfg.data))
        self.training.episodeClicked.connect(self._replay_training)
        self.evaluation.episodeRequested.connect(self._replay_evaluation)
        self.runs.openRun.connect(self.open_run)
        self.paper.openResults.connect(self._paper_results)
        self.runs.useSettings.connect(self.use_run_settings)
        self.runs.evaluateRun.connect(self.evaluate_run)

        self._poll = QTimer(self)
        self._poll.timeout.connect(self._tick)
        self._poll.start(100)
        self._panel_timer = QTimer(self)
        self._panel_timer.timeout.connect(self.jobs_panel.refresh)
        self._panel_timer.start(1000)

        self._restore_config()
        self._update_controls()
        QTimer.singleShot(0, self._find_orphans)

    # Toolbar ----------------------------------------------------------------

    def _build_toolbar(self):
        bar = QToolBar("Run")
        bar.setObjectName("run")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(bar)
        self.act_train_eval = QAction("▶ Train + Evaluate", self)
        self.act_train_eval.setShortcut(QKeySequence("Ctrl+R"))
        self.act_train_eval.setToolTip(
            "Train a new agent on the training files, then evaluate it and all baselines on the test files (Ctrl+R). "
            "If a job is running, the new one is queued with the current settings."
        )
        self.act_train_eval.triggered.connect(lambda: self.start(TRAIN_EVALUATE))
        self.act_train = QAction("Train only", self)
        self.act_train.setToolTip("Train without evaluating.")
        self.act_train.triggered.connect(lambda: self.start(TRAIN))
        self.act_baselines = QAction("Evaluate baselines", self)
        self.act_baselines.setToolTip("Evaluate only the baseline strategies on the test files (no agent).")
        self.act_baselines.triggered.connect(lambda: self.start(EVALUATE))
        self.act_stop = QAction("■ Stop", self)
        self.act_stop.setShortcut(QKeySequence("Ctrl+."))
        self.act_stop.setToolTip(
            "Stop the job shown in the views after its current episode; the model trained so far is saved "
            "(Ctrl+.). Use the Jobs panel to stop other jobs or to force a stop."
        )
        self.act_stop.triggered.connect(self.stop)
        self.act_paper = QAction("▶ Paper trade", self)
        self.act_paper.setToolTip(
            "Trade on the live order book with simulated fills (nothing is sent to the exchange), as set up in "
            "Setup → Paper. Runs as a job; watch it in the Paper trading tab."
        )
        self.act_paper.triggered.connect(self.start_paper)
        for a in (self.act_train_eval, self.act_train, self.act_baselines):
            bar.addAction(a)
        bar.addSeparator()
        bar.addAction(self.act_paper)
        bar.addSeparator()
        bar.addAction(self.act_stop)
        bar.addSeparator()
        self.model_label = QLabel()
        self.model_label.setToolTip("What the next training does. Change it in Settings → Training → Model.")
        bar.addWidget(self.model_label)

    def _update_controls(self):
        active, queued = self.jobs.active(), self.jobs.queued()
        self.act_stop.setEnabled(self.shown is not None and self.shown.status in (jobs.RUNNING, jobs.QUEUED))
        verb = "Queue" if active else "Start"
        self.act_train_eval.setText("▶ %s Train + Evaluate" % verb)
        self.state_label.setText("%d running · %d queued" % (len(active), len(queued)) if active or queued else "Idle")

    # Config ---------------------------------------------------------------

    def current_config(self):
        cfg = RunConfig()
        errors = self.settings.apply_to(cfg)
        self.data.apply_to(cfg.data)
        self.paper_setup.apply_to(cfg.paper)
        return cfg, errors

    def _validate(self):
        cfg, errors = self.current_config()
        self.settings.show_problems(errors + cfg.validate(), cfg.warnings())
        self.model_choice.refresh_status()
        if cfg.train.init_model:
            name = os.path.basename(os.path.dirname(cfg.train.init_model)) or cfg.train.init_model
            self.model_label.setText("  Model: continues <b>%s</b>" % name)
        else:
            self.model_label.setText("  Model: <b>new</b>")

    def _restore_config(self):
        raw = app_settings().value("last_config")
        cfg = None
        if raw:
            try:
                cfg = RunConfig.from_dict(json.loads(raw))
            except Exception:
                cfg = None
        if cfg is None:
            cfg = RunConfig()
            cfg.data.train_files = [DEFAULT_TRAIN] if os.path.exists(DEFAULT_TRAIN) else []
            cfg.data.test_files = [DEFAULT_TEST] if os.path.exists(DEFAULT_TEST) else []
        for change in cfg.upgrade_defaults():
            QTimer.singleShot(0, lambda c=change: self.log("Updated setting from an old default: " + c))
        self.settings.set_config(cfg)
        self.data.set_config(cfg.data)
        self.paper_setup.set_config(cfg.paper)

    def _save_config(self):
        cfg, _ = self.current_config()
        app_settings().setValue("last_config", json.dumps(cfg.to_dict()))

    # Jobs -------------------------------------------------------------------

    def start(self, kind, cfg=None, model_path=None):
        """Queues a job with the current settings (or cfg); it starts as soon
        as a slot is free (see the Jobs panel)."""
        if cfg is None:
            cfg, errors = self.current_config()
            if errors:
                QMessageBox.warning(self, "Settings", "\n".join(errors))
                return
        problems = cfg.validate()
        if kind == EVALUATE:
            problems = [p for p in problems if "training file" not in p]
        if problems:
            QMessageBox.warning(self, "Cannot start", "\n".join(problems))
            return
        model = model_path or (cfg.train.init_model if kind != EVALUATE else "")
        if model and not self._model_fits(model, cfg, continuing=kind != EVALUATE):
            return
        self._save_config()
        entry = self.jobs.submit(kind, copy.deepcopy(cfg), model_path)
        self.log("Queued job #%d: %s (%s)" % (entry.id, KIND_NAMES[kind], cfg.name))
        self._tick()

    def start_paper(self):
        """Queues a paper trading job as set up in Setup → Paper."""
        current, errors = self.current_config()
        if errors:
            QMessageBox.warning(self, "Settings", "\n".join(errors))
            return
        cfg, model, problems = self.paper_setup.job_config(current)
        if problems:
            QMessageBox.warning(self, "Cannot start paper trading", "\n".join(problems))
            return
        if model and not self._model_fits(model, cfg, continuing=False):
            return
        self._save_config()
        entry = self.jobs.submit(PAPER, cfg, model)
        p = cfg.paper
        self.log("Queued job #%d: paper trade %s %g %s on %s (%s)" % (
            entry.id, cfg.env.side.lower(), cfg.env.inventory, cfg.data.symbol, cfg.data.venue,
            "once" if p.mode == "once" else "every %.1f min" % p.every_min))
        self._tick()

    def _paper_results(self):
        entry = self.shown
        if entry is not None and entry.eval_result is not None:
            self.evaluation.load(entry.eval_result, entry.config)
            self.tabs.setCurrentWidget(self.evaluation)

    def _model_fits(self, path, cfg, continuing):
        """Checks a model against the settings; asks on warnings."""
        from ctc_app.core.compat import check_model

        errors, warnings = check_model(path, cfg)
        what = "continue training from" if continuing else "evaluate"
        if errors:
            advice = (
                "\n\nTo train a new model, choose \"New model\" in Settings → Training → Model. To keep using "
                "this model, load its run's settings (Runs tab → select the run → Use settings)."
                if continuing else ""
            )
            QMessageBox.warning(
                self, "Model does not fit the settings",
                "Cannot %s this model:\n%s\n\n%s%s" % (what, path, "\n".join("• " + e for e in errors), advice),
            )
            return False
        if warnings:
            answer = QMessageBox.question(
                self, "Model was trained differently",
                "This model was trained under different assumptions, so its actions may mean something "
                "else now:\n\n%s\n\n%s it anyway?" % ("\n".join("• " + w for w in warnings), what.capitalize()),
            )
            return answer == QMessageBox.StandardButton.Yes
        return True

    def stop(self):
        if self.shown is not None:
            self.jobs.stop(self.shown)
            self.log("Stopping job #%d after the current episode…" % self.shown.id)
            self._update_controls()

    def _source_name(self):
        """Name of the run whose results the views show (for the replay)."""
        if self.shown is not None:
            return self.shown.name
        return getattr(self, "_opened_run", "")

    def show_job(self, entry):
        """Shows a job's progress and results in the Training and Evaluation views."""
        self.shown = entry
        self.replay.clear()
        self.replay.set_config(entry.config)
        if entry.kind == PAPER:
            self.paper.show_entry(entry)
            if entry.eval_result is not None:
                self.evaluation.load(entry.eval_result, entry.config)
            self.tabs.setCurrentWidget(self.paper)
            self.setWindowTitle("CTC Executioner — job #%d: %s (%s)" % (entry.id, entry.name, entry.status))
            self._update_controls()
            return
        running = entry.status in jobs.ACTIVE
        self.training.load(entry.train_records, entry.train_target, t_start=entry.started if running else None)
        if entry.eval_result is not None:
            self.evaluation.load(entry.eval_result, entry.config)
        elif running and entry.eval_done:
            self.evaluation.start(entry.eval_total)
            self.evaluation.set_progress(entry.eval_done, entry.eval_total)
        in_eval = entry.eval_result is not None or (entry.eval_done and not entry.train_target) or entry.kind == EVALUATE
        self.tabs.setCurrentWidget(self.evaluation if in_eval else self.training)
        self.setWindowTitle("CTC Executioner — job #%d: %s (%s)" % (entry.id, entry.name, entry.status))
        self._update_controls()

    def _tick(self):
        events = self.jobs.tick()
        for entry, event in events:
            self._handle(entry, event)
        if events:
            self.jobs_panel.refresh()
            self._update_controls()

    def _handle(self, entry, event):
        kind = event["type"]
        shown = entry is self.shown
        if kind == "started":
            self.log("Started job #%d → %s" % (entry.id, entry.run.path))
            if self.shown is None or self.shown.status not in jobs.ACTIVE:
                self.show_job(entry)
        elif kind == "log":
            self.log("#%d: %s" % (entry.id, event["message"]))
        elif kind == "paper_view":
            if shown:
                self.paper.update_view(event)
        elif kind == "paper_episode":
            self.log("#%d: paper execution %d done" % (entry.id, event["done"]))
            if shown:
                self.evaluation.load(event["result"], entry.config)
        elif kind == "train_episode":
            if shown:
                self.training.add(event["record"])
        elif kind == "train_done":
            self.log("#%d: training finished after %d episodes%s." % (entry.id, event["episodes"], " (stopped)" if event["stopped"] else ""))
            if shown and entry.kind == TRAIN_EVALUATE and not event["stopped"]:
                self.evaluation.start(entry.eval_total)
        elif kind == "eval_progress":
            if shown:
                self.evaluation.set_progress(event["done"], event["total"])
        elif kind == "eval_done":
            if shown:
                self.replay.clear()
                self.evaluation.load(event["result"], entry.config)
                self.tabs.setCurrentWidget(self.evaluation)
        elif kind == "error":
            self.log("#%d failed:\n%s" % (entry.id, event["traceback"]))
            QMessageBox.critical(self, "Job #%d failed" % entry.id, event["traceback"][-2000:])
        elif kind == "finished":
            self.log("#%d %s: %s" % (entry.id, entry.status, entry.run.path))
            self.runs.refresh()
        elif kind == "ended" and entry.error and entry.status == jobs.FAILED:
            self.log("#%d: %s" % (entry.id, entry.error))
            self.runs.refresh()
        if shown and kind in ("finished", "ended", "error"):
            self.setWindowTitle("CTC Executioner — job #%d: %s (%s)" % (entry.id, entry.name, entry.status))

    def _find_orphans(self):
        found = self.jobs.scan_orphans()
        if not found:
            return
        self.jobs_panel.refresh()
        self.jobs_dock.show()
        names = "\n".join("• %s (pid %d)" % (e.name, e.pid) for e in found)
        self.log("Jobs left running by an earlier session:\n" + names)
        QMessageBox.information(
            self, "Jobs still running",
            "These jobs were started by an earlier session and are still running:\n\n%s\n\n"
            "They are listed in the Jobs panel, where you can force-stop them." % names,
        )

    # Runs -------------------------------------------------------------------

    def open_run(self, run):
        self.shown = None
        self._opened_run = run.name
        self.replay.clear()
        try:
            self.replay.set_config(run.config())
        except Exception:
            self.replay.set_config(None)
        self._update_controls()
        self.setWindowTitle("CTC Executioner — run %s" % run.name)
        cfg = run.config()
        self.training.load(run.train_episodes(), cfg.train.episodes)
        ev = run.eval()
        if ev:
            self.evaluation.load(ev, cfg)
            self.tabs.setCurrentWidget(self.evaluation)
        else:
            self.tabs.setCurrentWidget(self.training)
        self.log("Opened %s" % run.path)

    def use_run_settings(self, run):
        cfg = run.config()
        cfg.train.init_model = ""
        self.settings.set_config(cfg)
        self.data.set_config(cfg.data)
        self.log("Loaded settings of %s" % run.name)

    def evaluate_run(self, run):
        if not run.has_model():
            QMessageBox.information(self, "Evaluate model", "This run has no saved model.")
            return
        current, errors = self.current_config()
        if errors:
            QMessageBox.warning(self, "Settings", "\n".join(errors))
            return
        cfg = run.config()  # the model only works with its own environment settings
        cfg.name = "eval-" + run.name
        # Test data and evaluation settings from the panels; the training data
        # of the run stays (for the record).
        for name in ("source", "folder", "test_files", "venue", "symbol", "test_start", "test_end", "interval_ms", "depth",
                     "syn_trend", "syn_amplitude", "syn_period", "syn_noise", "syn_train_hours", "syn_test_hours",
                     "syn_seed"):
            setattr(cfg.data, name, getattr(current.data, name))
        cfg.eval = current.eval
        self.start(EVALUATE, cfg=cfg, model_path=run.model_path)

    # Misc -------------------------------------------------------------------

    def _tab_changed(self, index):
        """Opening the replay without a chosen episode shows a sensible one."""
        if self.tabs.widget(index) is not self.replay or self.replay.records:
            return
        result = self.evaluation.result
        if result and result["records"].get(result["baseline"]):
            self._replay_evaluation(0, note="Showing evaluation episode 1. Use ◀ ▶ or the Episodes table of the "
                                             "Evaluation tab to pick another.", switch=False)
        elif self.training.records:
            self._replay_training(self.training.records[-1], note="Showing the latest training episode. Use ◀ ▶ "
                                  "or click a dot in the Training tab's chart to pick another.", switch=False)

    def _replay_evaluation(self, index, note=None, switch=True):
        result = self.evaluation.result
        n = len(result["records"][result["baseline"]])
        episodes = [{name: recs[i] for name, recs in result["records"].items()} for i in range(n)]
        self.replay.set_episodes(episodes, index, kind="evaluation", best=result.get("best_baseline"),
                                 note=note, source=self._source_name())
        if switch:
            self.tabs.setCurrentWidget(self.replay)

    def _replay_training(self, record, note=None, switch=True):
        records = self.training.records
        index = next((i for i, r in enumerate(records) if r is record), len(records) - 1)
        self.replay.set_episodes([{AGENT: r} for r in records], index, kind="training", note=note,
                                 source=self._source_name())
        if switch:
            self.tabs.setCurrentWidget(self.replay)

    def log(self, message):
        self.log_view.appendPlainText(message)
        self.statusBar().showMessage(message.splitlines()[0] if message else "", 8000)

    def closeEvent(self, event):
        active, queued = self.jobs.active(), self.jobs.queued()
        if active or queued:
            answer = QMessageBox.question(
                self, "Quit",
                "%d job(s) running and %d queued. Stop them and quit?\n\nRunning jobs are ended immediately; "
                "episodes recorded so far stay in their run folders." % (len(active), len(queued)),
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.jobs.stop_all()
        self._save_config()
        event.accept()
