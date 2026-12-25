"""Main window: the Run page (pipeline on the left, the shown job's results on the right), the History
page (the saved runs), the Data page, and the Jobs/Log dock. Also job event handling."""

import copy
import json

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QTabWidget,
)

from ctc_app.core import jobs
from ctc_app.core.config import RunConfig
from ctc_app.core.episodes import AGENT
from ctc_app.core.worker import EVALUATE, PAPER, TRAIN, TRAIN_EVALUATE
from ctc_app.ui.common import app_settings
from ctc_app.ui.data_page import DataPage
from ctc_app.ui.data_source import DataSource
from ctc_app.ui.evaluation_view import EvaluationView
from ctc_app.ui.jobs_panel import KIND_NAMES, JobsPanel
from ctc_app.ui.paper_view import PaperView
from ctc_app.ui.pipeline import PipelineView, paper_job_config
from ctc_app.ui.replay_view import ReplayView
from ctc_app.ui.runs_view import RunsView
from ctc_app.ui.settings_panel import Settings
from ctc_app.ui.training_view import TrainingView

TITLE = "CTC Executioner"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(1500, 950)
        self.jobs = jobs.JobManager()
        self.shown = None  # the job whose progress the views show
        self._chains = {}  # id of a training job -> config of the paper trading job that follows it

        self.settings = Settings()
        self.source = DataSource()
        self.pipeline = PipelineView(self.settings, self.source)
        self.training = TrainingView()
        self.evaluation = EvaluationView()
        self.replay = ReplayView()
        self.paper = PaperView()
        self.runs = RunsView()
        self.data_page = DataPage()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)

        # Results of the job shown (or run opened).
        self.tabs = QTabWidget()
        self.tabs.addTab(self.training, "Training")
        self.tabs.addTab(self.evaluation, "Evaluation")
        self.tabs.addTab(self.replay, "Episode replay")
        self.tabs.addTab(self.paper, "Paper trading")
        self.tabs.currentChanged.connect(self._tab_changed)
        self._paper_tab(False)

        self.run_page = QSplitter(Qt.Orientation.Horizontal)
        self.run_page.addWidget(self.pipeline)
        self.run_page.addWidget(self.tabs)
        self.run_page.setStretchFactor(0, 0)
        self.run_page.setStretchFactor(1, 1)
        self.run_page.setSizes([480, 1020])
        self.run_page.setChildrenCollapsible(False)
        self.pipeline.setMinimumWidth(430)

        self.pages = QTabWidget()
        self.pages.addTab(self.run_page, "Run")
        self.pages.addTab(self.runs, "History")
        self.pages.addTab(self.data_page, "Data")
        self.pages.currentChanged.connect(self._page_changed)
        self.setCentralWidget(self.pages)

        self.jobs_panel = JobsPanel(self.jobs)
        self.jobs_panel.showRequested.connect(self.show_job)
        self.dock_tabs = QTabWidget()
        self.dock_tabs.addTab(self.jobs_panel, "Jobs")
        self.dock_tabs.addTab(self.log_view, "Log")
        self.jobs_dock = QDockWidget("Jobs and log")
        self.jobs_dock.setObjectName("jobs")
        self.jobs_dock.setWidget(self.dock_tabs)
        self.jobs_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.jobs_dock)
        self.resizeDocks([self.jobs_dock], [170], Qt.Orientation.Vertical)

        view = self.menuBar().addMenu("View")
        toggle_jobs = self.jobs_dock.toggleViewAction()
        toggle_jobs.setText("Jobs and log panel")
        toggle_jobs.setShortcut(QKeySequence("Ctrl+J"))
        view.addAction(toggle_jobs)

        self.state_label = QLabel("Idle")
        self.statusBar().addPermanentWidget(self.state_label)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.start_run)
        QShortcut(QKeySequence("Ctrl+."), self, activated=self.stop)

        self.pipeline.runRequested.connect(self.start_run)
        self.pipeline.stopRequested.connect(self.stop)
        self.data_page.libraryChanged.connect(self.source.refresh)
        self.training.episodeClicked.connect(self._replay_training)
        self.evaluation.episodeRequested.connect(self._replay_evaluation)
        self.runs.openRun.connect(self.open_run)
        self.runs.useSettings.connect(self.use_run_settings)
        self.runs.evaluateRun.connect(self.evaluate_run)
        self.runs.paperRun.connect(self.paper_run)
        self.paper.openResults.connect(self._paper_results)

        self._poll = QTimer(self)
        self._poll.timeout.connect(self._tick)
        self._poll.start(100)
        self._panel_timer = QTimer(self)
        self._panel_timer.timeout.connect(self.jobs_panel.refresh)
        self._panel_timer.start(1000)

        self._restore_config()
        self._update_controls()
        QTimer.singleShot(0, self._find_orphans)

    def _paper_tab(self, paper):
        """The Paper trading tab is shown for paper jobs, the Training tab for the others."""
        self.tabs.setTabVisible(self.tabs.indexOf(self.paper), paper)
        self.tabs.setTabVisible(self.tabs.indexOf(self.training), not paper)

    def _update_controls(self):
        active, queued = self.jobs.active(), self.jobs.queued()
        can_stop = self.shown is not None and self.shown.status in (jobs.RUNNING, jobs.QUEUED)
        self.pipeline.set_queue_state(bool(active), can_stop)
        self.state_label.setText("%d running · %d queued" % (len(active), len(queued)) if active or queued else "Idle")

    # Config ---------------------------------------------------------------

    def _restore_config(self):
        raw, state = app_settings().value("last_config"), app_settings().value("last_plan")
        cfg = None
        if raw:
            try:
                cfg = RunConfig.from_dict(json.loads(raw))
            except Exception:
                cfg = None
        if cfg is None:
            cfg = RunConfig()
        try:
            state = json.loads(state) if state else None
        except ValueError:
            state = None
        for change in cfg.upgrade_defaults():
            QTimer.singleShot(0, lambda c=change: self.log("Updated setting from an old default: " + c))
        self.pipeline.set_config(cfg, state)

    def _save_config(self):
        cfg, _ = self.pipeline.current_config()
        app_settings().setValue("last_config", json.dumps(cfg.to_dict()))
        app_settings().setValue("last_plan", json.dumps(self.pipeline.state()))

    # Jobs -------------------------------------------------------------------

    def start_run(self):
        """Queues what the pipeline is set up for (see Plan); it starts as soon as a slot is free (see
        the Jobs panel)."""
        plan = self.pipeline.plan()
        cfg, errors = self.pipeline.current_config()
        problems, _ = self.pipeline.problems_for(plan, cfg, errors)
        if problems:
            QMessageBox.warning(self, "Cannot start", "\n".join(problems))
            return
        model = cfg.train.init_model
        if plan.evaluate and plan.source == "paper" and not plan.train:
            self._start_paper(cfg, model)
            return
        if model and not self._model_fits(model, cfg, continuing=plan.train):
            return
        if plan.train:
            kind = TRAIN_EVALUATE if plan.evaluate and plan.source == "market" else TRAIN
        else:
            kind = EVALUATE
        self._save_config()
        entry = self.jobs.submit(kind, copy.deepcopy(cfg), model if kind == EVALUATE and model else None)
        self.log("Queued job #%d: %s (%s)" % (entry.id, KIND_NAMES[kind], cfg.name))
        if plan.train and plan.evaluate and plan.source == "paper":
            self._chains[entry.id] = copy.deepcopy(cfg)
            self.log("Paper trading of the trained model follows when job #%d has finished." % entry.id)
        self._tick()

    def _start_paper(self, current, model):
        """Queues a paper trading job: of a saved model (path), or of the baselines only (model empty)."""
        cfg, problems = paper_job_config(current, model or None)
        if problems:
            QMessageBox.warning(self, "Cannot start paper trading", "\n".join(problems))
            return None
        if model and not self._model_fits(model, cfg, continuing=False):
            return None
        self._save_config()
        entry = self.jobs.submit(PAPER, cfg, model or None)
        p = cfg.paper
        self.log("Queued job #%d: paper trade %s %g %s on %s (%s)" % (
            entry.id, cfg.env.side.lower(), cfg.env.inventory, cfg.data.symbol, cfg.data.venue,
            "once" if p.mode == "once" else "every %.1f min" % p.every_min))
        self._tick()
        return entry

    def _after_training(self, entry):
        """A training job that is followed by paper trading has finished: queue the paper trading."""
        current = self._chains.pop(entry.id, None)
        if current is None or entry.status != jobs.FINISHED or not entry.run.has_model():
            if current is not None:
                self.log("#%d: no paper trading, the training did not finish." % entry.id)
            return
        self._start_paper(current, entry.run.model_path)

    def _paper_results(self):
        entry = self.shown
        if entry is not None and entry.eval_result is not None:
            self.evaluation.load(entry.eval_result, entry.config)
            self.tabs.setCurrentWidget(self.evaluation)

    def _model_fits(self, path, cfg, continuing):
        """Checks a model against the settings; asks on warnings."""
        from ctc_app.core.compat import check_model

        what = "continue training from" if continuing else "evaluate"
        try:
            errors, warnings = check_model(path, cfg)
        except Exception as e:
            QMessageBox.warning(self, "Cannot check the model", "Cannot %s this model:\n%s\n\n%s: %s"
                                % (what, path, type(e).__name__, e))
            return False
        if errors:
            advice = (
                "\n\nTo train a new model, choose \"Configure new\" in the Model card. To keep using this "
                "model, select it again so that its own settings are loaded."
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
        self._paper_tab(entry.kind == PAPER)
        if entry.kind == PAPER:
            self.paper.show_entry(entry)
            if entry.eval_result is not None:
                self.evaluation.load(entry.eval_result, entry.config)
            self.tabs.setCurrentWidget(self.paper)
            self.setWindowTitle("%s — job #%d: %s (%s)" % (TITLE, entry.id, entry.name, entry.status))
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
        self.setWindowTitle("%s — job #%d: %s (%s)" % (TITLE, entry.id, entry.name, entry.status))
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
            self._chains.pop(entry.id, None)
            self.log("#%d failed:\n%s" % (entry.id, event["traceback"]))
            QMessageBox.critical(self, "Job #%d failed" % entry.id, event["traceback"][-2000:])
        elif kind == "finished":
            self.log("#%d %s: %s" % (entry.id, entry.status, entry.run.path))
            self.runs.refresh()
            self.pipeline.refresh_models()
            self.pipeline.refresh()
            self._after_training(entry)
        elif kind == "ended" and entry.error and entry.status == jobs.FAILED:
            self.log("#%d: %s" % (entry.id, entry.error))
            self.runs.refresh()
            self._chains.pop(entry.id, None)
        if shown and kind in ("finished", "ended", "error"):
            self.setWindowTitle("%s — job #%d: %s (%s)" % (TITLE, entry.id, entry.name, entry.status))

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

    # History (saved runs) --------------------------------------------------

    def open_run(self, run):
        self.shown = None
        self._opened_run = run.name
        self.replay.clear()
        try:
            self.replay.set_config(run.config())
        except Exception:
            self.replay.set_config(None)
        self._update_controls()
        self.setWindowTitle("%s — run %s" % (TITLE, run.name))
        cfg = run.config()
        self._paper_tab(False)
        self.training.load(run.train_episodes(), cfg.train.episodes)
        ev = run.eval()
        if ev:
            self.evaluation.load(ev, cfg)
            self.tabs.setCurrentWidget(self.evaluation)
        else:
            self.tabs.setCurrentWidget(self.training)
        self.pages.setCurrentWidget(self.run_page)
        self.log("Opened %s" % run.path)

    def use_run_settings(self, run):
        cfg = run.config()
        cfg.train.init_model = ""
        self.pipeline.set_config(cfg)
        self.pages.setCurrentWidget(self.run_page)
        self.log("Loaded settings of %s" % run.name)

    def evaluate_run(self, run):
        """Sets the pipeline up to evaluate the run's model; starting it is up to the user."""
        if not run.has_model():
            QMessageBox.information(self, "Evaluate model", "This run has no saved model.")
            return
        self.pipeline.show_evaluate(run)
        self.pages.setCurrentWidget(self.run_page)
        self.log("Ready to evaluate the model of %s: choose the test data and press Start." % run.name)

    def paper_run(self, run):
        if not run.has_model():
            QMessageBox.information(self, "Paper trade model", "This run has no saved model.")
            return
        self.pipeline.show_evaluate(run, paper=True)
        self.pages.setCurrentWidget(self.run_page)
        self.log("Ready to paper trade the model of %s: choose the market and press Start." % run.name)

    # Misc -------------------------------------------------------------------

    def _page_changed(self, index):
        page = self.pages.widget(index)
        if page is self.runs:
            self.runs.refresh()
        elif page is self.run_page:
            self.pipeline.refresh_models()
            self.pipeline.refresh()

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
