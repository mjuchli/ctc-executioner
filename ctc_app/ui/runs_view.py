"""History page (the saved runs): every training, evaluation and paper trading job is saved and can be reopened, reused
or continued from here."""

import subprocess
import sys

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.compat import model_file_problem
from ctc_app.core.datasets import display_name
from ctc_app.core.runs import list_runs
from ctc_app.ui.common import fmt, note

COLUMNS = ["Run", "Algorithm", "Training data", "Test data", "Trained episodes", "Model", "Agent vs best baseline $/BTC", "Fill model"]


class RunsView(QWidget):
    openRun = Signal(object)  # Run
    useSettings = Signal(object)  # Run
    evaluateRun = Signal(object)  # Run
    paperRun = Signal(object)  # Run

    def __init__(self, parent=None):
        super().__init__(parent)
        self._runs = []
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda *_: self._emit(self.openRun))
        self.table.itemSelectionChanged.connect(self._selection_changed)

        buttons = QHBoxLayout()
        self._model_buttons = []
        for text, handler, tip in [
            ("Refresh", self.refresh, "Rescan the runs folder."),
            ("Open", lambda: self._emit(self.openRun), "Show the run's training curves and evaluation on the Run page."),
            ("Use settings", lambda: self._emit(self.useSettings),
             "Copy the run's settings and data selection into the pipeline (as a new model)."),
            ("Evaluate model", lambda: self._emit(self.evaluateRun),
             "Set up the pipeline to evaluate the run's model on the data selected there (no training)."),
            ("Paper trade model", lambda: self._emit(self.paperRun),
             "Set up the pipeline to paper trade the run's model on the live order book."),
            ("Show in Finder", self._reveal, "Open the run folder."),
        ]:
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(handler)
            buttons.addWidget(b)
            if text in ("Evaluate model", "Paper trade model"):
                self._model_buttons.append(b)
                b.setEnabled(False)
        buttons.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.table, 1)
        layout.addWidget(note(
            "Every run is saved under <code>runs/</code> with its settings, every training episode, the evaluation "
            "and the model, so results can always be traced back to the settings that produced them."
        ))
        self.refresh()

    def refresh(self):
        self._runs = list_runs()
        self.table.setRowCount(len(self._runs))
        for row, run in enumerate(self._runs):
            try:
                cfg = run.config()
            except Exception:
                cfg = None
            ev = None
            try:
                ev = run.eval()
            except Exception:
                pass
            episodes = 0
            path = run.file("train_episodes.jsonl")
            try:
                with open(path) as f:
                    episodes = sum(1 for line in f if line.strip())
            except OSError:
                pass
            vs = "–"
            if ev and ev.get("agent_vs_best"):
                c = ev["agent_vs_best"]
                vs = "%s ± %s%s" % (fmt(c["diff_mean"], 2, True), fmt(c["diff_ci"], 2), " *" if c["significant"] else "")
            elif ev:
                vs = "baselines only"
            values = [
                run.name,
                cfg.train.algorithm if cfg else "?",
                ", ".join(display_name(k) for k in cfg.data.train_keys()) if cfg else "?",
                ", ".join(display_name(k) for k in cfg.data.test_keys()) if cfg else "?",
                "{:,}".format(episodes),
                ("incomplete" if model_file_problem(run.model_path) else "yes") if run.has_model() else "–",
                vs,
                cfg.env.fill_model if cfg else "?",
            ]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if col in (4, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)

    def _selection_changed(self):
        run = self.selected()
        for b in self._model_buttons:
            b.setEnabled(run is not None and run.has_model())

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self._runs[rows[0].row()]

    def _emit(self, signal):
        run = self.selected()
        if run is not None:
            signal.emit(run)

    def _reveal(self):
        run = self.selected()
        if run is None:
            return
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, run.path])
