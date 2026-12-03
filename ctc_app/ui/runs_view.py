"""Runs browser: every training/evaluation is saved and can be reopened."""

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

from ctc_app.core.datasets import display_name
from ctc_app.core.runs import list_runs
from ctc_app.ui.common import fmt, note

COLUMNS = ["Run", "Algorithm", "Training data", "Test data", "Trained episodes", "Model", "Agent vs best baseline $/BTC", "Fill model"]


class RunsView(QWidget):
    openRun = Signal(object)  # Run
    useSettings = Signal(object)  # Run
    evaluateRun = Signal(object)  # Run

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

        buttons = QHBoxLayout()
        for text, handler, tip in [
            ("Refresh", self.refresh, "Rescan the runs folder."),
            ("Open", lambda: self._emit(self.openRun), "Show the run's training curves and evaluation."),
            ("Use settings", lambda: self._emit(self.useSettings), "Copy the run's settings and file selection into the panels."),
            ("Evaluate model", lambda: self._emit(self.evaluateRun),
             "Evaluate the run's model with the current test files and evaluation settings (environment settings of the run)."),
            ("Show in Finder", self._reveal, "Open the run folder."),
        ]:
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(handler)
            buttons.addWidget(b)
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
                "yes" if run.has_model() else "–",
                vs,
                cfg.env.fill_model if cfg else "?",
            ]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if col in (4, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)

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
