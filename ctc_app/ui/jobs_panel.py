"""Jobs panel: the queue, running jobs and jobs left over from earlier
sessions, with their progress and resource use."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core import jobs
from ctc_app.ui.common import app_settings

COLUMNS = ["#", "Status", "Job", "Run", "Progress", "", "Elapsed", "CPU", "Memory", "PID"]
STATUS_COLORS = {
    jobs.RUNNING: "#009E73",
    jobs.STOPPING: "#E69F00",
    jobs.QUEUED: "#0072B2",
    jobs.FAILED: "#D55E00",
    jobs.KILLED: "#D55E00",
    jobs.ORPHANED: "#D55E00",
}
KIND_NAMES = {"train": "Train", "evaluate": "Evaluate", "train_evaluate": "Train + Evaluate", "paper": "Paper trade"}


def _duration(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return "%d:%02d:%02d" % (seconds // 3600, seconds // 60 % 60, seconds % 60)
    return "%d:%02d" % (seconds // 60, seconds % 60)


class JobsPanel(QWidget):
    showRequested = Signal(object)  # JobEntry

    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self.manager = manager

        self.parallel = QSpinBox()
        self.parallel.setRange(1, 16)
        self.parallel.setValue(int(app_settings().value("max_parallel", 1)))
        self.parallel.setToolTip(
            "Queued jobs start as soon as fewer than this many are running. Each training job uses "
            "~2 GB of memory and several CPU cores."
        )
        self.parallel.valueChanged.connect(self._parallel_changed)
        self.manager.max_parallel = self.parallel.value()
        self.summary = QLabel()

        self.buttons = {}
        bar = QHBoxLayout()
        for key, text, tip in [
            ("show", "Show", "Show this job's training curves and evaluation."),
            ("stop", "Stop", "Stop after the current episode and save what was done (queued jobs: cancel)."),
            ("force", "Force stop", "End the job process immediately. Episodes so far are kept; the model is not saved."),
            ("up", "▲", "Move up in the queue."),
            ("down", "▼", "Move down in the queue."),
            ("remove", "Remove", "Remove a finished job from this list (its run folder stays)."),
        ]:
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self._action(k))
            bar.addWidget(b)
            self.buttons[key] = b
        bar.addStretch(1)
        bar.addWidget(self.summary)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Run at most"))
        bar.addWidget(self.parallel)
        bar.addWidget(QLabel("at once"))

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda *_: self._action("show"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar)
        layout.addWidget(self.table)
        self._rows = []
        self.refresh()

    def _parallel_changed(self, value):
        self.manager.max_parallel = value
        app_settings().setValue("max_parallel", value)

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._rows):
            return None
        return self._rows[rows[0].row()]

    def refresh(self):
        selected = self.selected()
        entries = self.manager.entries
        self._rows = list(entries)
        self.table.setRowCount(len(entries))
        for row, e in enumerate(entries):
            usage = e.usage()
            status = e.status
            if status == jobs.ORPHANED:
                status = "orphaned (left running by an earlier session)"
            values = [
                str(e.id),
                status,
                KIND_NAMES.get(e.kind, e.kind),
                e.name,
                e.progress_text(),
                None,
                _duration(e.elapsed()) if e.started else "–",
                "%.0f%%" % usage[0] if usage else "–",
                "%.1f GB" % (usage[1] / 1e9) if usage else "–",
                str(e.pid) if e.pid else "–",
            ]
            for col, v in enumerate(values):
                if v is None:
                    continue
                item = self.table.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(row, col, item)
                item.setText(v)
                if col == 1:
                    item.setForeground(QColor(STATUS_COLORS.get(e.status, self.palette().text().color().name())))
                    item.setToolTip(e.error or "")
            bar = self.table.cellWidget(row, 5)
            if not isinstance(bar, QProgressBar):
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setTextVisible(False)
                bar.setMaximumHeight(12)
                self.table.setCellWidget(row, 5, bar)
            bar.setValue(int(1000 * e.progress()))
        if selected in self._rows:
            self.table.selectRow(self._rows.index(selected))
        n_active, n_queued = len(self.manager.active()), len(self.manager.queued())
        self.summary.setText("%d running · %d queued" % (n_active, n_queued))
        self._update_buttons()

    def _update_buttons(self):
        e = self.selected()
        status = e.status if e else None
        self.buttons["show"].setEnabled(e is not None and status != jobs.QUEUED)
        self.buttons["stop"].setEnabled(status in (jobs.QUEUED, jobs.RUNNING))
        self.buttons["force"].setEnabled(status in jobs.ACTIVE + (jobs.ORPHANED,))
        queued = self.manager.queued()
        self.buttons["up"].setEnabled(e in queued and queued.index(e) > 0)
        self.buttons["down"].setEnabled(e in queued and queued.index(e) < len(queued) - 1)
        self.buttons["remove"].setEnabled(status in jobs.DONE)

    def _action(self, key):
        e = self.selected()
        if e is None:
            return
        if key == "show":
            self.showRequested.emit(e)
        elif key == "stop":
            self.manager.stop(e)
        elif key == "force":
            answer = QMessageBox.question(
                self, "Force stop",
                "End job #%d (%s) immediately?\n\nEpisodes recorded so far stay in the run folder; "
                "a model is only saved if training had already finished." % (e.id, e.name),
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.manager.force_stop(e)
        elif key == "up":
            self.manager.move(e, -1)
        elif key == "down":
            self.manager.move(e, +1)
        elif key == "remove":
            self.manager.remove(e)
        self.refresh()
