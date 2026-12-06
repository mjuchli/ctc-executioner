"""Data panel: pick a folder, choose training and test files, inspect them."""

import os

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QLabel,
    QStackedWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.datasets import book_stats, load_book, scan_folder
from ctc_app.ui.common import note
from ctc_app.ui.market_page import MarketDataPage
from ctc_app.ui.synthetic_page import SyntheticPage

COLUMNS = ["File", "Size", "Train", "Test", "States", "Period", "Mid first → last"]
COL_TRAIN, COL_TEST = 2, 3


class _StatsSignals(QObject):
    done = Signal(str, dict)
    failed = Signal(str, str)


class _StatsTask(QRunnable):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.signals = _StatsSignals()

    def run(self):
        try:
            self.signals.done.emit(self.path, book_stats(load_book(self.path)))
        except Exception as e:
            self.signals.failed.emit(self.path, str(e))


class DataPanel(QWidget):
    changed = Signal()
    log = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = {}  # path -> row
        self._stats = {}

        self.folder = QLineEdit()
        self.folder.setPlaceholderText("Folder with .tsv order book event files")
        self.folder.editingFinished.connect(self.rescan)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        rescan = QPushButton("Rescan")
        rescan.clicked.connect(self.rescan)
        top = QHBoxLayout()
        top.addWidget(self.folder, 1)
        top.addWidget(browse)
        top.addWidget(rescan)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.table.itemChanged.connect(self._item_changed)

        inspect = QPushButton("Load stats of all files")
        inspect.setToolTip("Parses the files (cached on disk after the first time) and shows their size and time range.")
        inspect.clicked.connect(self.inspect_all)

        files_page = QWidget()
        files_layout = QVBoxLayout(files_page)
        files_layout.setContentsMargins(0, 0, 0, 0)
        files_layout.addLayout(top)
        files_layout.addWidget(self.table, 1)
        files_layout.addWidget(inspect)
        files_layout.addWidget(note(
            "Episodes are drawn from the <b>Train</b> files while training and from the <b>Test</b> files "
            "for evaluation. Use different files (ideally later in time) for testing, otherwise the results "
            "only show how well the agent memorised the training data."
        ))

        self.market = MarketDataPage()
        self.market.changed.connect(self.changed)
        self.synthetic = SyntheticPage()
        self.synthetic.changed.connect(self.changed)

        self.source = QComboBox()
        self.source.addItem("Market data (collected / imported)", "market")
        self.source.addItem("Order book files (.tsv)", "files")
        self.source.addItem("Synthetic market (for testing)", "synthetic")
        self.source.setToolTip("Where training and test episodes come from.")
        self.pages = QStackedWidget()
        self.pages.addWidget(self.market)
        self.pages.addWidget(files_page)
        self.pages.addWidget(self.synthetic)
        self.source.currentIndexChanged.connect(self._source_changed)
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Data source"))
        source_row.addWidget(self.source, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(source_row)
        layout.addWidget(self.pages, 1)

    def _source_changed(self, index):
        self.pages.setCurrentIndex(index)
        self.changed.emit()

    # Config binding -------------------------------------------------------

    def set_config(self, data_cfg):
        self.folder.setText(data_cfg.folder)
        self.rescan(train=data_cfg.train_files, test=data_cfg.test_files)
        self.market.set_config(data_cfg)
        self.synthetic.set_config(data_cfg)
        self.source.setCurrentIndex(self.source.findData(data_cfg.source))

    def apply_to(self, data_cfg):
        data_cfg.source = self.source.currentData()
        data_cfg.folder = self.folder.text().strip()
        data_cfg.train_files = self._checked(COL_TRAIN)
        data_cfg.test_files = self._checked(COL_TEST)
        self.market.apply_to(data_cfg)
        self.synthetic.apply_to(data_cfg)

    def _checked(self, column):
        out = []
        for path, row in self._rows.items():
            if self.table.item(row, column).checkState() == Qt.CheckState.Checked:
                out.append(path)
        return out

    # Folder ---------------------------------------------------------------

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Order book folder", self.folder.text() or os.getcwd())
        if folder:
            self.folder.setText(os.path.relpath(folder) if folder.startswith(os.getcwd()) else folder)
            self.rescan()

    def rescan(self, train=None, test=None):
        if train is None:
            train = self._checked(COL_TRAIN)
        if test is None:
            test = self._checked(COL_TEST)
        files = scan_folder(self.folder.text().strip())
        self.table.blockSignals(True)
        self.table.setRowCount(len(files))
        self._rows = {}
        for row, f in enumerate(files):
            self._rows[f.path] = row
            self.table.setItem(row, 0, QTableWidgetItem(f.name))
            self.table.item(row, 0).setToolTip(f.path)
            size = QTableWidgetItem("%.1f MB" % (f.size_bytes / 1e6))
            size.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(row, 1, size)
            for col, selected in ((COL_TRAIN, train), (COL_TEST, test)):
                item = QTableWidgetItem()
                item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Checked if f.path in selected else Qt.CheckState.Unchecked)
                self.table.setItem(row, col, item)
            for col in range(4, len(COLUMNS)):
                self.table.setItem(row, col, QTableWidgetItem(""))
            if f.path in self._stats:
                self._show_stats(f.path, self._stats[f.path])
        self.table.blockSignals(False)
        missing = [p for p in list(train) + list(test) if p not in self._rows]
        if missing:
            self.log.emit("Selected files not found in the folder: " + ", ".join(missing))
        self.changed.emit()

    def _item_changed(self, item):
        if item.column() in (COL_TRAIN, COL_TEST):
            self.changed.emit()

    # Stats ----------------------------------------------------------------

    def inspect_all(self):
        for path in self._rows:
            if path in self._stats:
                continue
            row = self._rows[path]
            self.table.item(row, 4).setText("loading…")
            task = _StatsTask(path)
            task.signals.done.connect(self._stats_done)
            task.signals.failed.connect(lambda p, err: self.log.emit("Could not load %s: %s" % (p, err)))
            QThreadPool.globalInstance().start(task)

    def _stats_done(self, path, stats):
        self._stats[path] = stats
        if path in self._rows:
            self.table.blockSignals(True)
            self._show_stats(path, stats)
            self.table.blockSignals(False)

    def _show_stats(self, path, s):
        row = self._rows[path]
        values = [
            "{:,}".format(s["states"]),
            "%s → %s" % (s["start"][5:16], s["end"][11:16] if s["end"][:10] == s["start"][:10] else s["end"][5:16]),
            "%.0f → %.0f" % (s["first_mid"], s["last_mid"]),
        ]
        for col, value in enumerate(values, start=4):
            self.table.item(row, col).setText(value)
        self.table.item(row, 0).setToolTip(
            "%s\n%s states over %.0f min, %s trades" % (path, "{:,}".format(s["states"]), s["duration_s"] / 60, "{:,}".format(s["trades"]))
        )
