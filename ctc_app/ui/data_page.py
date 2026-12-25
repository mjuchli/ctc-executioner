"""Data page: what market data is stored (the library), collecting it live and
importing history. Choosing which data a run uses happens in the Training and
Evaluation cards of the Run page."""

import os

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.market import replay, storage
from ctc_app.ui.common import note
from ctc_app.ui.data_source import FORMAT, _symbols, _utc, _venues

COLUMNS = ["Venue", "Pair", "Available (UTC)", "Hours", "On disk", "Collector"]
VENUES = ["bitfinex", "kraken", "bybit", "coinbase", "okx", "binance"]


def _disk_mb(venue, symbol):
    total = 0
    for kind in ("book", "trades"):
        for path in storage.hour_files(venue, symbol, kind):
            try:
                total += os.path.getsize(path)
            except OSError:
                pass
    return total / 1e6


class DataPage(QWidget):
    libraryChanged = Signal()  # new data appeared (the pickers on the Run page should rescan)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        refresh = QPushButton("Refresh")
        refresh.setToolTip("Rescan data/market.")
        refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Library</b> · data/market"))
        top.addStretch(1)
        top.addWidget(refresh)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)
        layout.addWidget(self._live_box())
        layout.addWidget(self._import_box())
        self._ticks = 0
        self._collecting = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(2000)
        self.refresh()

    # Library ------------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        from ctc_app.market import collector_control

        rows = [(v, s) for v in _venues() for s in _symbols(v)]
        self.table.setRowCount(len(rows))
        for row, (venue, symbol) in enumerate(rows):
            ranges = replay.coverage(venue, symbol)
            hours = sum((b - a) / 3.6e9 for a, b in ranges)
            shown = ["%s → %s" % (_utc(a).strftime(FORMAT), _utc(b).strftime(FORMAT)) for a, b in ranges[:3]]
            if len(ranges) > 3:
                shown.append("… %d more ranges" % (len(ranges) - 3))
            collecting = collector_control.running_pid(venue, symbol) is not None
            values = [venue, symbol, "; ".join(shown) or "–", "%.0f" % hours, "%.0f MB" % _disk_mb(venue, symbol),
                      "collecting" if collecting else "–"]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if col in (3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)
        self.libraryChanged.emit()

    # Live collection ------------------------------------------------------------

    def _live_box(self):
        """Start/stop live collection (a separate process that keeps running
        when the app is closed) and show its status."""
        box = QGroupBox("Live collection")
        form = QFormLayout(box)
        self.live_venue = QComboBox()
        self.live_venue.setEditable(True)
        self.live_venue.addItems(VENUES)
        self.live_venue.setToolTip("Any venue ccxt supports; type another name if it is not listed.")
        self.live_symbol = QLineEdit("BTC/USD")
        self.live_depth = QComboBox()
        self.live_venue.currentTextChanged.connect(self._live_depths)
        row = QHBoxLayout()
        row.addWidget(self.live_venue, 1)
        row.addWidget(self.live_symbol, 1)
        row.addWidget(QLabel("depth"))
        row.addWidget(self.live_depth)
        form.addRow(row)
        self.live_start = QPushButton("Start collecting")
        self.live_stop = QPushButton("Stop")
        self.live_start.clicked.connect(self._live_start_clicked)
        self.live_stop.clicked.connect(self._live_stop_clicked)
        buttons = QHBoxLayout()
        buttons.addWidget(self.live_start)
        buttons.addWidget(self.live_stop)
        buttons.addStretch(1)
        form.addRow(buttons)
        self.live_status = QLabel()
        self.live_status.setWordWrap(True)
        form.addRow(self.live_status)
        form.addRow(note("Records the order book and trades continuously into data/market (same format as "
                         "imported history). It keeps running when the app is closed; new data appears in the "
                         "library in chunks every minute."))
        self._live_depths(self.live_venue.currentText())
        self._live_refresh()
        return box

    def _live_depths(self, venue):
        from ctc_app.venues.ccxt_venue import DEFAULT_PROFILE, VENUE_PROFILES

        depths = VENUE_PROFILES.get(venue.strip().lower(), DEFAULT_PROFILE)["depths"]
        self.live_depth.clear()
        self.live_depth.addItems([str(d) for d in depths])
        self.live_depth.setCurrentText("100" if 100 in depths else str(depths[-1]))

    def _live_key(self):
        return self.live_venue.currentText().strip().lower(), self.live_symbol.text().strip().upper()

    def _live_refresh(self):
        from ctc_app.market import collector_control

        venue, symbol = self._live_key()
        if not venue or not symbol:
            return False
        running = collector_control.running_pid(venue, symbol) is not None
        self.live_status.setText(collector_control.describe(venue, symbol))
        self.live_start.setEnabled(not running)
        self.live_stop.setEnabled(running)
        return running

    def _tick(self):
        if not self.isVisible() and not self._collecting:
            return
        self._collecting = self._live_refresh()
        self._ticks += 1
        if self._collecting and self._ticks % 15 == 0:  # new chunks extend the available periods
            self.refresh()

    def _live_start_clicked(self):
        from ctc_app.market import collector_control

        venue, symbol = self._live_key()
        try:
            collector_control.start(venue, symbol, int(self.live_depth.currentText()))
        except Exception as e:
            QMessageBox.warning(self, "Live collection", str(e))
        QTimer.singleShot(1500, self._live_refresh)
        QTimer.singleShot(3000, self.refresh)

    def _live_stop_clicked(self):
        from ctc_app.market import collector_control

        collector_control.stop(*self._live_key())
        self._live_refresh()
        self.refresh()

    # Import ---------------------------------------------------------------------

    def _import_box(self):
        box = QGroupBox("Import history")
        v = QVBoxLayout(box)
        v.addWidget(note(
            "Exchanges only provide trade history, not order book history, so historical books come from "
            "<a href='https://tardis.dev'>Tardis.dev</a> (paid; the first day of each month is free). Import from a "
            "terminal (the API key is read from the macOS Keychain or <code>TARDIS_API_KEY</code>); the import is "
            "resumable and the data shows up in the library:"))
        command = QLineEdit("python -m ctc_app.market.tardis --venue bitfinex --symbol BTC/USD --tardis-symbol BTCUSD "
                            "--from 2026-11-01 --to 2026-11-10")
        command.setReadOnly(True)
        v.addWidget(command)
        return box
