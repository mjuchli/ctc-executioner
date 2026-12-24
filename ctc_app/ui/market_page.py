"""Data panel page for collected / imported market data: venue, pair,
available periods, and the training and test periods."""

import os
from datetime import datetime, timedelta, timezone

from PySide6.QtCore import QDateTime, Qt, QTimer, QTimeZone, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QLineEdit,
    QDateTimeEdit,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ctc_app.market import replay, storage
from ctc_app.ui.common import note

FORMAT = "%Y-%m-%d %H:%M"


def _venues():
    if not os.path.isdir(storage.ROOT):
        return []
    # "synthetic" holds generated markets (Synthetic market source), not a venue.
    return sorted(d for d in os.listdir(storage.ROOT)
                  if os.path.isdir(os.path.join(storage.ROOT, d)) and d != "synthetic")


def _symbols(venue):
    base = os.path.join(storage.ROOT, venue)
    if not os.path.isdir(base):
        return []
    # Folder names use "-" for "/" (BTC-USD -> BTC/USD).
    return sorted(d.replace("-", "/") for d in os.listdir(base) if os.path.isdir(os.path.join(base, d, "book")))


def _utc(us):
    return datetime.fromtimestamp(us / 1e6, tz=timezone.utc)


class _UtcEdit(QDateTimeEdit):
    def __init__(self):
        super().__init__()
        self.setTimeZone(QTimeZone.utc())
        self.setDisplayFormat("yyyy-MM-dd HH:mm 'UTC'")
        self.setCalendarPopup(True)

    def set_text(self, text):
        if text:
            dt = datetime.strptime(text, FORMAT).replace(tzinfo=timezone.utc)
            self.setDateTime(QDateTime.fromSecsSinceEpoch(int(dt.timestamp()), QTimeZone.utc()))

    def text_utc(self):
        return datetime.fromtimestamp(self.dateTime().toSecsSinceEpoch(), tz=timezone.utc).strftime(FORMAT)


class MarketDataPage(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.venue = QComboBox()
        self.symbol = QComboBox()
        self.venue.currentTextChanged.connect(self._venue_changed)
        self.symbol.currentTextChanged.connect(self._symbol_changed)
        refresh = QPushButton("Refresh")
        refresh.setToolTip("Rescan data/market for venues, pairs and available periods.")
        refresh.clicked.connect(self.refresh)
        pick = QHBoxLayout()
        pick.addWidget(QLabel("Venue"))
        pick.addWidget(self.venue, 1)
        pick.addWidget(QLabel("Pair"))
        pick.addWidget(self.symbol, 1)
        pick.addWidget(refresh)

        self.coverage = QLabel()
        self.coverage.setWordWrap(True)
        self.coverage.setTextFormat(Qt.TextFormat.RichText)

        periods = QGroupBox("Periods (UTC)")
        form = QFormLayout(periods)
        self.train_start, self.train_end = _UtcEdit(), _UtcEdit()
        self.test_start, self.test_end = _UtcEdit(), _UtcEdit()
        for label, a, b, tip in [
            ("Training", self.train_start, self.train_end, "The agent trains on episodes from this period."),
            ("Test", self.test_start, self.test_end,
             "Evaluation period. Put it after the training period, so the results show how the agent does on "
             "data it has never seen."),
        ]:
            row = QHBoxLayout()
            row.addWidget(a)
            row.addWidget(QLabel("→"))
            row.addWidget(b)
            a.setToolTip(tip)
            b.setToolTip(tip)
            form.addRow(label, row)
            a.dateTimeChanged.connect(self.changed)
            b.dateTimeChanged.connect(self.changed)
        split = QPushButton("Suggest split: first 70% train, last 30% test")
        split.clicked.connect(self.suggest_split)
        form.addRow(split)

        sampling = QGroupBox("Book sampling")
        sform = QFormLayout(sampling)
        self.interval = QSpinBox()
        self.interval.setRange(50, 60_000)
        self.interval.setSingleStep(250)
        self.interval.setSuffix(" ms")
        self.interval.setToolTip("The recorded book is replayed and sampled this often. Smaller = more detail, "
                                 "more disk space and slower training.")
        self.depth = QSpinBox()
        self.depth.setRange(5, 500)
        self.depth.setToolTip("Book levels per side kept per sample. Orders are filled against them, so keep "
                              "enough depth for your order size.")
        self.interval.valueChanged.connect(self.changed)
        self.depth.valueChanged.connect(self.changed)
        sform.addRow("Interval", self.interval)
        sform.addRow("Depth", self.depth)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(pick)
        layout.addWidget(self.coverage)
        layout.addWidget(self._live_box())
        layout.addWidget(periods)
        layout.addWidget(sampling)
        layout.addStretch(1)
        layout.addWidget(note(
            "Market data lives in <code>data/market</code> (imported from Tardis.dev or collected live). "
            "The first time a period is used, the book is replayed into a cache (about 7 s per day of data); "
            "after that it loads instantly. Times are in UTC."
        ))
        self._ranges = []

    def _live_box(self):
        """Start/stop live collection (a separate process that keeps running
        when the app is closed) and show its status."""
        box = QGroupBox("Live collection")
        form = QFormLayout(box)
        self.live_venue = QComboBox()
        self.live_venue.setEditable(True)
        self.live_venue.addItems(["bitfinex", "kraken", "bybit", "coinbase", "okx", "binance"])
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
                         "imported history). It keeps running when the app is closed; new data appears here "
                         "in chunks every minute."))
        self._live_depths(self.live_venue.currentText())
        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._live_refresh)
        self._live_timer.start(2000)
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
            return
        running = collector_control.running_pid(venue, symbol) is not None
        self.live_status.setText(collector_control.describe(venue, symbol))
        self.live_start.setEnabled(not running)
        self.live_stop.setEnabled(running)
        if running:
            venues = [self.venue.itemText(i) for i in range(self.venue.count())]
            pairs = [self.symbol.itemText(i) for i in range(self.symbol.count())]
            listed = venue in venues and (self.venue.currentText() != venue or symbol in pairs)
            if not listed and symbol in _symbols(venue):
                self.refresh()  # the collector's first chunks created a new venue / pair
                if self.venue.findText(venue) >= 0:
                    self.venue.setCurrentText(venue)
                    self.symbol.setCurrentText(symbol)
            elif self.venue.currentText() == venue and self.symbol.currentText() == symbol:
                self._symbol_changed(symbol)  # new chunks extend the available periods

    def _live_start_clicked(self):
        from PySide6.QtWidgets import QMessageBox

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

        venue, symbol = self._live_key()
        collector_control.stop(*self._live_key())
        self._live_refresh()
        self.refresh()

    def refresh(self):
        venue = self.venue.currentText()
        self.venue.blockSignals(True)
        self.venue.clear()
        self.venue.addItems(_venues())
        if venue:
            self.venue.setCurrentText(venue)
        self.venue.blockSignals(False)
        self._venue_changed(self.venue.currentText())

    def _venue_changed(self, venue):
        symbol = self.symbol.currentText()
        self.symbol.blockSignals(True)
        self.symbol.clear()
        self.symbol.addItems(_symbols(venue))
        if symbol:
            self.symbol.setCurrentText(symbol)
        self.symbol.blockSignals(False)
        self._symbol_changed(self.symbol.currentText())

    def _symbol_changed(self, symbol):
        venue = self.venue.currentText()
        self._ranges = replay.coverage(venue, symbol) if venue and symbol else []
        if not self._ranges:
            self.coverage.setText("<i>No data. Import history (python -m ctc_app.market.tardis) or collect live data.</i>")
        else:
            hours = sum((b - a) / 3.6e9 for a, b in self._ranges)
            lines = ["%s → %s" % (_utc(a).strftime(FORMAT), _utc(b).strftime(FORMAT)) for a, b in self._ranges]
            self.coverage.setText("<b>Available</b> (%.0f h): %s" % (hours, "; ".join(lines)))
            if not self._periods_inside(self._ranges[0][0], self._ranges[-1][1]):
                self.suggest_split()  # e.g. no data when the page opened, or another pair
        self.changed.emit()

    def _periods_inside(self, start_us, end_us):
        """Whether the chosen periods lie within [start_us, end_us]."""
        edits = (self.train_start, self.train_end, self.test_start, self.test_end)
        times = [e.dateTime().toSecsSinceEpoch() * 1_000_000 for e in edits]
        return all(start_us <= t <= end_us for t in times)

    def suggest_split(self):
        if not self._ranges:
            return
        start, end = self._ranges[0][0], self._ranges[-1][1]
        cut = start + (end - start) * 7 // 10
        cut -= cut % 60_000_000  # whole minutes (works for short recordings too)
        self.train_start.set_text(_utc(start).strftime(FORMAT))
        self.train_end.set_text(_utc(cut).strftime(FORMAT))
        self.test_start.set_text(_utc(cut).strftime(FORMAT))
        self.test_end.set_text(_utc(end).strftime(FORMAT))

    def live_pair(self):
        """(venue, symbol) to trade live: the selected market data, else the
        pair entered under Live collection."""
        if self.venue.currentText() and self.symbol.currentText():
            return self.venue.currentText(), self.symbol.currentText()
        return self.live_venue.currentText().strip(), self.live_symbol.text().strip()

    def set_config(self, d):
        # Saved periods first, so that the check against the available data
        # (in _symbol_changed) replaces them if they do not fit.
        self.interval.setValue(d.interval_ms)
        self.depth.setValue(d.depth)
        if d.train_start and d.train_end and d.test_start and d.test_end:
            self.train_start.set_text(d.train_start)
            self.train_end.set_text(d.train_end)
            self.test_start.set_text(d.test_start)
            self.test_end.set_text(d.test_end)
        self.refresh()
        if d.venue:
            self.venue.setCurrentText(d.venue)
        if d.symbol:
            self.symbol.setCurrentText(d.symbol)
        if self._ranges and not self._periods_inside(self._ranges[0][0], self._ranges[-1][1]):
            self.suggest_split()

    def apply_to(self, d):
        d.venue = self.venue.currentText()
        d.symbol = self.symbol.currentText()
        d.train_start, d.train_end = self.train_start.text_utc(), self.train_end.text_utc()
        d.test_start, d.test_end = self.test_start.text_utc(), self.test_end.text_utc()
        d.interval_ms = self.interval.value()
        d.depth = self.depth.value()
