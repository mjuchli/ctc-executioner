"""Data panel page for collected / imported market data: venue, pair,
available periods, and the training and test periods."""

import os
from datetime import datetime, timedelta, timezone

from PySide6.QtCore import QDateTime, Qt, QTimeZone, Signal
from PySide6.QtWidgets import (
    QComboBox,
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
        layout.addWidget(periods)
        layout.addWidget(sampling)
        layout.addStretch(1)
        layout.addWidget(note(
            "Market data lives in <code>data/market</code> (imported from Tardis.dev or collected live). "
            "The first time a period is used, the book is replayed into a cache (about 7 s per day of data); "
            "after that it loads instantly. Times are in UTC."
        ))
        self._ranges = []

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
        self.changed.emit()

    def suggest_split(self):
        if not self._ranges:
            return
        start, end = self._ranges[0][0], self._ranges[-1][1]
        cut = start + (end - start) * 7 // 10
        cut -= cut % 3_600_000_000  # whole hours
        self.train_start.set_text(_utc(start).strftime(FORMAT))
        self.train_end.set_text(_utc(cut).strftime(FORMAT))
        self.test_start.set_text(_utc(cut).strftime(FORMAT))
        self.test_end.set_text(_utc(end).strftime(FORMAT))

    def set_config(self, d):
        self.refresh()
        if d.venue:
            self.venue.setCurrentText(d.venue)
        if d.symbol:
            self.symbol.setCurrentText(d.symbol)
        self.interval.setValue(d.interval_ms)
        self.depth.setValue(d.depth)
        if d.train_start and d.train_end and d.test_start and d.test_end:
            self.train_start.set_text(d.train_start)
            self.train_end.set_text(d.train_end)
            self.test_start.set_text(d.test_start)
            self.test_end.set_text(d.test_end)
        else:
            self.suggest_split()

    def apply_to(self, d):
        d.venue = self.venue.currentText()
        d.symbol = self.symbol.currentText()
        d.train_start, d.train_end = self.train_start.text_utc(), self.train_end.text_utc()
        d.test_start, d.test_end = self.test_start.text_utc(), self.test_end.text_utc()
        d.interval_ms = self.interval.value()
        d.depth = self.depth.value()
