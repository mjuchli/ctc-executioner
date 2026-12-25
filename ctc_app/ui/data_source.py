"""The data an episode set is drawn from: collected / imported market data (venue, pair, periods, book
sampling) or a synthetic market.

One DataSource owns all of these editors, but the pipeline cards place them
where they belong: `box` (source, market, sampling) goes to the Training card,
or to the Evaluation card while training is off; `train_period` and
`test_period` go to their own cards. All of them edit the same DataConfig.
"""

import os
from datetime import datetime, timezone

from PySide6.QtCore import QDateTime, Qt, QTimeZone, Signal, QObject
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
from ctc_app.ui.synthetic_page import SyntheticPage

FORMAT = "%Y-%m-%d %H:%M"
DEFAULT_PAIR = ("bitfinex", "BTC/USD")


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


class DataSource(QObject):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ranges = []

        self.source = QComboBox()
        self.source.addItem("Market data (collected / imported)", "market")
        self.source.addItem("Synthetic market (for testing)", "synthetic")
        self.source.setToolTip("Where the episodes come from.")
        self.source.currentIndexChanged.connect(self._source_changed)

        # Market ---------------------------------------------------------------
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

        self.market_page = QWidget()
        market_layout = QVBoxLayout(self.market_page)
        market_layout.setContentsMargins(0, 0, 0, 0)
        market_layout.addLayout(pick)
        market_layout.addWidget(self.coverage)
        market_layout.addWidget(sampling)
        market_layout.addWidget(note(
            "Collect or import market data on the <b>Data</b> page. The first time a period is used, the book is "
            "replayed into a cache (about 7 s per day of data); after that it loads instantly."))

        # Synthetic ------------------------------------------------------------
        self.synthetic = SyntheticPage()
        self.synthetic.changed.connect(self.changed)

        # What the cards place -------------------------------------------------
        self.box = QWidget()
        layout = QVBoxLayout(self.box)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Data"))
        row.addWidget(self.source, 1)
        layout.addLayout(row)
        layout.addWidget(self.market_page)
        layout.addWidget(self.synthetic)

        self.train_start, self.train_end = _UtcEdit(), _UtcEdit()
        self.test_start, self.test_end = _UtcEdit(), _UtcEdit()
        self.train_period = self._period_box(
            "Training period", self.train_start, self.train_end,
            "The agent trains on episodes from this period.",
            QPushButton("Suggest split: first 70% train, last 30% test"), self.suggest_split)
        self.test_period = self._period_box(
            "Test period", self.test_start, self.test_end,
            "Evaluation period. Put it after the training period, so the results show how the agent does on "
            "data it has never seen.",
            QPushButton("Use the last 30% of the data"), self.suggest_test)
        self._source_changed()

    def _period_box(self, title, start, end, tip, button, handler):
        box = QGroupBox(title + " (UTC)")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        row.addWidget(start)
        row.addWidget(QLabel("→"))
        row.addWidget(end)
        for w in (start, end):
            w.setToolTip(tip)
            w.dateTimeChanged.connect(self.changed)
        v.addLayout(row)
        button.clicked.connect(handler)
        v.addWidget(button)
        return box

    def kind(self):
        return self.source.currentData()

    def _source_changed(self, *_):
        market = self.kind() == "market"
        self.market_page.setVisible(market)
        self.synthetic.setVisible(not market)
        self.train_period.setVisible(market)
        self.test_period.setVisible(market)
        self.changed.emit()

    # Market -----------------------------------------------------------------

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

    def update_coverage(self):
        """Re-reads the available periods (e.g. while a collector extends them)."""
        venue, symbol = self.venue.currentText(), self.symbol.currentText()
        self._ranges = replay.coverage(venue, symbol) if venue and symbol else []
        if not self._ranges:
            self.coverage.setText("<i>No data. Collect live data or import history on the Data page.</i>")
        else:
            hours = sum((b - a) / 3.6e9 for a, b in self._ranges)
            lines = ["%s → %s" % (_utc(a).strftime(FORMAT), _utc(b).strftime(FORMAT)) for a, b in self._ranges]
            self.coverage.setText("<b>Available</b> (%.0f h): %s" % (hours, "; ".join(lines)))

    def _symbol_changed(self, symbol):
        self.update_coverage()
        if self._ranges and not self._periods_inside(self._ranges[0][0], self._ranges[-1][1]):
            self.suggest_split()  # e.g. no data when the page opened, or another pair
        self.changed.emit()

    def _periods_inside(self, start_us, end_us):
        """Whether the chosen periods lie within [start_us, end_us]."""
        edits = (self.train_start, self.train_end, self.test_start, self.test_end)
        times = [e.dateTime().toSecsSinceEpoch() * 1_000_000 for e in edits]
        return all(start_us <= t <= end_us for t in times)

    def _split_point(self):
        """(start, cut, end) in µs. The cut lies where 70% of the available hours of data are, so gaps in the
        recording do not shift it; rounded to whole minutes (works for short recordings too)."""
        start, end = self._ranges[0][0], self._ranges[-1][1]
        want = sum(b - a for a, b in self._ranges) * 7 // 10
        cut = end
        for a, b in self._ranges:
            if want <= b - a:
                cut = a + want
                break
            want -= b - a
        return start, cut - cut % 60_000_000, end

    def suggest_split(self):
        if not self._ranges:
            return
        start, cut, end = self._split_point()
        self.train_start.set_text(_utc(start).strftime(FORMAT))
        self.train_end.set_text(_utc(cut).strftime(FORMAT))
        self.test_start.set_text(_utc(cut).strftime(FORMAT))
        self.test_end.set_text(_utc(end).strftime(FORMAT))

    def suggest_test(self):
        if not self._ranges:
            return
        _, cut, end = self._split_point()
        self.test_start.set_text(_utc(cut).strftime(FORMAT))
        self.test_end.set_text(_utc(end).strftime(FORMAT))

    def pair(self):
        """(venue, symbol) of the market data selected here, else a default."""
        if self.venue.currentText() and self.symbol.currentText():
            return self.venue.currentText(), self.symbol.currentText()
        return DEFAULT_PAIR

    # Config binding -----------------------------------------------------------

    def set_config(self, d):
        # Saved periods first, so that the check against the available data
        # (in _symbol_changed) replaces them if they do not fit.
        self.source.blockSignals(True)
        self.source.setCurrentIndex(max(0, self.source.findData("synthetic" if d.source == "synthetic" else "market")))
        self.source.blockSignals(False)
        self._source_changed()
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
        self.synthetic.set_config(d)

    def apply_to(self, d):
        d.source = self.kind()
        d.venue = self.venue.currentText()
        d.symbol = self.symbol.currentText()
        d.train_start, d.train_end = self.train_start.text_utc(), self.train_end.text_utc()
        d.test_start, d.test_end = self.test_start.text_utc(), self.test_end.text_utc()
        d.interval_ms = self.interval.value()
        d.depth = self.depth.value()
        self.synthetic.apply_to(d)

    def describe(self, which):
        """One line for a card summary; which: "train" or "test"."""
        if self.kind() == "synthetic":
            return "Synthetic market, %s %g h" % ("training" if which == "train" else "test",
                                                  (self.synthetic.train_hours if which == "train"
                                                   else self.synthetic.test_hours).value())
        a, b = (self.train_start, self.train_end) if which == "train" else (self.test_start, self.test_end)
        fmt = "%d %b %H:%M"
        t0, t1 = [datetime.fromtimestamp(e.dateTime().toSecsSinceEpoch(), tz=timezone.utc) for e in (a, b)]
        return "%s %s · %s → %s UTC" % (self.venue.currentText() or "–", self.symbol.currentText() or "–",
                                        t0.strftime(fmt), t1.strftime(fmt))
