"""Table of the orders a strategy placed in an execution (episode): one row
per decision step, from the step infos of the episode records (see
ExecutionEnv.step and episodes.build_record). Used by the Evaluation tab
(selected episode) and the Paper trading tab (current or last execution).
"""

from datetime import datetime, timezone

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.episodes import AGENT
from ctc_app.ui.common import fmt, short_name, strategy_color

COLUMNS = ["Strategy", "Step", "Placed (UTC)", "Order", "Price", "To execute", "Filled", "Avg fill price", "Status"]
ALL = "All strategies"


def _clock(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M:%S") if ts else "–"


def order_rows(name, steps, start_ts, horizon, pending=None):
    """Rows (tuples of the COLUMNS values) of one strategy. pending: the order
    placed now and not yet matched (paper trading), or None."""
    rows = []
    for n, s in enumerate(steps, start=1):
        fills = s.get("fills") or []
        qty = sum(f[1] for f in fills)
        avg = sum(f[0] * f[1] for f in fills) / qty if qty else None
        to_do = s.get("i")
        market = s.get("order_type") == "market" or s.get("price") is None
        what = "market" if market else "limit %s" % fmt(s.get("level"), 2, signed=True)
        if to_do is None:
            status = "filled" if qty else "unfilled"
        elif qty >= to_do - 1e-9:
            status = "filled"
        else:
            status = "partial" if qty else "unfilled"
        placed = start_ts + horizon - s["t"] if s.get("t") is not None else None
        rows.append((name, str(n), _clock(placed), what, "–" if market else fmt(s.get("price"), 2),
                     fmt(to_do, 4) if to_do is not None else "–", fmt(qty, 4) if qty else "–",
                     fmt(avg, 2) if avg else "–", status))
    if pending:
        market = pending["type"] == "market"
        rows.append((name, str(len(steps) + 1), _clock(pending.get("placed")),
                     "market" if market else "limit %s" % fmt(pending.get("level"), 2, signed=True),
                     "–" if market else fmt(pending.get("price"), 2),
                     fmt(pending["i"], 4) if pending.get("i") is not None else "–", "–", "–", "open"))
    return rows


class OrdersTable(QWidget):
    """Orders of every strategy in one execution, with a strategy filter."""

    def __init__(self, title="Orders", parent=None):
        super().__init__(parent)
        self.title = QLabel(title)
        self.filter = QComboBox()
        self.filter.addItem(ALL)
        self.filter.currentTextChanged.connect(self._show)
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.filter)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeaderItem(5).setToolTip("Quantity left to execute when the order was placed.")
        self.table.horizontalHeaderItem(4).setToolTip("Limit price of the order (market orders take the book).")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.table)
        self._rows = []

    def set_title(self, text):
        self.title.setText(text)

    def set_rows(self, rows):
        """rows: order_rows() of all strategies (agent first)."""
        if rows == self._rows:
            return
        self._rows = rows
        names = list(dict.fromkeys(r[0] for r in rows))
        current = self.filter.currentText()
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem(ALL)
        for name in names:
            self.filter.addItem(short_name(name), name)
        i = self.filter.findText(current)
        self.filter.setCurrentIndex(max(i, 0))
        self.filter.blockSignals(False)
        self._show()

    def clear(self):
        self.set_rows([])

    def _show(self, *_):
        wanted = self.filter.currentData()
        rows = [r for r in self._rows if wanted is None or r[0] == wanted]
        position = self.table.verticalScrollBar().value()
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                item = QTableWidgetItem(short_name(value) if c == 0 else value)
                if c == 0:
                    item.setForeground(pg.mkColor(strategy_color(value)))
                    if value == AGENT:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                elif c < len(row) - 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
        self.table.verticalScrollBar().setValue(position)


def episode_rows(records, names, row):
    """Order rows of episode `row` of an evaluation result, agent first."""
    out = []
    for name in sorted(names, key=lambda n: n != AGENT):
        recs = records.get(name) or []
        if row < len(recs):
            r = recs[row]
            out += order_rows(name, r.get("steps") or [], r["start_ts"], r["horizon"])
    return out
