"""Paper trading tab: the live order book and the orders the agent places.

Nothing is sent to an exchange (see core/paper.py). The chart shows the depth
of the live book in bps from the mid price, with the price of every strategy's
current limit order; the agent's order is the bold line.
"""

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRunnable, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core import paper_launch
from ctc_app.core.config import SIM_VERSION
from ctc_app.core.episodes import AGENT, MARKET_NOW
from ctc_app.core.runs import list_runs
from ctc_app.ui.common import fmt, muted_color, note, short_name, strategy_color, style_plot

COLUMNS = ["Strategy", "Order now", "Filled", "Avg fill price", "Episodes", "Mean quality (bps)"]
BID_COLOR, ASK_COLOR = "#0072B2", "#D55E00"


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _StartTask(QRunnable):
    def __init__(self, run, venue, symbol, every_s, with_agent):
        super().__init__()
        self.args = (run, venue, symbol, every_s, with_agent)
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.done.emit(paper_launch.start(*self.args))
        except Exception as e:
            self.signals.failed.emit(str(e))


class PaperView(QWidget):
    openRun = Signal(object)  # the paper run folder, to see its evaluation
    log = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.handle = None
        self._starting = False
        self._runs = []

        self.run_choice = QComboBox()
        self.run_choice.setToolTip("The run whose model and settings trade. Its environment settings (side, "
                                   "inventory, horizon, price levels) are used as trained.")
        self.venue = QComboBox()
        self.venue.setEditable(True)
        self.venue.addItems(["bitfinex", "kraken", "bybit"])
        self.symbol = QLineEdit("BTC/USD")
        self.every = QDoubleSpinBox()
        self.every.setRange(0.5, 120)
        self.every.setValue(5)
        self.every.setSuffix(" min")
        self.every.setToolTip("Time between episode starts. At least the episode horizon plus a margin.")
        self.with_agent = QCheckBox("with agent")
        self.with_agent.setChecked(True)
        self.with_agent.setToolTip("Untick to watch only the baselines (no model needed).")
        self.start_button = QPushButton("▶ Start paper trading")
        self.stop_button = QPushButton("■ Stop")
        self.results_button = QPushButton("Open results")
        self.results_button.setToolTip("Show this session's episodes in the Evaluation tab (agent vs baselines).")
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.results_button.clicked.connect(self._open_results)

        bar = QHBoxLayout()
        for label, widget in [("Run", self.run_choice), ("Venue", self.venue), ("Pair", self.symbol),
                              ("New episode every", self.every)]:
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self.with_agent)
        bar.addWidget(self.start_button)
        bar.addWidget(self.stop_button)
        bar.addWidget(self.results_button)
        bar.addStretch(1)

        self.status = QLabel("Not running.")
        self.status.setWordWrap(True)

        # Depth of the book around the mid price.
        self.depth_plot = style_plot(pg.PlotWidget(), "Live order book: cumulative size by distance from the mid",
                                     "size (BTC, cumulative)", "bps from mid", legend=False)
        self.bids = pg.PlotDataItem(pen=pg.mkPen(BID_COLOR, width=2), fillLevel=0, brush=pg.mkBrush(BID_COLOR + "44"))
        self.asks = pg.PlotDataItem(pen=pg.mkPen(ASK_COLOR, width=2), fillLevel=0, brush=pg.mkBrush(ASK_COLOR + "44"))
        self.depth_plot.addItem(self.bids)
        self.depth_plot.addItem(self.asks)
        self.depth_plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen(muted_color(), style=Qt.PenStyle.DashLine)))
        self._order_lines = {}

        # Mid price of the last minutes with the agent's order and fills.
        self.price_plot = style_plot(pg.PlotWidget(), "Mid price and the agent's order", "price", "seconds ago", legend=False)
        self.mid_line = pg.PlotDataItem(pen=pg.mkPen(muted_color(), width=2))
        self.price_plot.addItem(self.mid_line)
        self.agent_price = pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(strategy_color(AGENT), width=2))
        self.price_plot.addItem(self.agent_price)
        self.agent_price.hide()
        self.fill_points = pg.ScatterPlotItem(size=11, pen=pg.mkPen("w"), brush=pg.mkBrush(strategy_color(AGENT)))
        self.price_plot.addItem(self.fill_points)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(330)

        grid = QGridLayout()
        grid.addWidget(self.depth_plot, 0, 0)
        grid.addWidget(self.price_plot, 0, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(note(
            "Paper trading: the agent and the baselines trade the <b>live</b> order book with simulated fills. "
            "Nothing is sent to the exchange. Every strategy trades the same episodes, so they can be compared. "
            "Fills are simulated like in a backtest (against the book states that follow the order)."
        ))
        layout.addWidget(self.status)
        layout.addLayout(grid, 1)
        layout.addWidget(self.table)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(500)
        self._update_buttons()

    # Control -----------------------------------------------------------------

    def refresh_runs(self):
        current = self.run_choice.currentData()
        self._runs = [r for r in list_runs() if _usable(r)]
        self.run_choice.blockSignals(True)
        self.run_choice.clear()
        for r in self._runs:
            self.run_choice.addItem(r.name, r.name)
        i = self.run_choice.findData(current)
        self.run_choice.setCurrentIndex(max(i, 0))
        self.run_choice.blockSignals(False)
        if not self._runs and not self.handle:
            self.status.setText("No run with a trained model of the current simulator version (%d) found in the runs "
                                "folder. Train one first (Train + Evaluate), then come back." % SIM_VERSION)
        self._update_buttons()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.handle:
            self.refresh_runs()

    def start(self):
        if self.handle or self._starting or not self._runs:
            return
        run = next((r for r in self._runs if r.name == self.run_choice.currentData()), None)
        if run is None:
            return
        cfg = run.config()
        every_s = max(self.every.value() * 60, cfg.env.horizon + 30)
        self._starting = True
        self.status.setText("Loading the model and connecting…")
        self._update_buttons()
        task = _StartTask(run, self.venue.currentText().strip(), self.symbol.text().strip(), every_s,
                          self.with_agent.isChecked())
        task.signals.done.connect(self._started)
        task.signals.failed.connect(self._start_failed)
        self._task = task
        from PySide6.QtCore import QThreadPool

        QThreadPool.globalInstance().start(task)

    def _started(self, handle):
        self._starting = False
        self.handle = handle
        self.log.emit("Paper trading started into %s" % handle.run.path)
        self._update_buttons()

    def _start_failed(self, message):
        self._starting = False
        self.status.setText("Could not start: %s" % message)
        self.log.emit("Paper trading could not start: %s" % message)
        self._update_buttons()

    def stop(self):
        if not self.handle:
            return
        self.status.setText("Stopping…")
        self.handle.stop()
        self.log.emit("Paper trading stopped (%s)" % self.handle.run.path)
        self._final = self.handle
        self.handle = None
        self.status.setText("Stopped. Results: %s" % self._final.run.name)
        self._update_buttons()

    def shutdown(self):
        if self.handle:
            self.handle.stop()
            self.handle = None

    def _open_results(self):
        h = self.handle or getattr(self, "_final", None)
        if h:
            self.openRun.emit(h.run)

    def _update_buttons(self):
        running = self.handle is not None
        self.start_button.setEnabled(not running and not self._starting and bool(self._runs))
        self.stop_button.setEnabled(running)
        self.results_button.setEnabled(running or hasattr(self, "_final"))
        for w in (self.run_choice, self.venue, self.symbol, self.every, self.with_agent):
            w.setEnabled(not running and not self._starting)

    # Display -----------------------------------------------------------------

    def refresh(self):
        h = self.handle
        if not h or not self.isVisible():
            return
        state = h.session.state
        view = h.book.view(levels=h.book.depth, history=300)
        episode = state.get("episode")
        if state["status"] == "error":
            self.status.setText("Error: " + state["message"][-400:])
            return
        if view is None:
            self.status.setText("Connecting to %s %s … no book yet." % (h.book.venue, h.book.symbol))
            return
        age = time.time() - view["ts"]
        parts = ["<b>%s %s</b>" % (h.book.venue, h.book.symbol), "%d book updates" % h.feed.updates,
                 "episodes done: %d" % state["episodes_done"], state["status"]]
        if state["message"]:
            parts.append(state["message"])
        if age > 10:
            parts.append("<b>⚠ no new book for %.0f s</b>" % age)
        self.status.setText(" · ".join(parts))
        self._draw_book(view, episode)
        self._draw_price(view, episode)
        self._fill_table(state, episode)

    def _draw_book(self, view, episode):
        bids = np.array(view["bids"], dtype=float)
        asks = np.array(view["asks"], dtype=float)
        bids, asks = bids[~np.isnan(bids[:, 0])], asks[~np.isnan(asks[:, 0])]
        if len(bids) == 0 or len(asks) == 0:
            return
        mid = (bids[0, 0] + asks[0, 0]) / 2
        bx, ax = (bids[:, 0] / mid - 1) * 1e4, (asks[:, 0] / mid - 1) * 1e4
        self.bids.setData(bx[::-1], np.cumsum(bids[:, 1])[::-1])
        self.asks.setData(ax, np.cumsum(asks[:, 1]))
        shown = {}
        for name, order in ((episode or {}).get("orders") or {}).items():
            if order["price"] is not None:
                shown[name] = (order["price"] / mid - 1) * 1e4
        for name, x in shown.items():
            line = self._order_lines.get(name)
            if line is None:
                width = 3 if name == AGENT else 1
                line = pg.InfiniteLine(angle=90, pen=pg.mkPen(strategy_color(name), width=width))
                self.depth_plot.addItem(line)
                self._order_lines[name] = line
            line.setPos(x)
            line.show()
        for name, line in self._order_lines.items():
            if name not in shown:
                line.hide()

    def _draw_price(self, view, episode):
        now = view["ts"]
        self.mid_line.setData(view["mid_ts"] - now, view["mid"])
        orders = (episode or {}).get("orders") or {}
        agent = orders.get(AGENT)
        low, high = float(np.nanmin(view["mid"])), float(np.nanmax(view["mid"]))
        if agent and agent["price"] is not None:
            self.agent_price.setPos(agent["price"])
            self.agent_price.show()
            low, high = min(low, agent["price"]), max(high, agent["price"])
        else:
            self.agent_price.hide()
        pad = max((high - low) * 0.08, 1e-6)
        self.price_plot.setYRange(low - pad, high + pad, padding=0)
        fills = ((episode or {}).get("fills") or {}).get(AGENT) or []
        self.fill_points.setData([f[2] - now for f in fills], [f[0] for f in fills])

    def _fill_table(self, state, episode):
        result = state.get("result")
        names = list(((episode or {}).get("orders") or {}).keys())
        if not names and result:
            names = [n for n in result["strategies"] if n != MARKET_NOW]
        rows = [MARKET_NOW] + names if (episode or result) else []
        rows = list(dict.fromkeys(rows))
        self.table.setRowCount(len(rows))
        for r, name in enumerate(rows):
            order = ((episode or {}).get("orders") or {}).get(name)
            fills = ((episode or {}).get("fills") or {}).get(name) or []
            qty = sum(f[1] for f in fills)
            avg = sum(f[0] * f[1] for f in fills) / qty if qty else None
            records = (result or {}).get("records", {}).get(name, [])
            quality = np.mean([x["quality_bps"] for x in records]) if records else None
            if order:
                what = "market" if order["type"] == "market" else "limit %s @ %s" % (order["level"], fmt(order["price"], 2))
            else:
                what = "–"
            values = [short_name(name), what, fmt(qty, 3) if fills else "–", fmt(avg, 2) if avg else "–",
                      str(len(records)), fmt(quality, 2, signed=True) if quality is not None else "–"]
            for c, v in enumerate(values):
                item = QTableWidgetItem(v)
                if c == 0:
                    item.setForeground(pg.mkColor(strategy_color(name)))
                self.table.setItem(r, c, item)


def _usable(run):
    """Runs with a model of the current simulator version."""
    try:
        return run.has_model() and run.config().sim_version == SIM_VERSION
    except Exception:
        return False
