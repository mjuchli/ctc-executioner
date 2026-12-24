"""Paper trading tab: the live order book and the orders of a paper trading
job (see core/paper.py; started with ▶ Paper trade, set up in Setup → Paper).

Nothing is sent to an exchange. The left chart shows the depth of the live
book in bps from the mid price, with the price of every strategy's current
limit order; the agent's order is the bold line.
"""

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.episodes import AGENT, MARKET_NOW
from ctc_app.ui.common import fmt, muted_color, note, short_name, strategy_color, style_plot
from ctc_app.ui.orders_table import OrdersTable, order_rows

COLUMNS = ["Strategy", "Order now", "Filled", "Avg fill price", "Executions", "Mean quality (bps)"]
BID_COLOR, ASK_COLOR = "#0072B2", "#D55E00"
IDLE = ("No paper trading job shown. Set it up in Setup → Paper and start it with ▶ Paper trade in the toolbar; "
        "a running job is shown here (or pick one in the Jobs panel).")


class PaperView(QWidget):
    openResults = Signal()  # the shown job's results, in the Evaluation tab

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entry = None

        self.status = QLabel(IDLE)
        self.status.setWordWrap(True)
        self.results_button = QPushButton("Open results")
        self.results_button.setToolTip("Show this job's executions in the Evaluation tab (agent vs baselines).")
        self.results_button.clicked.connect(self.openResults)
        top = QHBoxLayout()
        top.addWidget(self.status, 1)
        top.addWidget(self.results_button)

        # Depth of the book around the mid price.
        self.depth_plot = style_plot(pg.PlotWidget(), "Live order book: cumulative size by distance from the mid",
                                     "size (cumulative)", "bps from mid", legend=False)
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
        self.orders = OrdersTable("Orders of the current execution")

        grid = QGridLayout()
        grid.addWidget(self.depth_plot, 0, 0)
        grid.addWidget(self.price_plot, 0, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(note(
            "Paper trading: simulated trades on the <b>live</b> order book; nothing is sent to the exchange. With "
            "baselines, every strategy trades the same executions, so they can be compared. Fills are simulated "
            "like in a backtest (against the book states that follow the order)."
        ))
        layout.addLayout(grid, 1)
        tables = QHBoxLayout()
        tables.addWidget(self.table, 1)
        tables.addWidget(self.orders, 1)
        layout.addLayout(tables)
        self.results_button.setEnabled(False)

    # Showing a job -------------------------------------------------------------

    def show_entry(self, entry):
        self.entry = entry
        self.clear()
        if entry.paper_view:
            self.update_view(entry.paper_view)
        else:
            self.status.setText("Job #%d (%s): starting…" % (entry.id, entry.name))
        self.results_button.setEnabled(entry.eval_result is not None)

    def clear(self):
        self.bids.setData([], [])
        self.asks.setData([], [])
        self.mid_line.setData([], [])
        self.fill_points.setData([], [])
        self.agent_price.hide()
        for line in self._order_lines.values():
            line.hide()
        self.table.setRowCount(0)
        self.orders.clear()
        self.status.setText(IDLE if self.entry is None else "")

    def update_view(self, event):
        entry = self.entry
        state, view = event["state"], event["book"]
        running_episode = state.get("episode")
        # After an execution ends, its orders and fills stay shown until the next one.
        episode = running_episode or state.get("last_episode")
        self.results_button.setEnabled(entry is not None and entry.eval_result is not None)
        head = "<b>%s %s</b>" % (event["venue"], event["symbol"])
        if entry is not None:
            head = "Job #%d · %s" % (entry.id, head)
            if entry.status not in ("running", "stopping"):
                head += " · job %s" % entry.status
        if state["status"] == "error":
            self.status.setText(head + " · error: " + state["message"][-400:])
            return
        if view is None:
            self.status.setText(head + " · connecting… no book yet")
            return
        parts = [head, "%d book updates" % event["updates"], "executions done: %d" % state["episodes_done"],
                 state["status"]]
        if running_episode and running_episode.get("decision_clock"):
            left = episode["start_ts"] + episode["horizon"] - view["ts"]
            parts.append("%.0f s left in this execution" % max(left, 0))
        if state["message"]:
            parts.append(state["message"])
        running = entry is None or entry.status in ("running", "stopping")
        if running and time.time() - view["ts"] > 10:
            parts.append("<b>⚠ no new book for %.0f s</b>" % (time.time() - view["ts"]))
        self.status.setText(" · ".join(parts))
        self._draw_book(view, episode)
        self._draw_price(view, episode)
        self._fill_table(state, episode, event.get("stats") or {})
        self._fill_orders(episode, running_episode is not None)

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
        self.mid_line.setData(np.asarray(view["mid_ts"]) - now, np.asarray(view["mid"], dtype=float))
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

    def _fill_table(self, state, episode, stats):
        orders = (episode or {}).get("orders") or {}
        names = [AGENT, MARKET_NOW] + list(orders) + list(stats)
        names = [n for n in names if n in orders or n in stats or n == MARKET_NOW]
        rows = list(dict.fromkeys(names)) if (orders or stats) else []
        self.table.setRowCount(len(rows))
        for r, name in enumerate(rows):
            order = orders.get(name)
            fills = ((episode or {}).get("fills") or {}).get(name) or []
            qty = sum(f[1] for f in fills)
            avg = sum(f[0] * f[1] for f in fills) / qty if qty else None
            n, quality = stats.get(name, [0, None])
            if order:
                what = "market" if order["type"] == "market" else "limit %s @ %s" % (order["level"], fmt(order["price"], 2))
            else:
                what = "–"
            values = [short_name(name), what, fmt(qty, 4) if fills else "–", fmt(avg, 2) if avg else "–",
                      str(n), fmt(quality, 2, signed=True) if quality is not None else "–"]
            for c, v in enumerate(values):
                item = QTableWidgetItem(v)
                if c == 0:
                    item.setForeground(pg.mkColor(strategy_color(name)))
                self.table.setItem(r, c, item)

    def _fill_orders(self, episode, running):
        if not episode:
            self.orders.clear()
            return
        steps = episode.get("steps") or {}
        pending = episode.get("orders") or {}
        names = sorted(set(steps) | set(pending), key=lambda n: (n != AGENT, n != MARKET_NOW))
        rows = []
        for name in names:
            rows += order_rows(name, steps.get(name) or [], episode["start_ts"], episode["horizon"], pending.get(name))
        rows.sort(key=lambda r: -int(r[1]))  # newest decision first (stable: agent first within a step)
        self.orders.set_title("Orders of the %s execution (started %s UTC)" % (
            "current" if running else "last", time.strftime("%H:%M:%S", time.gmtime(episode["start_ts"]))))
        self.orders.set_rows(rows)
