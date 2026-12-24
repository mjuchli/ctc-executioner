"""Evaluation view: does the agent execute better than simple strategies?"""

from datetime import datetime, timezone

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.datasets import display_name
from ctc_app.core.episodes import AGENT
from ctc_app.ui.common import fmt, fmt_ci, fmt_pct, note, short_name, strategy_color, style_plot, zero_line
from ctc_app.ui.orders_table import OrdersTable, episode_rows

SUMMARY_COLUMNS = [
    "Strategy",
    "Quality $/BTC (95% CI)",
    "Quality bps",
    "Median $/BTC",
    "vs market now $/BTC",
    "Better than market",
    "Executed by final market order",
    "Unexecuted BTC",
    "Steps",
]


def _num_item(value, text):
    item = QTableWidgetItem(text)
    item.setData(Qt.ItemDataRole.UserRole, value)
    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


class _SortableItem(QTableWidgetItem):
    def __lt__(self, other):
        a = self.data(Qt.ItemDataRole.UserRole)
        b = other.data(Qt.ItemDataRole.UserRole)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        return super().__lt__(other)


class EvaluationView(QWidget):
    episodeRequested = Signal(int)  # index of the episode in the evaluation

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result = None

        self.verdict = QLabel("No evaluation yet. Run Train + Evaluate, or evaluate a saved model.")
        self.verdict.setWordWrap(True)
        self.verdict.setTextFormat(Qt.TextFormat.RichText)
        self.verdict.setStyleSheet("font-size: 13pt; padding: 6px;")
        self.progress = QProgressBar()
        self.progress.hide()

        self.summary = QTableWidget(0, len(SUMMARY_COLUMNS))
        self.summary.setHorizontalHeaderLabels(SUMMARY_COLUMNS)
        self.summary.verticalHeader().setVisible(False)
        self.summary.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.summary.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.summary.horizontalHeader().setStretchLastSection(True)
        for col, tip in {
            1: "Price improvement over the mid at the episode start (sells: avg price − mid, buys: mid − avg price), "
               "$ per BTC, with the 95% confidence interval.",
            4: "Paired difference to a market order at the episode start, on the same episodes.",
            5: "Share of episodes in which the strategy got a better price than the market order.",
            6: "Share of the inventory that had to be executed by the market order at the end of the horizon.",
        }.items():
            self.summary.horizontalHeaderItem(col).setToolTip(tip)

        self.bars = style_plot(pg.PlotWidget(), "Mean execution quality (95% CI)", "$/BTC vs mid at start", legend=False)
        zero_line(self.bars)
        self.diff_plot = style_plot(pg.PlotWidget(), "Agent minus best baseline, per episode", "episodes", "$/BTC", legend=False)

        self.episodes = QTableWidget(0, 0)
        self.episodes.verticalHeader().setVisible(False)
        self.episodes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.episodes.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.episodes.setSortingEnabled(True)
        self.episodes.cellDoubleClicked.connect(self._open_episode)
        self.episodes.itemSelectionChanged.connect(self._show_orders)
        self.orders = OrdersTable("Orders: select an episode above")

        charts = QHBoxLayout()
        charts.addWidget(self.bars)
        charts.addWidget(self.diff_plot)
        charts_widget = QWidget()
        charts_widget.setLayout(charts)

        episodes_box = QWidget()
        episodes_layout = QVBoxLayout(episodes_box)
        episodes_layout.setContentsMargins(0, 0, 0, 0)
        episodes_layout.addWidget(QLabel("Episodes (select one to see its orders, double-click to replay; columns "
                                         "sortable)"))
        episodes_layout.addWidget(self.episodes)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.summary)
        splitter.addWidget(charts_widget)
        splitter.addWidget(episodes_box)
        splitter.addWidget(self.orders)
        splitter.setSizes([240, 280, 220, 220])

        layout = QVBoxLayout(self)
        layout.addWidget(self.verdict)
        layout.addWidget(self.progress)
        layout.addWidget(splitter, 1)
        layout.addWidget(note(
            "All strategies run on the <b>same</b> randomly drawn test episodes, so differences are compared per "
            "episode. Episodes that overlap in time see the same market, so confidence intervals count each "
            "non-overlapping time window (one horizon long) as one observation. A difference counts as real only if "
            "its 95% confidence interval excludes zero. Beating the "
            "market order is easy (it pays the spread); the agent has to beat the <b>best baseline</b>. "
            "The simulator replays historical books and cannot react to your orders, has no queue position, and "
            "can reuse liquidity across decision steps, so live results will be worse."
        ))

    def start(self, total):
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.progress.show()
        self.verdict.setText("Evaluating…")

    def set_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def load(self, result, cfg=None):
        selected = self.episodes.selectionModel().selectedRows()
        selected = self.episodes.item(selected[0].row(), 0).data(Qt.ItemDataRole.UserRole) if selected else 0
        self.result = result
        self.progress.hide()
        self._verdict(result, cfg)
        self._summary(result)
        self._charts(result)
        self._episodes(result)
        self._select_episode(selected)

    # Verdict ----------------------------------------------------------------

    def _verdict(self, result, cfg):
        summary = result["summary"]
        n = summary[result["baseline"]]["episodes"]
        w = summary[result["baseline"]].get("windows")
        sample = "%d episodes" % n if w is None else "%d episodes (%d independent time windows)" % (n, w)
        lines = []
        if AGENT not in summary:
            lines.append("Baselines only (no agent evaluated), %s." % sample)
        else:
            best = result.get("best_baseline")
            c = result.get("agent_vs_best")
            algorithm = result.get("algorithm") or "DQN"
            if c and c["diff_mean"] is not None:
                diff = "%s ± %s $/BTC" % (fmt(c["diff_mean"], 2, True), fmt(c["diff_ci"], 2))
                if c["significant"] and c["diff_mean"] > 0:
                    lines.append("<span style='color:#009E73'>✔ The agent (%s) beat the best baseline (%s) by %s</span>, "
                                 "better in %s of %s." % (algorithm, best, diff, fmt_pct(c["win_rate"]), sample))
                elif c["significant"]:
                    lines.append("<span style='color:#D55E00'>✖ The agent (%s) was worse than the best baseline (%s): %s</span>, "
                                 "better in only %s of %s." % (algorithm, best, diff, fmt_pct(c["win_rate"]), sample))
                else:
                    lines.append("≈ No significant difference between the agent (%s) and the best baseline (%s): %s over %s. "
                                 "Differences smaller than about %s $/BTC cannot be detected with this much test data."
                                 % (algorithm, best, diff, sample, fmt(c["diff_ci"], 2)))
            m = result["comparisons"].get(AGENT)
            if m:
                lines.append("<small>vs market order now: %s $/BTC, better in %s of episodes.</small>"
                             % (fmt_ci(m["diff_mean"], m["diff_ci"]), fmt_pct(m["win_rate"])))
        caveats = []
        if result.get("stopped"):
            caveats.append("evaluation was stopped early")
        if w is not None and w < 30:
            caveats.append("only %d independent time windows in the test data: add more test data for firm conclusions" % w)
        if cfg is not None:
            if cfg.env.fill_model == "original":
                caveats.append("fill model 'original' overstates passive orders")
            caveats += [w for w in cfg.warnings()]
        if caveats:
            lines.append("<small style='color:#E69F00'>⚠ " + "; ".join(caveats) + "</small>")
        self.verdict.setText("<br>".join(lines))

    # Tables and charts ----------------------------------------------------------

    def _summary(self, result):
        names = result["strategies"]
        self.summary.setRowCount(len(names))
        for row, name in enumerate(names):
            s = result["summary"][name]
            c = result["comparisons"].get(name)
            name_item = QTableWidgetItem("■ " + name)
            name_item.setForeground(pg.mkColor(strategy_color(name)))
            if name == result.get("best_baseline"):
                name_item.setToolTip("Best baseline")
                name_item.setText(name_item.text() + "  (best baseline)")
            self.summary.setItem(row, 0, name_item)
            cells = [
                (s["quality_mean"], fmt_ci(s["quality_mean"], s["quality_ci"])),
                (s["quality_bps_mean"], fmt(s["quality_bps_mean"], 2, True)),
                (s["quality_median"], fmt(s["quality_median"], 2, True)),
                (c["diff_mean"] if c else None, fmt_ci(c["diff_mean"], c["diff_ci"]) + (" *" if c["significant"] else "") if c else "baseline"),
                (c["win_rate"] if c else None, fmt_pct(c["win_rate"]) if c else "–"),
                (s["market_share"], fmt_pct(s["market_share"])),
                (s["unexecuted_mean"], fmt(s["unexecuted_mean"], 4)),
                (s["steps_mean"], fmt(s["steps_mean"], 1)),
            ]
            for col, (value, text) in enumerate(cells, start=1):
                self.summary.setItem(row, col, _num_item(value, text))
        self.summary.horizontalHeaderItem(4).setText("vs market now $/BTC (* = significant)")

    def _charts(self, result):
        names = result["strategies"]
        self.bars.clear()
        zero_line(self.bars)
        means = np.array([result["summary"][n]["quality_mean"] or 0.0 for n in names])
        cis = np.array([result["summary"][n]["quality_ci"] or 0.0 for n in names])
        x = np.arange(len(names))
        brushes = [pg.mkBrush(strategy_color(n)) for n in names]
        self.bars.addItem(pg.BarGraphItem(x=x, height=means, width=0.6, brushes=brushes))
        self.bars.addItem(pg.ErrorBarItem(x=x, y=means, height=2 * cis, beam=0.2, pen=pg.mkPen(width=1.5)))
        axis = self.bars.getAxis("bottom")
        axis.setTicks([[(i, short_name(n)) for i, n in enumerate(names)]])

        self.diff_plot.clear()
        best = result.get("best_baseline")
        records = result["records"]
        if AGENT in records and best:
            d = np.array([a["quality"] - b["quality"] for a, b in zip(records[AGENT], records[best])])
            if d.size:
                hist, edges = np.histogram(d, bins=min(40, max(10, d.size // 5)))
                self.diff_plot.addItem(pg.BarGraphItem(
                    x0=edges[:-1], x1=edges[1:], height=hist, brush=strategy_color(AGENT) + "AA", pen=None
                ))
                self.diff_plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen(width=1.5, style=Qt.PenStyle.DashLine)))
                self.diff_plot.addItem(pg.InfiniteLine(pos=float(d.mean()), angle=90, pen=pg.mkPen(strategy_color(AGENT), width=2),
                                                       label="mean", labelOpts={"position": 0.9}))
                self.diff_plot.setTitle("Agent minus %s, per episode (right of 0 = agent better)" % short_name(best))

    def _episodes(self, result):
        names = result["strategies"]
        records = result["records"]
        base = records[result["baseline"]]
        columns = ["#", "File", "Start"] + names
        self.episodes.setSortingEnabled(False)
        self.episodes.clear()
        self.episodes.setColumnCount(len(columns))
        self.episodes.setHorizontalHeaderLabels(columns)
        self.episodes.setRowCount(len(base))
        for row, r in enumerate(base):
            first = _SortableItem(str(row + 1))
            first.setData(Qt.ItemDataRole.UserRole, row)
            self.episodes.setItem(row, 0, first)
            self.episodes.setItem(row, 1, QTableWidgetItem(display_name(r["file"])))
            self.episodes.setItem(row, 2, QTableWidgetItem(r["start_time"]))
            for col, name in enumerate(names, start=3):
                q = records[name][row]["quality"]
                item = _SortableItem(fmt(q, 2, True))
                item.setData(Qt.ItemDataRole.UserRole, q)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.episodes.setItem(row, col, item)
        self.episodes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.episodes.setSortingEnabled(True)

    def _select_episode(self, index):
        """Selects the episode with this index (the first one if it is gone)."""
        rows = self.episodes.rowCount()
        for row in range(rows):
            if self.episodes.item(row, 0).data(Qt.ItemDataRole.UserRole) == index:
                self.episodes.selectRow(row)
                return
        if rows:
            self.episodes.selectRow(0)
        else:
            self._show_orders()

    def _show_orders(self):
        rows = self.episodes.selectionModel().selectedRows() if self.result else []
        if not rows:
            self.orders.set_title("Orders: select an episode above")
            self.orders.clear()
            return
        index = self.episodes.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        base = self.result["records"][self.result["baseline"]][index]
        start = datetime.fromtimestamp(base["start_ts"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self.orders.set_title("Orders of episode %d (started %s UTC, %s %s)" % (
            index + 1, start, base["side"].lower(), fmt(base["inventory"], 4)))
        self.orders.set_rows(episode_rows(self.result["records"], self.result["strategies"], index))

    def _open_episode(self, row, column):
        if self.result is None:
            return
        index = self.episodes.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self.episodeRequested.emit(index)
