"""Training view: live learning curves of the running (or a loaded) training."""

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from ctc_app.ui.common import fmt, note, strategy_color, style_plot, zero_line
from ctc_app.core.episodes import AGENT


def rolling_mean(values, window):
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return a
    c = np.cumsum(np.insert(a, 0, 0.0))
    hi = np.arange(1, a.size + 1)
    lo = np.maximum(0, hi - window)
    return (c[hi] - c[lo]) / (hi - lo)


class TrainingView(QWidget):
    episodeClicked = Signal(dict)  # episode record

    def __init__(self, parent=None):
        super().__init__(parent)
        self.records = []
        self.target = 0
        self._dirty = False
        self._t_start = None

        self.status = QLabel("No training yet.")
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)

        color = strategy_color(AGENT)
        self.quality_plot = style_plot(pg.PlotWidget(), "Execution quality per episode", "$/BTC vs mid at start", "episode")
        zero_line(self.quality_plot)
        self.quality_points = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush(color + "55"), name="episode")
        self.quality_points.sigClicked.connect(self._clicked)
        self.quality_mean = pg.PlotDataItem(pen=pg.mkPen(color, width=2.5), name="rolling mean")
        self.quality_plot.addItem(self.quality_points)
        self.quality_plot.addItem(self.quality_mean)

        self.return_plot = style_plot(pg.PlotWidget(), "Episode return: actual vs expected by the network", "return (bps)", "episode")
        zero_line(self.return_plot)
        self.return_mean = pg.PlotDataItem(pen=pg.mkPen(color, width=2), name="actual (rolling mean)")
        self.return_plot.addItem(self.return_mean)
        self.q_mean = pg.PlotDataItem(pen=pg.mkPen("#0072B2", width=2, style=pg.QtCore.Qt.PenStyle.DashLine),
                                      name="expected by the network (rolling mean)")
        self.return_plot.addItem(self.q_mean)

        self.explore_plot = style_plot(pg.PlotWidget(), "Exploration ε and training loss", "ε", "episode")
        self.epsilon = pg.PlotDataItem(pen=pg.mkPen("#0072B2", width=2), name="ε (left)")
        self.explore_plot.addItem(self.epsilon)
        self.explore_plot.setYRange(0, 1.05)
        # Loss on its own axis to the right.
        self.loss_view = pg.ViewBox()
        self.explore_plot.showAxis("right")
        self.explore_plot.getAxis("right").setLabel("loss (rolling mean)")
        self.explore_plot.scene().addItem(self.loss_view)
        self.explore_plot.getAxis("right").linkToView(self.loss_view)
        self.loss_view.setXLink(self.explore_plot)
        self.loss = pg.PlotDataItem(pen=pg.mkPen("#CC79A7", width=1.5))
        self.loss_view.addItem(self.loss)
        self.explore_plot.plotItem.legend.addItem(self.loss, "loss (right)")
        self.explore_plot.getViewBox().sigResized.connect(
            lambda: self.loss_view.setGeometry(self.explore_plot.getViewBox().sceneBoundingRect())
        )

        self.levels_plot = style_plot(
            pg.PlotWidget(), "Limit levels chosen (last 200 episodes)", "% of decisions",
            "level:  ← passive (better price, may not fill)  ·  aggressive (fills sooner) →",
        )
        self.levels_bars = pg.BarGraphItem(x=[], height=[], width=0.8, brush=color)
        self.levels_plot.addItem(self.levels_bars)

        grid = QGridLayout()
        grid.addWidget(self.quality_plot, 0, 0)
        grid.addWidget(self.return_plot, 0, 1)
        grid.addWidget(self.explore_plot, 1, 0)
        grid.addWidget(self.levels_plot, 1, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addLayout(grid, 1)
        layout.addWidget(note(
            "<b>Execution quality</b>: average fill price minus the mid price at the episode start (sells; "
            "reversed for buys), in $ per BTC. Higher is better; a market order typically scores minus half the spread "
            "and more. Training episodes include exploration (random actions with probability ε), so they look worse "
            "than the evaluation. Click a point to replay that episode. <b>Episode return</b>: the reward the agent "
            "learns from (bps); the dashed line is what the network expected at the episode start. While ε is high "
            "the actual episodes include random actions, so the expectation is naturally higher; once ε is low, an "
            "expectation that stays well above the actual return means the network overestimates; if it "
            "drifts away without bound, training diverges. A rising <b>loss</b> alone is normal while exploration "
            "decreases."
        ))

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._redraw)
        self._timer.start(250)

    def start(self, target):
        self.records = []
        self.target = target
        self._t_start = time.time()
        self.progress.setRange(0, target)
        self.progress.setValue(0)
        self.status.setText("Starting…")
        self._dirty = True

    def add(self, record):
        self.records.append(record)
        self._dirty = True

    def load(self, records, target=None, t_start=None):
        """Shows the given records; t_start (unix time) enables the rate and
        ETA for a job that is still running."""
        self.records = list(records)
        self.target = target or len(records)
        self._t_start = t_start
        self.progress.setRange(0, max(1, self.target))
        self.progress.setValue(len(records))
        self._dirty = True

    def _clicked(self, item, points, *args):
        if points:
            i = int(points[0].data())
            if 0 <= i < len(self.records):
                self.episodeClicked.emit(self.records[i])

    def _redraw(self):
        if not self._dirty:
            return
        self._dirty = False
        n = len(self.records)
        self.progress.setValue(min(n, self.progress.maximum()))
        if n == 0:
            for item in (self.quality_mean, self.return_mean, self.epsilon, self.loss):
                item.setData([], [])
            self.quality_points.setData([])
            self.levels_bars.setOpts(x=[], height=[])
            return
        window = max(10, n // 20)
        x = np.arange(1, n + 1)
        q = np.array([r["quality"] for r in self.records])
        self.quality_points.setData(x=x, y=q, data=np.arange(n))
        self.quality_mean.setData(x, rolling_mean(q, window))
        self.quality_mean.opts["name"] = "rolling mean (%d)" % window
        self.return_mean.setData(x, rolling_mean([r["env_return"] for r in self.records], window))
        q_x = np.array([i + 1 for i, r in enumerate(self.records) if r.get("q_estimate") is not None])
        self.q_mean.setData(q_x, rolling_mean([r["q_estimate"] for r in self.records if r.get("q_estimate") is not None], window))
        self.epsilon.setData(x, [r.get("epsilon") or 0.0 for r in self.records])
        loss_x = np.array([i + 1 for i, r in enumerate(self.records) if r.get("loss") is not None])
        loss_y = rolling_mean([r["loss"] for r in self.records if r.get("loss") is not None], window)
        self.loss.setData(loss_x, loss_y)
        if loss_y.size:
            self.loss_view.setYRange(0, float(loss_y.max()) * 1.05 + 1e-9)

        levels = [s["level"] for r in self.records[-200:] for s in r["steps"] if s["order_type"] == "limit"]
        if levels:
            values, counts = np.unique(levels, return_counts=True)
            self.levels_bars.setOpts(x=values, height=100.0 * counts / counts.sum(), width=0.8)

        last = self.records[-1]
        recent = q[-window:]
        text = "Episode %d of %d · steps %s · ε %s · loss %s · rolling quality %s $/BTC" % (
            n, self.target, "{:,}".format(last.get("timesteps", 0)), fmt(last.get("epsilon"), 3),
            fmt(last.get("loss"), 4), fmt(float(recent.mean()), 2, signed=True),
        )
        if self._t_start and n:
            elapsed = time.time() - self._t_start
            rate = n / elapsed if elapsed > 0 else 0
            remaining = (self.target - n) / rate if rate > 0 else 0
            text += " · %.1f episodes/s · ETA %s" % (rate, time.strftime("%M:%S", time.gmtime(remaining)))
        self.status.setText(text)
