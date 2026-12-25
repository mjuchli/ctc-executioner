"""Episode replay: what a strategy did in one episode, step by step."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.datasets import display_name, load_book
from ctc_app.core.episodes import AGENT
from ctc_app.ui.common import fmt, muted_color, note, strategy_color, style_plot, text_color

STEP_COLUMNS = ["Step", "Time left (s)", "Inventory", "Level", "Order", "Limit price", "vs ask/bid at step", "Filled", "Avg fill", "Reward"]


class ReplayView(QWidget):
    EMPTY = (
        "<b>No episode selected.</b> Pick one to replay: double-click a row in the <b>Episodes</b> table of "
        "the Evaluation tab, or click a dot in the <b>Execution quality</b> chart of the Training tab. "
        "(Run a training or open a run under History first.)"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.records = {}  # strategy -> record of the same episode
        self.source = ""  # run (or job) the episode belongs to

        self.header = QLabel(self.EMPTY)
        self.header.setWordWrap(True)
        self.header.setTextFormat(Qt.TextFormat.RichText)
        self.strategy = QComboBox()
        self.strategy.currentTextChanged.connect(self._draw)
        self.overlay = QCheckBox("Show all strategies")
        self.overlay.setToolTip("Overlay the orders and fills of every strategy on this episode.")
        self.overlay.toggled.connect(self._draw)
        # Navigation through the episodes of an evaluation (or training).
        self.prev = QPushButton("◀ Previous")
        self.prev.setShortcut(QKeySequence("Ctrl+Left"))
        self.prev.setToolTip("Previous episode (⌘←)")
        self.next = QPushButton("Next ▶")
        self.next.setShortcut(QKeySequence("Ctrl+Right"))
        self.next.setToolTip("Next episode (⌘→)")
        self.position = QSpinBox()
        self.position.setMinimum(1)
        self.total = QLabel()
        self.order = QComboBox()
        self.order.setToolTip("Order to step through the episodes in.")
        self.prev.clicked.connect(lambda: self._go(self.position.value() - 1))
        self.next.clicked.connect(lambda: self._go(self.position.value() + 1))
        self.position.valueChanged.connect(lambda v: self._go(v))
        self.order.currentIndexChanged.connect(self._reorder)
        nav = QHBoxLayout()
        nav.addWidget(self.prev)
        nav.addWidget(QLabel("Episode"))
        nav.addWidget(self.position)
        nav.addWidget(self.total)
        nav.addWidget(self.next)
        nav.addSpacing(16)
        nav.addWidget(QLabel("Order"))
        nav.addWidget(self.order, 1)
        self.nav = QWidget()
        self.nav.setLayout(nav)
        self.nav.hide()
        self._episodes = []  # [{strategy: record}], all of one evaluation or training
        self._order = []  # indices into _episodes in the chosen order
        self._best = None
        self._kind = ""

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Strategy"))
        controls.addWidget(self.strategy, 1)
        controls.addWidget(self.overlay)

        self.price = style_plot(pg.PlotWidget(), "Order book and orders", "price", "seconds since episode start")
        self.inventory = style_plot(pg.PlotWidget(), "Remaining inventory", "BTC", "seconds since episode start")
        self.inventory.setXLink(self.price)
        self.agent_view = style_plot(pg.PlotWidget(), "Agent's view", "price input (bps)", "states before the decision (0 = now)")
        self.env_cfg = None  # environment settings of the run (features, lookback, ...)
        self.config = None  # the run's RunConfig
        self._step = 0

        self.steps = QTableWidget(0, len(STEP_COLUMNS))
        self.steps.setHorizontalHeaderLabels(STEP_COLUMNS)
        self.steps.verticalHeader().setVisible(False)
        self.steps.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.steps.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.steps.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.steps.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.steps.itemSelectionChanged.connect(self._step_selected)

        plots = QWidget()
        plots_layout = QVBoxLayout(plots)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.addWidget(self.price, 3)
        lower = QHBoxLayout()
        lower.addWidget(self.inventory, 1)
        lower.addWidget(self.agent_view, 1)
        lower_widget = QWidget()
        lower_widget.setLayout(lower)
        lower_widget.setMinimumHeight(240)
        plots_layout.addWidget(lower_widget, 2)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(plots)
        splitter.addWidget(self.steps)
        splitter.setSizes([600, 200])

        layout = QVBoxLayout(self)
        layout.addWidget(self.nav)
        layout.addWidget(self.header)
        layout.addLayout(controls)
        layout.addWidget(splitter, 1)
        layout.addWidget(note(
            "Lines: best bid, best ask and mid of the historical book. Horizontal segments: the limit price of "
            "each decision step while the order rests. Dots: fills (size ∝ quantity); triangles: the final market "
            "order. A sell fills when the bids reach its limit price, a buy when the asks do. Levels: negative = "
            "passive (sell above the ask, buy below the bid), positive = aggressive (sell below the ask, buy above "
            "the bid); a level is 1 bps or $0.10, see Settings. <b>Agent's view</b>: the book features the agent "
            "received at the step selected in the table (its feature settings, bps from the current best ask for "
            "\"window\"), and the price of the order it placed."
        ))

    def clear(self):
        """Forgets the shown episode (e.g. when the app shows another run)."""
        self.records = {}
        self._note = None
        self._rec = None
        self._step = 0
        self._episodes = []
        self._order = []
        self.nav.hide()
        self.strategy.blockSignals(True)
        self.strategy.clear()
        self.strategy.blockSignals(False)
        self.price.clear()
        self.inventory.clear()
        self.agent_view.clear()
        self.steps.setRowCount(0)
        self.header.setText(self.EMPTY)

    ORDERS_EVAL = [
        ("In time order", None),
        ("Agent: worst first", "agent"),
        ("Agent: best first", "-agent"),
        ("Agent vs best fixed strategy: worst first", "diff"),
        ("Agent vs best fixed strategy: best first", "-diff"),
    ]
    ORDERS_TRAIN = [("In time order", None), ("Worst first", "agent"), ("Best first", "-agent")]

    def set_episodes(self, episodes, index, kind="evaluation", best=None, note=None, source=None):
        """Shows episode `index` of a collection and enables stepping through
        it. episodes: [{strategy: record}]; best: the best fixed strategy (for
        the comparison order)."""
        self._episodes = episodes
        self._kind = kind
        self._best = best
        agent = AGENT
        has_agent = bool(episodes) and agent in episodes[0]
        orders = self.ORDERS_EVAL if kind == "evaluation" and has_agent and best else self.ORDERS_TRAIN if has_agent else self.ORDERS_TRAIN[:1]
        self.order.blockSignals(True)
        self.order.clear()
        for label, key in orders:
            self.order.addItem(label, key)
        self.order.blockSignals(False)
        self._order = list(range(len(episodes)))
        self.nav.setVisible(len(episodes) > 1)
        self._note_for = note
        self._show_position(self._order.index(index) + 1, source=source)

    def _reorder(self):
        if not self._episodes:
            return
        current = self._order[self.position.value() - 1]
        key = self.order.currentData()
        agent = AGENT
        if key is None:
            self._order = list(range(len(self._episodes)))
        else:
            def value(i):
                ep = self._episodes[i]
                q = ep[agent]["quality"]
                return q - ep[self._best]["quality"] if key.endswith("diff") else q
            self._order = sorted(range(len(self._episodes)), key=value, reverse=key.startswith("-"))
        # Start at the top of the new order (that is why one sorts).
        self._show_position(1 if key else self._order.index(current) + 1)

    def _go(self, position):
        if self._episodes and 1 <= position <= len(self._order) and position != getattr(self, "_position", None):
            self._show_position(position)

    def _show_position(self, position, source=None):
        self._position = position
        self.position.blockSignals(True)
        self.position.setMaximum(max(1, len(self._order)))
        self.position.setValue(position)
        self.position.blockSignals(False)
        self.prev.setEnabled(position > 1)
        self.next.setEnabled(position < len(self._order))
        index = self._order[position - 1]
        self.total.setText("of %d  (%s episode #%d)" % (len(self._order), self._kind, index + 1))
        self.show_episode(self._episodes[index], note=self._note_for, source=source)
        self._note_for = None  # the note only applies to the first episode shown

    def set_config(self, config):
        """RunConfig of the run the episodes belong to (for the agent's view)."""
        self.config = config

    def show_episode(self, records, note=None, source=None):
        """records: {strategy: record}, all for the same episode. note: why
        this episode is shown, if not picked by the user. source: the run it
        belongs to."""
        self.records = records
        self._note = note
        if source is not None:
            self.source = source
        current = self.strategy.currentText()
        self.strategy.blockSignals(True)
        self.strategy.clear()
        self.strategy.addItems(list(records))
        if current in records:
            self.strategy.setCurrentText(current)
        elif AGENT in records:
            self.strategy.setCurrentText(AGENT)
        self.strategy.blockSignals(False)
        self.overlay.setEnabled(len(records) > 1)
        self._draw()

    def _draw(self):
        if not self.records:
            return
        name = self.strategy.currentText()
        rec = self.records.get(name) or next(iter(self.records.values()))
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            book = load_book(rec["file"])
        finally:
            QApplication.restoreOverrideCursor()
        self._book = book

        prefix = "<i>%s</i><br>" % self._note if getattr(self, "_note", None) else ""
        if self.source:
            prefix = "Run <b>%s</b> · " % self.source + prefix
        self.header.setText(
            prefix + "<b>%s</b> · %s · start index %d · %s %s BTC · mid at start %s · bid %s / ask %s<br>"
            "<b>%s</b>: %s %s BTC at avg %s → quality <b>%s $/BTC</b> (%s bps), env return %s"
            % (
                display_name(rec["file"]), rec["start_time"], rec["start_index"], rec["side"].lower(),
                fmt(rec["inventory"], 4), fmt(rec["mid"]), fmt(rec["best_bid"]), fmt(rec["best_ask"]),
                name, "sold" if rec["side"] == "SELL" else "bought", fmt(rec["qty_executed"], 4), fmt(rec["avg_price"]), fmt(rec["quality"], 2, True),
                fmt(rec["quality_bps"], 2, True), fmt(rec["env_return"], 3, True),
            )
        )

        shown = list(self.records.values()) if self.overlay.isChecked() else [rec]
        start = rec["start_index"]
        end = max(r["end_index"] for r in shown)
        lo, hi = max(0, start - 10), min(len(book.getStates()) - 1, end + 10)
        states = book.getStates()
        t0 = states[start].getTimestamp()
        t = np.array([(states[i].getTimestamp() - t0).total_seconds() for i in range(lo, hi + 1)])
        bid = np.array([states[i].getBestBid() for i in range(lo, hi + 1)])
        ask = np.array([states[i].getBestAsk() for i in range(lo, hi + 1)])

        self.price.clear()
        self.inventory.clear()
        # The book in neutral tones so the strategy colours stand out.
        muted = muted_color()
        band = pg.mkColor(muted)
        band.setAlpha(45)
        bid_curve = self.price.plot(t, bid, pen=pg.mkPen(muted, width=1.5), name="best bid (lower) / ask")
        ask_curve = self.price.plot(t, ask, pen=pg.mkPen(muted, width=1.5))
        self.price.addItem(pg.FillBetweenItem(bid_curve, ask_curve, brush=pg.mkBrush(band)))
        self.price.plot(t, (bid + ask) / 2, pen=pg.mkPen(muted, width=1, style=Qt.PenStyle.DotLine), name="mid")
        self.price.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen(muted, style=Qt.PenStyle.DashLine)))

        for r in shown:
            color = strategy_color(r["policy"])
            fill_x, fill_y, fill_s, mkt_x, mkt_y = [], [], [], [], []
            inv_x, inv_y = [0.0], [r["inventory"]]
            remaining = r["inventory"]
            for step in r["steps"]:
                s0 = (states[step["index_start"]].getTimestamp() - t0).total_seconds()
                s1 = (states[max(step["index_end"], step["index_start"])].getTimestamp() - t0).total_seconds()
                if step["order_type"] == "limit" and step["price"] is not None:
                    self.price.plot([s0, max(s1, s0 + 0.5)], [step["price"]] * 2, pen=pg.mkPen(color, width=3))
                for p, q, ts in step["fills"]:
                    x = ts - t0.timestamp()
                    if step["order_type"] == "market":
                        mkt_x.append(x)
                        mkt_y.append(p)
                    else:
                        fill_x.append(x)
                        fill_y.append(p)
                        fill_s.append(q)
                    # Step shape: unchanged until the fill, then drops.
                    inv_x += [x, x]
                    inv_y += [inv_y[-1], max(0.0, remaining - q)]
                    remaining -= q
            if fill_x:
                sizes = 6 + 18 * np.sqrt(np.array(fill_s) / max(r["inventory"], 1e-9))
                self.price.addItem(pg.ScatterPlotItem(x=fill_x, y=fill_y, size=sizes, brush=pg.mkBrush(color), pen=pg.mkPen("w", width=0.5),
                                                      name="%s fills" % r["policy"]))
            if mkt_x:
                self.price.addItem(pg.ScatterPlotItem(x=mkt_x, y=mkt_y, symbol="t", size=12, brush=pg.mkBrush(color), pen=None,
                                                      name="%s market order" % r["policy"]))
            end_t = (states[max(r["end_index"], r["start_index"])].getTimestamp() - t0).total_seconds()
            inv_x.append(max(end_t, inv_x[-1]))
            inv_y.append(inv_y[-1])
            self.inventory.plot(inv_x, inv_y, pen=pg.mkPen(color, width=2), name=r["policy"])
        self.price.enableAutoRange()
        self.inventory.setYRange(0, rec["inventory"] * 1.05)
        self._rec = rec
        self._steps_table(rec)
        self._step = min(self._step, len(rec["steps"]) - 1) if rec["steps"] else 0
        self.steps.selectRow(self._step)
        self._draw_agent_view()

    def _steps_table(self, rec):
        steps = rec["steps"]
        self.steps.setRowCount(len(steps))
        for row, s in enumerate(steps):
            filled = sum(f[1] for f in s["fills"])
            avg = sum(f[0] * f[1] for f in s["fills"]) / filled if filled > 0 else None
            ask = None
            if s["price"] is not None:
                state = self._book.getState(s["index_start"])
                ask = state.getBestAsk() if rec["side"] == "SELL" else state.getBestBid()
            values = [
                str(row + 1), fmt(s["t"], 0), fmt(s["i"], 4),
                "–" if s["level"] is None else "0" if s["level"] == 0
                else "%+d %s" % (s["level"], "aggr." if s["level"] > 0 else "passive"),
                s["order_type"], fmt(s["price"]), "–" if ask is None else fmt(s["price"] - ask, 2, True),
                fmt(filled, 4), fmt(avg), fmt(s.get("reward"), 3, True),
            ]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if col != 4:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.steps.setItem(row, col, item)

    def _step_selected(self):
        rows = self.steps.selectionModel().selectedRows()
        if rows and rows[0].row() != self._step:
            self._step = rows[0].row()
            self._draw_agent_view()

    def _draw_agent_view(self):
        """What the agent saw at the selected step: its book features over the
        lookback, computed with the run's feature settings, and where it put
        its order relative to the current best ask/bid."""
        from ctc_executioner import features as feat

        view = self.agent_view
        view.clear()
        rec = getattr(self, "_rec", None)
        if rec is None or not rec["steps"] or self.config is None:
            view.setTitle("Agent's view (not available)", color=muted_color().name(), size="10pt")
            return
        env = self.config.env
        representation = env.features if self.config.sim_version >= 3 else "state"
        smoothing = env.smoothing if self.config.sim_version >= 3 else "none"
        step = rec["steps"][self._step]
        index = step["index_start"]
        if index < feat.history(env.lookback, smoothing, env.smoothing_window):
            view.setTitle("Agent's view (not enough history)", size="10pt")
            return
        f = feat.book_features(self._book, index, env.lookback, qty=rec["inventory"], levels=env.book_size,
                               representation=representation, smoothing=smoothing, window=env.smoothing_window)
        bids, asks = f[0::2, :, 0], f[1::2, :, 0]
        present_b, present_a = f[0::2, :, 1] > 0, f[1::2, :, 1] > 0
        x = np.arange(-env.lookback + 1, 1)
        color = strategy_color(rec["policy"])
        for lvl in range(1, env.book_size):
            view.plot(x[present_a[:, lvl]], asks[present_a[:, lvl], lvl], pen=pg.mkPen(color + "40", width=1))
            view.plot(x[present_b[:, lvl]], bids[present_b[:, lvl], lvl],
                      pen=pg.mkPen(color + "40", width=1, style=Qt.PenStyle.DashLine))
        view.plot(x, asks[:, 0], pen=pg.mkPen(color, width=2.5), name="best ask")
        view.plot(x, bids[:, 0], pen=pg.mkPen(color, width=2.5, style=Qt.PenStyle.DashLine), name="best bid")
        if step["price"] is not None:
            # The order in the same units: bps from the current best ask.
            ask_now = self._book.getState(index).getBestAsk()
            y = (step["price"] / ask_now - 1.0) * 1e4
            view.addItem(pg.InfiniteLine(pos=y, angle=0, pen=pg.mkPen(muted_color(), width=2),
                                         label="order (level %+d)" % step["level"], labelOpts={"position": 0.15}))
        smooth = "" if smoothing == "none" else ", %s %d" % (smoothing, env.smoothing_window)
        view.setTitle("Agent's view at step %d — \"%s\" features%s" % (self._step + 1, representation, smooth),
                      color=text_color().name(), size="10pt")
