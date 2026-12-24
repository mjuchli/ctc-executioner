"""Setup panel page for paper trading: who trades (a model or the baselines
only), what (side, quantity, horizon) and how often (once or repeatedly).

The market and pair are chosen here (any venue ccxt supports); they start as
the pair selected in Data → Market data. With a model, the trade is the one
the model was trained for (its run's settings), shown read-only.
"""

import copy

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.config import SIM_VERSION, PaperConfig
from ctc_app.core.runs import list_runs
from ctc_app.ui.common import note
from ctc_app.ui.market_page import _symbols, _venues

VENUES = ["bitfinex", "kraken", "bybit", "coinbase", "okx", "binance"]
SYMBOLS = ["BTC/USD", "ETH/USD", "BTC/USDT", "ETH/USDT"]


def _help(name):
    return PaperConfig.__dataclass_fields__[name].metadata["help"]


def _model_runs():
    """Runs with a model of the current simulator version (no paper runs)."""
    out = []
    for r in list_runs():
        try:
            if r.has_model() and r.config().sim_version == SIM_VERSION:
                out.append(r)
        except Exception:
            pass
    return out


class PaperSetup(QWidget):
    changed = Signal()

    def __init__(self, pair_provider, parent=None):
        super().__init__(parent)
        self.pair_provider = pair_provider  # () -> (venue, symbol): the default pair

        self.venue = QComboBox()
        self.venue.setEditable(True)
        self.venue.addItems(sorted(set(VENUES) | set(_venues())))
        self.venue.setToolTip(_help("venue") + " Type another name if it is not listed.")
        self.symbol = QComboBox()
        self.symbol.setEditable(True)
        self.symbol.setToolTip(_help("symbol") + " Type another pair if it is not listed.")
        self.venue.currentTextChanged.connect(self._venue_changed)
        self.pair_info = QLabel()
        self.pair_info.setWordWrap(True)

        self.model = QComboBox()
        self.model.setToolTip(_help("model"))
        self.model.currentIndexChanged.connect(self._model_changed)
        self.model_info = QLabel()
        self.model_info.setWordWrap(True)

        self.side = QComboBox()
        self.side.addItems(["SELL", "BUY"])
        self.inventory = QDoubleSpinBox()
        self.inventory.setDecimals(4)
        self.inventory.setRange(0.0001, 1000)
        self.inventory.setSingleStep(0.1)
        self.horizon = QSpinBox()
        self.horizon.setRange(10, 3600)
        self.horizon.setSingleStep(10)
        self.horizon.setSuffix(" s")
        self.step = QSpinBox()
        self.step.setRange(1, 600)
        self.step.setSuffix(" s")
        for w, name in ((self.side, "side"), (self.inventory, "inventory"), (self.horizon, "horizon"),
                        (self.step, "step_seconds")):
            w.setToolTip(_help(name))

        self.once = QRadioButton("Once, right away")
        self.repeat = QRadioButton("Repeat every")
        group = QButtonGroup(self)
        group.addButton(self.once)
        group.addButton(self.repeat)
        self.every = QDoubleSpinBox()
        self.every.setRange(0.5, 1440)
        self.every.setDecimals(1)
        self.every.setSuffix(" min")
        self.every.setToolTip(_help("every_min"))
        self.once.setToolTip(_help("mode"))
        self.repeat.setToolTip(_help("mode"))
        self.baselines = QCheckBox("Baselines trade alongside")
        self.baselines.setToolTip(_help("baselines"))

        who = QGroupBox("Who trades")
        f = QFormLayout(who)
        f.addRow("Model", self.model)
        f.addRow(self.model_info)
        f.addRow(self.baselines)

        market = QHBoxLayout()
        market.addWidget(self.venue, 1)
        market.addWidget(self.symbol, 1)
        what = QGroupBox("Trade")
        f = QFormLayout(what)
        f.addRow("Market", market)
        f.addRow(self.pair_info)
        f.addRow("Side", self.side)
        f.addRow("Quantity", self.inventory)
        f.addRow("Within", self.horizon)
        f.addRow("Decide every", self.step)

        when = QGroupBox("When")
        v = QVBoxLayout(when)
        v.addWidget(self.once)
        row = QHBoxLayout()
        row.addWidget(self.repeat)
        row.addWidget(self.every)
        row.addStretch(1)
        v.addLayout(row)

        layout = QVBoxLayout(self)
        layout.addWidget(who)
        layout.addWidget(what)
        layout.addWidget(when)
        layout.addWidget(note(
            "Start with <b>▶ Paper trade</b> in the toolbar. The trades are simulated on the <b>live</b> order book: "
            "nothing is sent to the exchange. Watch it in the Paper trading tab; the job appears in the Jobs panel, "
            "the results in the Evaluation tab and in Runs."
        ))
        layout.addStretch(1)

        for w in (self.side, self.model):
            w.currentIndexChanged.connect(self.changed)
        for w in (self.venue, self.symbol):
            w.currentTextChanged.connect(self.changed)
            w.currentTextChanged.connect(self._check_pair)
        for w in (self.inventory, self.every):
            w.valueChanged.connect(self.changed)
        for w in (self.horizon, self.step):
            w.valueChanged.connect(self.changed)
        for w in (self.once, self.repeat, self.baselines):
            w.toggled.connect(self.changed)
        self.once.toggled.connect(lambda: self.every.setEnabled(self.repeat.isChecked()))
        self.refresh_models()
        self.set_config(PaperConfig())

    # Models -------------------------------------------------------------------

    def refresh_models(self):
        current = self.model.currentData()
        self._runs = {r.model_path: r for r in _model_runs()}
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItem("None (baselines only)", "")
        for path, r in self._runs.items():
            cfg = r.config()
            self.model.addItem("%s — %s, %s %g" % (r.name, cfg.train.algorithm, cfg.env.side.lower(), cfg.env.inventory), path)
        i = self.model.findData(current)
        self.model.setCurrentIndex(max(i, 0))
        self.model.blockSignals(False)
        self._model_changed()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_models()

    # Market -------------------------------------------------------------------

    def _venue_changed(self, venue):
        current = self.symbol.currentText()
        self.symbol.blockSignals(True)
        self.symbol.clear()
        self.symbol.addItems(list(dict.fromkeys(_symbols(venue.strip().lower()) + SYMBOLS)))
        self.symbol.setCurrentText(current or SYMBOLS[0])
        self.symbol.blockSignals(False)

    def pair(self):
        return self.venue.currentText().strip().lower(), self.symbol.currentText().strip().upper()

    def _set_pair(self, venue, symbol):
        if not venue or not symbol:
            venue, symbol = self.pair_provider()
        self.venue.setCurrentText(venue or VENUES[0])
        self.symbol.setCurrentText(symbol or SYMBOLS[0])

    def _check_pair(self):
        """Note when the model was trained on another market."""
        run = self.selected_run() if hasattr(self, "_runs") else None
        text = ""
        if run is not None:
            d = run.config().data
            trained = (d.venue or "").lower(), (d.symbol or "").upper()
            if d.source == "market" and all(trained) and trained != self.pair():
                text = "The model was trained on %s %s." % trained
        self.pair_info.setText(text)
        self.pair_info.setVisible(bool(text))

    def selected_run(self):
        return self._runs.get(self.model.currentData() or "")

    def _model_changed(self):
        run = self.selected_run()
        locked = run is not None
        for w in (self.side, self.inventory, self.horizon, self.step):
            w.setEnabled(not locked)
        if locked:
            env = run.config().env
            self._free = getattr(self, "_free", None) or self._trade_values()
            self._show_trade(env.side, env.inventory, env.horizon, env.step_seconds)
            self.model_info.setText("Trades as trained: the side, quantity and times below are the model's.")
        else:
            if getattr(self, "_free", None):
                self._show_trade(*self._free)
                self._free = None
            self.model_info.setText("Only the baselines trade (see Settings → Evaluation).")
        self.baselines.setEnabled(locked)  # without a model the baselines are what trades
        self._check_pair()
        self.changed.emit()

    def _trade_values(self):
        return self.side.currentText(), self.inventory.value(), self.horizon.value(), self.step.value()

    def _show_trade(self, side, inventory, horizon, step):
        for w in (self.side, self.inventory, self.horizon, self.step):
            w.blockSignals(True)
        self.side.setCurrentText(side)
        self.inventory.setValue(inventory)
        self.horizon.setValue(horizon)
        self.step.setValue(step)
        for w in (self.side, self.inventory, self.horizon, self.step):
            w.blockSignals(False)

    # Config -------------------------------------------------------------------

    def set_config(self, p):
        self._set_pair(p.venue, p.symbol)
        i = self.model.findData(p.model)
        self.model.setCurrentIndex(max(i, 0))
        if not p.model or i < 0:
            self._show_trade(p.side, p.inventory, p.horizon, p.step_seconds)
        (self.repeat if p.mode == "repeat" else self.once).setChecked(True)
        self.every.setValue(p.every_min)
        self.every.setEnabled(p.mode == "repeat")
        self.baselines.setChecked(p.baselines)

    def apply_to(self, p):
        p.venue, p.symbol = self.pair()
        p.model = self.model.currentData() or ""
        p.mode = "repeat" if self.repeat.isChecked() else "once"
        p.every_min = self.every.value()
        p.baselines = self.baselines.isChecked()
        side, inventory, horizon, step = self._free if p.model and getattr(self, "_free", None) else self._trade_values()
        p.side, p.inventory, p.horizon, p.step_seconds = side, inventory, horizon, step

    def job_config(self, current):
        """(config, model path, problems) of a paper trading job. current: the
        config of the Setup panel (data, evaluation settings for the
        baselines, environment defaults)."""
        venue, symbol = self.pair()
        problems = []
        if not venue or not symbol:
            problems.append("Choose a market and pair in the Paper tab.")
        run = self.selected_run()
        if run is not None:
            cfg = copy.deepcopy(run.config())
            cfg.name = "paper-" + run.name
            cfg.eval = copy.deepcopy(current.eval)  # baselines as set now
        else:
            cfg = copy.deepcopy(current)
            cfg.name = "paper-baselines"
            cfg.train.init_model = ""
        self.apply_to(cfg.paper)
        if run is None:
            p = cfg.paper
            cfg.env.side, cfg.env.inventory, cfg.env.horizon, cfg.env.step_seconds = (
                p.side, p.inventory, p.horizon, p.step_seconds)
            if p.horizon % p.step_seconds:
                problems.append("The horizon must be a multiple of the decision interval.")
        cfg.data.source, cfg.data.venue, cfg.data.symbol = "market", venue, symbol
        return cfg, (run.model_path if run else None), problems
