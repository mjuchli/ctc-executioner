"""The Run page's pipeline: what to run, as four cards and one Run button.

    1 Strategy    execution (market making is planned)
    2 Model       select an existing model | configure a new one | baselines only
    3 Training    optional: the data to train on, the hyperparameters
    4 Evaluation  optional: the data to evaluate on, or paper trading

Which job the Run button starts follows from what is switched on (see Plan):
train, evaluate, both, or paper trade (after training, if that is on too).
The pipeline edits one RunConfig; it is built by current_config().
"""

import copy
import json
import os
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QRadioButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.compat import model_file_problem
from ctc_app.core.config import SIM_VERSION, RunConfig
from ctc_app.core.runs import Run, list_runs
from ctc_app.ui.cards import Card, CardStack, Disclosure
from ctc_app.ui.common import note
from ctc_app.ui.data_source import _symbols, _venues

# Which editor goes where (every editor of Settings appears exactly once).
MODEL_TRADE = [("env", "side"), ("env", "inventory"), ("env", "horizon"), ("env", "step_seconds")]
MODEL_LEVELS = [("env", "level_unit"), ("env", "level_min"), ("env", "level_max"), ("env", "level_step")]
MODEL_OBSERVATION = [("env", "lookback"), ("env", "book_size"), ("env", "features"), ("env", "smoothing"),
                     ("env", "smoothing_window")]
MODEL_AGENT = [("train", "algorithm"), ("train", "lstm_units"), ("train", "n_quantiles")]
MODEL_SIMULATOR = [("env", "fill_model"), ("env", "market_impact"), ("env", "reward")]
TRAINING = [("train", "episodes"), ("train", "seed")]
HYPERPARAMETERS = [("train", n) for n in (
    "learning_rate", "buffer_size", "learning_starts", "batch_size", "gamma", "tau", "target_update_interval",
    "train_freq", "gradient_steps", "exploration_fraction", "exploration_initial", "exploration_final", "device",
    "cpu_threads")]
EVALUATION = [("eval", "episodes"), ("eval", "seed")]
BASELINES = [("eval", "limit_levels"), ("eval", "include_random")]
PLACED = (MODEL_TRADE + MODEL_LEVELS + MODEL_OBSERVATION + MODEL_AGENT + MODEL_SIMULATOR + TRAINING
          + HYPERPARAMETERS + EVALUATION + BASELINES)

PAPER_VENUES = ["bitfinex", "kraken", "bybit", "coinbase", "okx", "binance"]
PAPER_SYMBOLS = ["BTC/USD", "ETH/USD", "BTC/USDT", "ETH/USDT"]


@dataclass(frozen=True)
class Plan:
    """What is switched on. model: "existing" | "new" | "baselines"; source: where the evaluation
    runs, "market" (a recorded period) or "paper" (the live book)."""

    strategy: str = "execution"
    model: str = "new"
    train: bool = True
    evaluate: bool = True
    source: str = "market"

    def label(self):
        """The Run button's text; empty when there is nothing to run."""
        paper = self.source == "paper"
        if self.train and self.evaluate:
            return "Train + Paper trade" if paper else "Train + Evaluate"
        if self.train:
            return "Train"
        if self.evaluate:
            if paper:
                return "Paper trade"
            return "Evaluate baselines" if self.model == "baselines" else "Evaluate"
        return ""


def paper_job_config(current, model_path):
    """(config, problems) of a paper trading job. current: the pipeline's config (the
    evaluation settings, the baselines' trade and the paper settings); model_path: a saved
    model, or None for the baselines only. With a model the trade is the one it was trained for."""
    problems = []
    p = current.paper
    venue, symbol = p.venue.strip().lower(), p.symbol.strip().upper()
    if not venue or not symbol:
        problems.append("Choose a market and pair for paper trading.")
    if model_path:
        run = Run(os.path.dirname(model_path))
        try:
            cfg = copy.deepcopy(run.config())
        except Exception:
            return None, problems + ["Cannot read the settings of the model's run."]
        cfg.name = "paper-" + run.name
        cfg.eval = copy.deepcopy(current.eval)  # baselines as set now
    else:
        cfg = copy.deepcopy(current)
        cfg.name = "paper-baselines"
        cfg.train.init_model = ""
        if cfg.env.horizon % cfg.env.step_seconds:
            problems.append("The horizon must be a multiple of the decision interval.")
    cfg.strategy = current.strategy
    cfg.paper = copy.deepcopy(p)
    cfg.paper.venue, cfg.paper.symbol, cfg.paper.model = venue, symbol, model_path or ""
    cfg.paper.side, cfg.paper.inventory = cfg.env.side, cfg.env.inventory
    cfg.paper.horizon, cfg.paper.step_seconds = cfg.env.horizon, cfg.env.step_seconds
    cfg.data.source, cfg.data.venue, cfg.data.symbol = "market", venue, symbol
    return cfg, problems


def _episodes_of(run):
    try:
        with open(run.file("train_episodes.jsonl")) as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


class PipelineView(QWidget):
    changed = Signal()
    runRequested = Signal()
    stopRequested = Signal()

    def __init__(self, settings, source, parent=None):
        super().__init__(parent)
        self.settings, self.source = settings, source
        self._syncing = False
        self._queueing, self._can_stop, self._label = False, False, ""
        self._runs = {}  # model path -> Run
        self._trained = {}  # model path -> run config dict

        self.cards = CardStack()
        self._build_strategy()
        self._build_model()
        self._build_training()
        self._build_evaluation()
        for card in (self.strategy_card, self.model_card, self.training_card, self.evaluation_card):
            self.cards.add(card)
        self.cards.expand(self.model_card)

        self.run_name = settings.name
        presets = QToolButton()
        presets.setText("Presets ▾")
        presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(presets)
        menu.addAction("Save preset…", self._save_preset)
        menu.addAction("Load preset…", self._load_preset)
        menu.addAction("Defaults", lambda: self.set_config(RunConfig()))
        presets.setMenu(menu)
        top = QHBoxLayout()
        top.addWidget(QLabel("Run name"))
        top.addWidget(self.run_name, 1)
        top.addWidget(presets)

        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.run_button = QPushButton()
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self.runRequested)
        self.stop_button = QPushButton("■ Stop")
        self.stop_button.clicked.connect(self.stopRequested)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button, 1)
        buttons.addWidget(self.stop_button)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.cards, 1)
        layout.addWidget(self.problems)
        layout.addLayout(buttons)

        settings.changed.connect(self.refresh)
        source.changed.connect(self.refresh)
        self.refresh_models()
        self.set_config(RunConfig())

    # Cards ----------------------------------------------------------------------

    def _build_strategy(self):
        self.strategy_card = Card("1", "Strategy")
        self.strategy = QComboBox()
        self.strategy.addItem("Execution", "execution")
        self.strategy.addItem("Market making (planned)", "market making")
        self.strategy.model().item(1).setEnabled(False)
        self.strategy.setItemData(1, "Not implemented yet.", Qt.ItemDataRole.ToolTipRole)
        self.strategy.currentIndexChanged.connect(self.refresh)
        layout = self.strategy_card.body_layout
        layout.addWidget(self.strategy)
        layout.addWidget(note(
            "<b>Execution</b>: trade a given quantity as well as possible within a time limit, with limit orders "
            "and a market order for what is left. The agent is compared with simple fixed strategies. "
            "<b>Market making</b> (quoting both sides of the book) is planned."))

    def _build_model(self):
        self.model_card = Card("2", "Model")
        self.model_existing = QRadioButton("Select existing")
        self.model_new = QRadioButton("Configure new")
        self.model_baselines = QRadioButton("Baselines only")
        self.model_new.setChecked(True)
        self.model_baselines.setToolTip("No model: the fixed-level baselines trade (set in Evaluation).")
        group = QButtonGroup(self)
        modes = QHBoxLayout()
        for b in (self.model_existing, self.model_new, self.model_baselines):
            group.addButton(b)
            modes.addWidget(b)
            b.toggled.connect(self._model_mode_changed)
        modes.addStretch(1)

        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._model_picked)
        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        self.model_info.setTextFormat(Qt.TextFormat.RichText)
        self.existing_box = QWidget()
        v = QVBoxLayout(self.existing_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.model_combo)

        s = self.settings
        self.sec_trade = s.section("Trade", MODEL_TRADE)
        self.sec_agent = s.section("Agent", MODEL_AGENT)
        # Rarely changed: collapsed until opened.
        self.sec_levels = Disclosure("Price levels", s.section("", MODEL_LEVELS))
        self.sec_observation = Disclosure("What the agent sees", s.section("", MODEL_OBSERVATION))
        self.sec_simulator = Disclosure("Simulator assumptions", s.section("", MODEL_SIMULATOR))

        layout = self.model_card.body_layout
        layout.addLayout(modes)
        layout.addWidget(self.existing_box)
        layout.addWidget(self.model_info)
        for w in (self.sec_trade, self.sec_agent, self.sec_levels, self.sec_observation, self.sec_simulator):
            layout.addWidget(w)

    def _build_training(self):
        self.training_card = Card("3", "Training", optional=True)
        self.training_card.enabledChanged.connect(self.refresh)
        self.train_slot = QVBoxLayout()
        self.train_slot.setContentsMargins(0, 0, 0, 0)
        self.train_continue = note("")
        self.algorithm_defaults = QPushButton("Algorithm defaults")
        self.algorithm_defaults.setToolTip(
            "Apply the tuned training settings (learning rate, target update, …) for the selected learning "
            "algorithm; other settings stay as they are.")
        self.algorithm_defaults.clicked.connect(self.settings.apply_algorithm_defaults)
        advanced = QWidget()
        v = QVBoxLayout(advanced)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.settings.section("", HYPERPARAMETERS))
        v.addWidget(self.algorithm_defaults)
        layout = self.training_card.body_layout
        layout.addLayout(self.train_slot)
        layout.addWidget(self.source.train_period)
        layout.addWidget(self.settings.section("Training", TRAINING))
        layout.addWidget(self.train_continue)
        layout.addWidget(Disclosure("Hyperparameters", advanced))

    def _build_evaluation(self):
        self.evaluation_card = Card("4", "Evaluation", optional=True)
        self.evaluation_card.enabledChanged.connect(self.refresh)
        self.eval_market = QRadioButton("Market data")
        self.eval_paper = QRadioButton("Paper trading")
        self.eval_market.setChecked(True)
        self.eval_market.setToolTip("Replay a recorded period; all strategies run on the same episodes.")
        self.eval_paper.setToolTip("Trade the live order book of an exchange with simulated fills; nothing is sent "
                                   "to the exchange.")
        group = QButtonGroup(self)
        modes = QHBoxLayout()
        for b in (self.eval_market, self.eval_paper):
            group.addButton(b)
            modes.addWidget(b)
            b.toggled.connect(self.refresh)
        modes.addStretch(1)

        self.market_page = QWidget()
        mp = QVBoxLayout(self.market_page)
        mp.setContentsMargins(0, 0, 0, 0)
        self.eval_slot = QVBoxLayout()
        self.eval_slot.setContentsMargins(0, 0, 0, 0)
        self.eval_overlap = note("")
        self.eval_data_note = note("The market, its sampling and the kind of data are the ones chosen in Training.")
        mp.addLayout(self.eval_slot)
        mp.addWidget(self.eval_data_note)
        mp.addWidget(self.source.test_period)
        mp.addWidget(self.settings.section("Evaluation", EVALUATION))
        mp.addWidget(self.eval_overlap)

        self.paper_venue = QComboBox()
        self.paper_venue.setEditable(True)
        self.paper_venue.addItems(sorted(set(PAPER_VENUES) | set(_venues())))
        self.paper_venue.setToolTip("Exchange to paper trade on (any venue ccxt supports). Type another name if it is "
                                    "not listed.")
        self.paper_symbol = QComboBox()
        self.paper_symbol.setEditable(True)
        self.paper_symbol.setToolTip("Pair to paper trade. Type another pair if it is not listed.")
        self.paper_venue.currentTextChanged.connect(self._paper_venue_changed)
        self.paper_venue.currentTextChanged.connect(self.refresh)
        self.paper_symbol.currentTextChanged.connect(self.refresh)
        self.paper_once = QRadioButton("Once, right away")
        self.paper_repeat = QRadioButton("Repeat every")
        self.paper_once.setChecked(True)
        when = QButtonGroup(self)
        when.addButton(self.paper_once)
        when.addButton(self.paper_repeat)
        self.paper_every = QDoubleSpinBox()
        self.paper_every.setRange(0.5, 1440)
        self.paper_every.setDecimals(1)
        self.paper_every.setValue(5.0)
        self.paper_every.setSuffix(" min")
        self.paper_every.setToolTip("Minutes between execution starts (at least the horizon).")
        self.paper_every.valueChanged.connect(self.refresh)
        self.paper_once.toggled.connect(lambda: self.paper_every.setEnabled(self.paper_repeat.isChecked()))
        self.paper_once.toggled.connect(self.refresh)
        self.paper_baselines = QCheckBox("Baselines trade alongside")
        self.paper_baselines.setChecked(True)
        self.paper_baselines.setToolTip("Let the baselines trade the same executions, so the agent can be compared "
                                        "with them. Paper orders do not move the market, so this costs nothing.")
        self.paper_baselines.toggled.connect(self.refresh)
        self.paper_info = note("")
        self.paper_page = QWidget()
        pp = QVBoxLayout(self.paper_page)
        pp.setContentsMargins(0, 0, 0, 0)
        market = QGroupBox("Live market")
        mf = QHBoxLayout(market)
        mf.addWidget(self.paper_venue, 1)
        mf.addWidget(self.paper_symbol, 1)
        schedule = QGroupBox("When")
        sv = QVBoxLayout(schedule)
        sv.addWidget(self.paper_once)
        row = QHBoxLayout()
        row.addWidget(self.paper_repeat)
        row.addWidget(self.paper_every)
        row.addStretch(1)
        sv.addLayout(row)
        pp.addWidget(market)
        pp.addWidget(schedule)
        pp.addWidget(self.paper_baselines)
        pp.addWidget(self.paper_info)
        self.paper_every.setEnabled(False)

        self.sec_baselines = self.settings.section("Baselines", BASELINES)
        layout = self.evaluation_card.body_layout
        layout.addLayout(modes)
        layout.addWidget(self.market_page)
        layout.addWidget(self.paper_page)
        layout.addWidget(self.sec_baselines)
        self.paper_page.hide()

    # Models -----------------------------------------------------------------------

    def refresh_models(self):
        """Models that can be selected: of the current simulator and the strategy chosen."""
        keep = self.model_path()
        self._runs, self._trained = {}, {}
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for run in list_runs():
            if not run.has_model():
                continue
            try:
                cfg = run.config()
            except Exception:
                continue
            if cfg.sim_version != SIM_VERSION or cfg.strategy != self.strategy.currentData():
                continue
            if model_file_problem(run.model_path):
                continue  # e.g. left incomplete by a job that was killed while saving
            self._runs[run.model_path] = run
            self._trained[run.model_path] = cfg.to_dict()
            self.model_combo.addItem("%s — %s, %s %g BTC in %d s · %s episodes" % (
                run.name, cfg.train.algorithm, cfg.env.side.lower(), cfg.env.inventory, cfg.env.horizon,
                "{:,}".format(_episodes_of(run))), run.model_path)
        i = self._find_model(keep)
        self.model_combo.setCurrentIndex(i if i >= 0 else (0 if self.model_combo.count() else -1))
        self.model_combo.blockSignals(False)
        has = self.model_combo.count() > 0
        self.model_existing.setEnabled(has)
        self.model_existing.setToolTip("" if has else "No saved model of the current simulator yet: train one first.")
        if not has and self.model_existing.isChecked():
            self.model_new.setChecked(True)

    def _find_model(self, path):
        """Index of the model at path in the list (paths compared as absolute paths), or -1."""
        if not path:
            return -1
        for i in range(self.model_combo.count()):
            if os.path.abspath(self.model_combo.itemData(i)) == os.path.abspath(path):
                return i
        return -1

    def model_path(self):
        return self.model_combo.currentData() or "" if self.model_existing.isChecked() else ""

    def _model_picked(self, *_):
        path = self.model_combo.currentData()
        if path and self.model_existing.isChecked():
            self.settings.load_model_settings(path)
        self.refresh()

    def _model_mode_changed(self, *_):
        if self._syncing:
            return
        if self.model_existing.isChecked():
            path = self.model_combo.currentData()
            if path:
                self.settings.load_model_settings(path)
        self.refresh()

    # Paper ---------------------------------------------------------------------------

    def _paper_venue_changed(self, venue):
        current = self.paper_symbol.currentText()
        self.paper_symbol.blockSignals(True)
        self.paper_symbol.clear()
        self.paper_symbol.addItems(list(dict.fromkeys(_symbols(venue.strip().lower()) + PAPER_SYMBOLS)))
        self.paper_symbol.setCurrentText(current or PAPER_SYMBOLS[0])
        self.paper_symbol.blockSignals(False)

    def paper_pair(self):
        return self.paper_venue.currentText().strip().lower(), self.paper_symbol.currentText().strip().upper()

    # Plan ----------------------------------------------------------------------------

    def plan(self):
        model = "existing" if self.model_existing.isChecked() else "baselines" if self.model_baselines.isChecked() \
            else "new"
        return Plan(
            strategy=self.strategy.currentData(),
            model=model,
            train=self.training_card.is_enabled() and model != "baselines",
            evaluate=self.evaluation_card.is_enabled(),
            source="paper" if self.eval_paper.isChecked() else "market",
        )

    def state(self):
        p = self.plan()
        return {"model": p.model, "train": self.training_card.is_enabled(), "evaluate": p.evaluate,
                "source": p.source}

    def set_state(self, d):
        self._syncing = True
        try:
            mode = d.get("model")
            if mode == "existing" and not self.model_combo.count():
                mode = "new"  # no model to select
            {"existing": self.model_existing, "baselines": self.model_baselines}.get(mode, self.model_new).setChecked(True)
            self.training_card.set_enabled(bool(d.get("train", True)))
            self.evaluation_card.set_enabled(bool(d.get("evaluate", True)))
            (self.eval_paper if d.get("source") == "paper" else self.eval_market).setChecked(True)
        finally:
            self._syncing = False
        self.refresh()

    # Config ----------------------------------------------------------------------------

    def current_config(self):
        cfg = RunConfig()
        errors = self.settings.apply_to(cfg)
        self.source.apply_to(cfg.data)
        plan = self.plan()
        cfg.strategy = plan.strategy
        cfg.train.init_model = self.model_path()
        p = cfg.paper
        p.venue, p.symbol = self.paper_pair()
        p.mode = "repeat" if self.paper_repeat.isChecked() else "once"
        p.every_min = self.paper_every.value()
        p.baselines = self.paper_baselines.isChecked() or plan.model == "baselines"
        p.model = cfg.train.init_model
        p.side, p.inventory, p.horizon, p.step_seconds = (cfg.env.side, cfg.env.inventory, cfg.env.horizon,
                                                          cfg.env.step_seconds)
        return cfg, errors

    def set_config(self, cfg, state=None):
        """Shows cfg. state: the plan to show (see state()); by default everything is on, with the
        model the config continues, or a new one."""
        self._syncing = True
        try:
            self.strategy.setCurrentIndex(max(0, self.strategy.findData(cfg.strategy)))
            self.refresh_models()
            self.settings.set_config(cfg)
            self.source.set_config(cfg.data)
            p = cfg.paper
            self.paper_venue.setCurrentText(p.venue or self.source.pair()[0])
            self._paper_venue_changed(self.paper_venue.currentText())
            self.paper_symbol.setCurrentText(p.symbol or self.source.pair()[1])
            (self.paper_repeat if p.mode == "repeat" else self.paper_once).setChecked(True)
            self.paper_every.setValue(p.every_min)
            self.paper_every.setEnabled(p.mode == "repeat")
            self.paper_baselines.setChecked(p.baselines)
            i = self._find_model(cfg.train.init_model)
            if i >= 0:
                self.model_combo.setCurrentIndex(i)
        finally:
            self._syncing = False
        state = state or {"model": "existing" if i >= 0 else "new", "train": True, "evaluate": True,
                          "source": "market"}
        if state.get("model") == "existing" and i < 0:
            # The model is not available (another simulator or strategy): never fall back to a different one.
            state = {**state, "model": "new", "train": True}
        self.set_state(state)

    def show_evaluate(self, run, paper=False):
        """Sets the pipeline up to evaluate (or paper trade) the model of run, without training."""
        cfg = run.config()
        cfg.train.init_model = run.model_path
        keep, _ = self.current_config()
        cfg.eval = keep.eval
        cfg.paper = keep.paper
        cfg.data = keep.data
        cfg.name = "eval-" + run.name if not paper else "paper-" + run.name
        self.set_config(cfg, {"model": "existing", "train": False, "evaluate": True,
                              "source": "paper" if paper else "market"})

    # Refreshing the cards -----------------------------------------------------------------

    def _place_data(self, plan):
        """The data box lives in the first card that needs it."""
        in_train = plan.train or not (plan.evaluate and plan.source == "market")
        target, other = (self.train_slot, self.eval_slot) if in_train else (self.eval_slot, self.train_slot)
        other.removeWidget(self.source.box)
        if target.indexOf(self.source.box) < 0:
            target.addWidget(self.source.box)
        self.source.box.show()
        self.eval_data_note.setVisible(in_train)

    def refresh(self, *_):
        if self._syncing:
            return
        self._syncing = True
        try:
            self._sync()
        finally:
            self._syncing = False
        self.changed.emit()

    def _sync(self):
        plan = self.plan()
        existing, baselines = plan.model == "existing", plan.model == "baselines"
        # What each choice allows.
        self.existing_box.setVisible(existing)
        self.sec_observation.setVisible(not baselines)
        self.sec_agent.setVisible(not baselines)
        self.settings.lock(existing and bool(self.model_combo.currentData()))
        if baselines:
            self.training_card.set_enabled(False, locked=True, tip="Baselines do not train.")
        elif plan.model == "new":
            self.training_card.set_enabled(True, locked=True, tip="A new model has to be trained.")
        else:
            self.training_card.check.setEnabled(True)
            self.training_card.check.setToolTip("Continue training the selected model, or skip to evaluate it.")
        plan = self.plan()
        paper = plan.source == "paper"
        self.market_page.setVisible(not paper)
        self.paper_page.setVisible(paper)
        self.source.test_period.setVisible(not paper and self.source.kind() == "market")
        self._place_data(plan)
        self.strategy_card.set_summary("Execution" if plan.strategy == "execution" else "Market making")

        cfg, errors = self.current_config()
        self._summaries(plan, cfg)
        self._model_info(plan, cfg)
        self._notes(plan, cfg)
        self._run_state(plan, cfg, errors)

    def _trade_text(self, cfg):
        e = cfg.env
        return "%s %g BTC in %d s" % (e.side.lower(), e.inventory, e.horizon)

    def _summaries(self, plan, cfg):
        if plan.model == "existing":
            run = self._runs.get(cfg.train.init_model)
            self.model_card.set_summary("%s · %s" % (run.name if run else "–", self._trade_text(cfg)))
        elif plan.model == "baselines":
            self.model_card.set_summary("Baselines only · %s" % self._trade_text(cfg))
        else:
            self.model_card.set_summary("New · %s · %s" % (cfg.train.algorithm, self._trade_text(cfg)))
        if not plan.train:
            self.training_card.set_summary("Skipped")
        else:
            self.training_card.set_summary("%s · %s episodes" % (self.source.describe("train"),
                                                                 "{:,}".format(cfg.train.episodes)))
        if not plan.evaluate:
            self.evaluation_card.set_summary("Skipped")
        elif plan.source == "paper":
            p = cfg.paper
            self.evaluation_card.set_summary("Paper · %s %s · %s" % (
                p.venue or "–", p.symbol or "–", "once" if p.mode == "once" else "every %g min" % p.every_min))
        else:
            self.evaluation_card.set_summary("%s · %d episodes + baselines" % (
                self.source.describe("test"), cfg.eval.episodes))

    def _model_info(self, plan, cfg):
        if plan.model == "new":
            text = "A new model is trained from scratch with these settings."
        elif plan.model == "baselines":
            text = "No model: the fixed-level baselines trade (set in Evaluation)."
        elif not cfg.train.init_model:
            text = "Select a saved model."
        else:
            from ctc_app.core.compat import check_trained_config

            errors, warnings = check_trained_config(self._trained[cfg.train.init_model], cfg)
            if errors:
                text = "<span style='color:#D55E00'>Does not fit the current settings:</span> " + " ".join(errors)
            elif warnings:
                text = "<span style='color:#E69F00'>Trained with different settings:</span> " + " ".join(warnings)
            else:
                text = "<span style='color:#009E73'>Fits the current settings.</span> The settings that define the " \
                       "model are taken from its run and locked."
        self.model_info.setText("<small>%s</small>" % text)

    def _notes(self, plan, cfg):
        self.train_continue.setText(
            "Training continues the selected model." if plan.model == "existing" else "")
        self.train_continue.setVisible(plan.model == "existing")
        warning = self._overlap_with_model(plan, cfg)
        self.eval_overlap.setText("<span style='color:#E69F00'>⚠ %s</span>" % warning if warning else "")
        self.eval_overlap.setVisible(bool(warning))
        if plan.model == "existing":
            self.paper_info.setText("The model trades as it was trained: %s." % self._trade_text(cfg))
        elif plan.model == "baselines":
            self.paper_info.setText("Only the baselines trade: %s (set in Model)." % self._trade_text(cfg))
        else:
            self.paper_info.setText("A new model is trained first, then it paper trades %s." % self._trade_text(cfg))
        self.paper_baselines.setEnabled(plan.model != "baselines")

    def _overlap_with_model(self, plan, cfg):
        """The model being evaluated was trained on the period it is tested on."""
        if plan.model != "existing" or plan.train or not plan.evaluate or plan.source != "market":
            return ""
        trained = self._trained.get(cfg.train.init_model)
        d = (trained or {}).get("data", {})
        if d.get("source") != "market" or cfg.data.source != "market":
            return ""
        if (d.get("venue"), d.get("symbol")) != (cfg.data.venue, cfg.data.symbol):
            return ""
        from ctc_app.core.datasets import utc_us

        try:
            if utc_us(cfg.data.test_start) < utc_us(d["train_end"]) and utc_us(d["train_start"]) < utc_us(cfg.data.test_end):
                return "The test period overlaps the period this model was trained on, so the results are not out-of-sample."
        except (ValueError, KeyError):
            pass
        return ""

    def problems_for(self, plan, cfg, errors):
        """(problems, warnings) that matter for what is switched on."""
        problems = list(errors)
        for p in cfg.validate():
            if "training period" in p and not plan.train:
                continue
            if "test period" in p and not (plan.evaluate and plan.source == "market"):
                continue
            if "epsilon" in p and not plan.train:
                continue
            if "training file" in p or "test file" in p:
                continue  # file sources are no longer offered
            problems.append(p)
        if plan.model == "existing" and not cfg.train.init_model:
            problems.append("Select a saved model.")
        if plan.evaluate and plan.source == "paper":
            venue, symbol = self.paper_pair()
            if not venue or not symbol:
                problems.append("Choose a market and pair for paper trading.")
        warnings = []
        for w in cfg.warnings():
            if "overlap" in w or "before the training" in w:
                if plan.train and plan.evaluate and plan.source == "market":
                    warnings.append(w)
            elif "evaluation episodes" in w:
                if plan.evaluate and plan.source == "market":
                    warnings.append(w)
            elif "Files used for both" not in w:
                warnings.append(w)
        return problems, warnings

    def _run_state(self, plan, cfg, errors):
        problems, warnings = self.problems_for(plan, cfg, errors)
        lines = ["<span style='color:#D55E00'>✖ %s</span>" % p for p in problems]
        lines += ["<span style='color:#E69F00'>⚠ %s</span>" % w for w in warnings]
        self.problems.setText("<br>".join(lines))
        self.problems.setVisible(bool(lines))
        self._label = plan.label()
        self.set_queue_state(self._queueing, self._can_stop)

    def set_queue_state(self, queueing, can_stop):
        """queueing: a job is running, so the next one is queued."""
        self._queueing, self._can_stop = queueing, can_stop
        label = self._label
        self.run_button.setText("▶ %s %s" % ("Queue" if queueing else "Start", label) if label else "Nothing to run")
        self.run_button.setEnabled(bool(label))
        self.stop_button.setEnabled(can_stop)

    # Presets ---------------------------------------------------------------------------

    def _save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", "preset.json", "JSON (*.json)")
        if path:
            self.current_config()[0].save(path)

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", "", "JSON (*.json)")
        if path:
            with open(path) as f:
                self.set_config(RunConfig.from_dict(json.load(f)))
