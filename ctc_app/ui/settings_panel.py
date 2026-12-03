"""Settings panel, generated from the config dataclasses.

Every field of EnvConfig, TrainConfig and EvalConfig gets an editor chosen by
its type, with the field's help text as tooltip and inline description.
"""

import json
from dataclasses import fields

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ctc_app.core.config import EnvConfig, EvalConfig, RunConfig, TrainConfig

LABELS = {
    "side": "Side",
    "inventory": "Inventory (BTC)",
    "horizon": "Horizon (s)",
    "step_seconds": "Decision interval (s)",
    "level_unit": "Level unit",
    "level_min": "Most passive level (−)",
    "level_max": "Most aggressive level (+)",
    "level_step": "Level step",
    "lookback": "Lookback (states)",
    "book_size": "Book levels",
    "fill_model": "Fill model",
    "features": "Price features",
    "smoothing": "Smoothing",
    "smoothing_window": "Smoothing window (states)",
    "reward": "Reward",
    "market_impact": "Market impact",
    "episodes": "Episodes",
    "learning_rate": "Learning rate",
    "buffer_size": "Replay buffer",
    "learning_starts": "Learning starts (steps)",
    "batch_size": "Batch size",
    "gamma": "Discount γ",
    "tau": "Target update τ",
    "target_update_interval": "Target update interval",
    "train_freq": "Train every n steps",
    "gradient_steps": "Gradient steps",
    "exploration_fraction": "Exploration fraction",
    "exploration_initial": "Initial ε",
    "exploration_final": "Final ε",
    "lstm_units": "LSTM units",
    "algorithm": "Learning algorithm",
    "n_quantiles": "Quantiles (QR-DQN)",
    "device": "Device",
    "cpu_threads": "CPU threads",
    "seed": "Seed",
    "init_model": "Model",
    "limit_levels": "Fixed-level baselines (− passive, + aggr.)",
    "include_random": "Random baseline",
}

# Settings that define a saved model (its inputs, actions and network): they
# are taken from the model's run and cannot be edited while it is selected.
FIXED_BY_MODEL = {
    ("env", "side"), ("env", "level_unit"), ("env", "level_min"), ("env", "level_max"),
    ("env", "level_step"), ("env", "lookback"), ("env", "book_size"), ("train", "lstm_units"),
    ("env", "features"), ("env", "smoothing"), ("env", "smoothing_window"), ("train", "algorithm"),
    ("train", "n_quantiles"),
}

GROUPS = [
    ("env", "Environment", EnvConfig),
    ("train", "Training", TrainConfig),
    ("eval", "Evaluation", EvalConfig),
]


class _ModelChoice(QWidget):
    """Start a new model, or continue training one saved in a run. Runs are
    marked by whether their model fits the current settings."""

    changed = Signal()
    NEW = ""

    def __init__(self):
        super().__init__()
        self.config_provider = None  # set by the settings panel: current RunConfig
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(18)
        self.combo.currentIndexChanged.connect(self._selected)
        self.combo.showPopup = self._show_popup
        browse = QPushButton("Other file…")
        browse.clicked.connect(self._pick)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.combo, 1)
        row.addWidget(browse)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.status)
        self._value = self.NEW
        self._rebuild()

    def value(self):
        return self._value

    def set_value(self, path):
        self._value = path or self.NEW
        self._rebuild()

    def _runs(self):
        from ctc_app.core.runs import list_runs

        return [r for r in list_runs() if r.has_model()]

    def _status_of(self, run_config):
        """'ok', 'warn' or 'error' and the reasons, against the current settings."""
        from ctc_app.core.compat import check_trained_config

        if self.config_provider is None:
            return "ok", []
        errors, warnings = check_trained_config(run_config, self.config_provider())
        if errors:
            return "error", errors
        return ("warn", warnings) if warnings else ("ok", [])

    def _rebuild(self):
        import json

        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("New model (train from scratch)", self.NEW)
        self._info = {}
        for run in self._runs():
            try:
                with open(run.file("config.json")) as f:
                    cfg = json.load(f)
            except (OSError, ValueError):
                continue
            try:
                with open(run.file("train_episodes.jsonl")) as f:
                    episodes = sum(1 for line in f if line.strip())
            except OSError:
                episodes = 0
            # Selecting a model loads its settings, so only what cannot be
            # fixed that way blocks it (e.g. an older simulator).
            from ctc_app.core.config import RunConfig
            from ctc_app.core.compat import check_trained_config

            own = RunConfig.from_dict(cfg)
            if self.config_provider is not None:
                own.data = self.config_provider().data
            errors, _ = check_trained_config(cfg, own)
            status, reasons = ("error", errors) if errors else ("ok", [])
            if self._value == run.model_path:
                status, reasons = self._status_of(cfg)  # the selection: against the current settings
            mark = {"ok": "✔", "warn": "⚠", "error": "✖"}[status]
            self.combo.addItem("%s Continue %s (%s episodes)" % (mark, run.name, "{:,}".format(episodes)), run.model_path)
            self._info[run.model_path] = (status, reasons)
        if self._value and self.combo.findData(self._value) < 0:
            self.combo.addItem("Continue %s" % self._value, self._value)
        self.combo.setCurrentIndex(max(0, self.combo.findData(self._value)))
        self.combo.blockSignals(False)
        self._update_status()

    def _show_popup(self):
        self._rebuild()
        QComboBox.showPopup(self.combo)

    def _selected(self, index):
        self._value = self.combo.itemData(index) or self.NEW
        self._update_status()
        self.changed.emit()

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Model to continue from", "runs", "Model (*.zip)")
        if path:
            self.set_value(path)
            self.changed.emit()

    def refresh_status(self):
        """Re-checks the selected model against changed settings."""
        if self._value in self._info:
            import json, os

            with open(os.path.join(os.path.dirname(self._value), "config.json")) as f:
                self._info[self._value] = self._status_of(json.load(f))
        self._update_status()

    def _update_status(self):
        if not self._value:
            self.status.setText("<small>A new model is trained from scratch with the current settings.</small>")
            return
        status, reasons = self._info.get(self._value, ("warn", ["Settings it was trained with are unknown."]))
        color = {"ok": "#009E73", "warn": "#E69F00", "error": "#D55E00"}[status]
        text = {"ok": "Fits the current settings.", "warn": "Trained with different settings:",
                "error": "Does not fit the current settings:"}[status]
        self.status.setText("<small><span style='color:%s'>%s</span> %s</small>"
                            % (color, text, " ".join(reasons)))


class SettingsPanel(QWidget):
    changed = Signal()
    presetLoaded = Signal(object)  # RunConfig, including its data selection

    def __init__(self, parent=None):
        super().__init__(parent)
        self._editors = {}  # (group, field) -> (widget, field)
        self._loading_values = False
        self.algorithm_defaults_applied = None

        self.name = QLineEdit()
        self.name.setToolTip("Name of the run, used in the run folder name.")
        self.name.textChanged.connect(self.changed)

        content = QWidget()
        form_layout = QVBoxLayout(content)
        name_box = QFormLayout()
        name_box.addRow("Run name", self.name)
        form_layout.addLayout(name_box)
        for group, title, cls in GROUPS:
            box = QGroupBox(title)
            form = QFormLayout(box)
            for f in fields(cls):
                widget = self._editor(f)
                help_text = f.metadata.get("help", "")
                widget.setToolTip(help_text)
                label = QLabel(LABELS.get(f.name, f.name))
                label.setToolTip(help_text)
                form.addRow(label, widget)
                self._editors[(group, f.name)] = (widget, f)
            form_layout.addWidget(box)
        form_layout.addStretch(1)
        self._editors[("train", "algorithm")][0].currentTextChanged.connect(self._algorithm_chosen)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        self.problems = QLabel()
        self.problems.setWordWrap(True)

        save = QPushButton("Save preset…")
        save.clicked.connect(self._save_preset)
        load = QPushButton("Load preset…")
        load.clicked.connect(self._load_preset)
        reset = QPushButton("Defaults")
        reset.clicked.connect(lambda: self.set_config(RunConfig()))
        buttons = QHBoxLayout()
        buttons.addWidget(save)
        buttons.addWidget(load)
        buttons.addWidget(reset)
        tuned = QPushButton("Algorithm defaults")
        tuned.setToolTip("Apply the tuned training settings (learning rate, target update, …) for the selected "
                         "learning algorithm; other settings stay as they are.")
        tuned.clicked.connect(lambda: self._algorithm_chosen(self._editors[("train", "algorithm")][0].currentText()))
        buttons.addWidget(tuned)

        layout = QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.problems)
        layout.addLayout(buttons)
        # Set by the main window: fills a DataConfig with the file selection.
        self.data_provider = None

    def _editor(self, f):
        meta = f.metadata
        if "choices" in meta:
            w = QComboBox()
            w.addItems(meta["choices"])
            w.currentIndexChanged.connect(self.changed)
        elif f.type is bool or f.type == "bool":
            w = QCheckBox()
            w.toggled.connect(self.changed)
        elif f.type is int or f.type == "int":
            w = QSpinBox()
            w.setRange(int(meta.get("min", -10**9)), int(meta.get("max", 10**9)))
            w.setSingleStep(int(meta.get("step", 1)))
            w.setGroupSeparatorShown(True)
            w.valueChanged.connect(self.changed)
        elif f.type is float or f.type == "float":
            w = QDoubleSpinBox()
            w.setDecimals(int(meta.get("decimals", 3)))
            w.setRange(float(meta.get("min", -1e12)), float(meta.get("max", 1e12)))
            w.setSingleStep(float(meta.get("step", 0.1)))
            w.valueChanged.connect(self.changed)
        elif f.name == "init_model":
            w = _ModelChoice()
            w.changed.connect(self.changed)
            w.changed.connect(lambda w=w: self._model_selected(w.value()))
        elif f.type is list or f.type == "list":
            w = QLineEdit()
            w.setPlaceholderText("comma separated, e.g. 0, 5, 10")
            w.textChanged.connect(self.changed)
        else:
            w = QLineEdit()
            w.textChanged.connect(self.changed)
        return w

    # Config binding -------------------------------------------------------

    def _algorithm_chosen(self, name):
        """Choosing an algorithm for a new model fills in its defaults."""
        from ctc_app.core.config import ALGORITHM_DEFAULTS

        if self._loading_values or not self._editors[("train", "algorithm")][0].isEnabled():
            return
        defaults = ALGORITHM_DEFAULTS.get(name, {})
        cfg = RunConfig()
        for key, value in defaults.items():
            setattr(cfg.train, key, value)
        self._set_values(cfg, groups=("train",), only=set(defaults))
        self.algorithm_defaults_applied = (name, defaults)
        self.changed.emit()

    def _model_selected(self, path):
        """A saved model brings its settings: the environment and training
        settings of its run are loaded, and those that define the model are
        locked. "New model" unlocks them and keeps the current values."""
        import json
        import os

        if path:
            run_config = os.path.join(os.path.dirname(path), "config.json")
            if os.path.exists(run_config):
                with open(run_config) as f:
                    trained = RunConfig.from_dict(json.load(f))
                self._set_values(trained, groups=("env", "train"), skip={("train", "init_model")})
        self._lock(bool(path))
        self.changed.emit()

    def _lock(self, locked):
        for key in FIXED_BY_MODEL:
            w, f = self._editors[key]
            w.setEnabled(not locked)
            help_text = f.metadata.get("help", "")
            w.setToolTip(("Fixed by the selected model (choose \"New model\" to change it).\n\n" if locked else "") + help_text)

    def _set_values(self, cfg, groups=None, skip=(), only=None):
        self._loading_values = True
        try:
            self._set_values_now(cfg, groups, skip, only)
        finally:
            self._loading_values = False

    def _set_values_now(self, cfg, groups, skip, only):
        for (group, name), (w, f) in self._editors.items():
            if (groups and group not in groups) or (group, name) in skip or (only is not None and name not in only):
                continue
            value = getattr(getattr(cfg, group), name)
            w.blockSignals(True)
            if isinstance(w, QComboBox):
                w.setCurrentText(str(value))
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(value))
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.setValue(value)
            elif isinstance(w, _ModelChoice):
                w.set_value(value)
            elif isinstance(value, list):
                w.setText(", ".join(str(v) for v in value))
            else:
                w.setText(str(value))
            w.blockSignals(False)

    def set_config(self, cfg):
        self._set_values(cfg)
        self._lock(bool(cfg.train.init_model))
        self.name.blockSignals(True)
        self.name.setText(cfg.name)
        self.name.blockSignals(False)
        self.changed.emit()

    def apply_to(self, cfg):
        """Writes the edited values into cfg. Returns a list of parse errors."""
        errors = []
        cfg.name = self.name.text().strip() or "run"
        for (group, name), (w, f) in self._editors.items():
            target = getattr(cfg, group)
            if isinstance(w, QComboBox):
                value = w.currentText()
            elif isinstance(w, QCheckBox):
                value = w.isChecked()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                value = w.value()
            elif isinstance(w, _ModelChoice):
                value = w.value()
            elif f.type is list or f.type == "list":
                try:
                    value = [int(x) for x in w.text().replace(";", ",").split(",") if x.strip()]
                except ValueError:
                    errors.append("%s: enter whole numbers separated by commas." % LABELS.get(name, name))
                    continue
            else:
                value = w.text()
            setattr(target, name, value)
        return errors

    def show_problems(self, errors, warnings):
        lines = ["<span style='color:#D55E00'>✖ %s</span>" % e for e in errors]
        lines += ["<span style='color:#E69F00'>⚠ %s</span>" % w for w in warnings]
        self.problems.setText("<br>".join(lines))
        self.problems.setVisible(bool(lines))

    # Presets --------------------------------------------------------------

    def _save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", "preset.json", "JSON (*.json)")
        if path:
            cfg = RunConfig()
            self.apply_to(cfg)
            if self.data_provider is not None:
                self.data_provider(cfg.data)
            cfg.save(path)

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", "", "JSON (*.json)")
        if path:
            with open(path) as f:
                cfg = RunConfig.from_dict(json.load(f))
            self.set_config(cfg)
            self.presetLoaded.emit(cfg)
