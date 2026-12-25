"""The editors of the run settings, generated from the config dataclasses.

Every field of EnvConfig, TrainConfig and EvalConfig gets an editor chosen by
its type, with the field's help text as tooltip. The editors are created once
and laid out by the pipeline cards (see pipeline.py) with section(). The model
a run continues (train.init_model) is chosen in the Model card, not here.
"""

from dataclasses import fields

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QSpinBox,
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
    ("env", EnvConfig),
    ("train", TrainConfig),
    ("eval", EvalConfig),
]

# Chosen in the Model card, not by a generic editor.
NOT_EDITED = {("train", "init_model")}


class Settings(QObject):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._editors = {}  # (group, field) -> (widget, field)
        self._labels = {}
        self._loading_values = False
        self.algorithm_defaults_applied = None

        self.name = QLineEdit()
        self.name.setToolTip("Name of the run, used in the run folder name.")
        self.name.textChanged.connect(self.changed)

        for group, cls in GROUPS:
            for f in fields(cls):
                if (group, f.name) in NOT_EDITED:
                    continue
                widget = self._editor(f)
                help_text = f.metadata.get("help", "")
                widget.setToolTip(help_text)
                label = QLabel(LABELS.get(f.name, f.name))
                label.setToolTip(help_text)
                self._editors[(group, f.name)] = (widget, f)
                self._labels[(group, f.name)] = label
        self._editors[("train", "algorithm")][0].currentTextChanged.connect(self._algorithm_chosen)

    def section(self, title, keys):
        """A group box with the editors of keys ((group, field) pairs), in order."""
        box = QGroupBox(title) if title else QGroupBox()
        form = QFormLayout(box)
        for key in keys:
            form.addRow(self._labels[key], self._editors[key][0])
        return box

    def editor(self, group, name):
        return self._editors[(group, name)][0]

    @staticmethod
    def all_keys():
        return [(g, f.name) for g, cls in GROUPS for f in fields(cls) if (g, f.name) not in NOT_EDITED]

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
        elif f.type is list or f.type == "list":
            w = QLineEdit()
            w.setPlaceholderText("comma separated, e.g. 0, 5, 10")
            w.textChanged.connect(self.changed)
        else:
            w = QLineEdit()
            w.textChanged.connect(self.changed)
        return w

    # Algorithm and model --------------------------------------------------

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

    def apply_algorithm_defaults(self):
        self._algorithm_chosen(self._editors[("train", "algorithm")][0].currentText())

    def load_model_settings(self, path):
        """A saved model brings its settings: the environment and training
        settings of its run are loaded (and should be locked, see lock())."""
        import json
        import os

        run_config = os.path.join(os.path.dirname(path), "config.json")
        if os.path.exists(run_config):
            with open(run_config) as f:
                trained = RunConfig.from_dict(json.load(f))
            self._set_values(trained, groups=("env", "train"))
            self.changed.emit()

    def lock(self, locked):
        """Locks the settings that define the selected model."""
        for key in FIXED_BY_MODEL:
            w, f = self._editors[key]
            w.setEnabled(not locked)
            help_text = f.metadata.get("help", "")
            w.setToolTip(("Fixed by the selected model (choose \"Configure new\" to change it).\n\n" if locked else "")
                         + help_text)

    # Config binding -------------------------------------------------------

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
            elif isinstance(value, list):
                w.setText(", ".join(str(v) for v in value))
            else:
                w.setText(str(value))
            w.blockSignals(False)

    def set_config(self, cfg):
        self._set_values(cfg)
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
