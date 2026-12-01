"""Settings panel, generated from the config dataclasses.

Every field of EnvConfig, TrainConfig and EvalConfig gets an editor chosen by
its type, with the field's help text as tooltip and inline description.
"""

import json
from dataclasses import fields

from PySide6.QtCore import Signal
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
    "level_min": "Lowest level (passive)",
    "level_max": "Highest level (aggressive)",
    "level_step": "Level step",
    "lookback": "Lookback (states)",
    "book_size": "Book levels",
    "fill_model": "Fill model",
    "reward": "Reward",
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
    "seed": "Seed",
    "init_model": "Continue from model",
    "limit_levels": "Fixed-level baselines",
    "include_random": "Random baseline",
}

GROUPS = [
    ("env", "Environment", EnvConfig),
    ("train", "Training", TrainConfig),
    ("eval", "Evaluation", EvalConfig),
]


class _ModelPicker(QWidget):
    def __init__(self):
        super().__init__()
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("new model")
        button = QPushButton("…")
        button.setFixedWidth(32)
        button.clicked.connect(self._pick)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit, 1)
        layout.addWidget(button)

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Model to continue from", "runs", "Model (*.zip)")
        if path:
            self.edit.setText(path)


class SettingsPanel(QWidget):
    changed = Signal()
    presetLoaded = Signal(object)  # RunConfig, including its data selection

    def __init__(self, parent=None):
        super().__init__(parent)
        self._editors = {}  # (group, field) -> (widget, field)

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
            w = _ModelPicker()
            w.edit.textChanged.connect(self.changed)
        elif f.type is list or f.type == "list":
            w = QLineEdit()
            w.setPlaceholderText("comma separated, e.g. 0, 5, 10")
            w.textChanged.connect(self.changed)
        else:
            w = QLineEdit()
            w.textChanged.connect(self.changed)
        return w

    # Config binding -------------------------------------------------------

    def set_config(self, cfg):
        for (group, name), (w, f) in self._editors.items():
            value = getattr(getattr(cfg, group), name)
            w.blockSignals(True)
            if isinstance(w, QComboBox):
                w.setCurrentText(str(value))
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(value))
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.setValue(value)
            elif isinstance(w, _ModelPicker):
                w.edit.setText(value)
            elif isinstance(value, list):
                w.setText(", ".join(str(v) for v in value))
            else:
                w.setText(str(value))
            w.blockSignals(False)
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
            elif isinstance(w, _ModelPicker):
                value = w.edit.text().strip()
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
