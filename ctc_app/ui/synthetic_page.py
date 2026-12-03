"""Data panel page for synthetic markets: presets with a known answer and
their parameters."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QSpinBox, QVBoxLayout, QWidget

from ctc_app.market.synthetic import PRESETS
from ctc_app.ui.common import note

CUSTOM = "Custom"


class SyntheticPage(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS) + [CUSTOM])
        self.preset.setToolTip("Markets where the best behaviour is known, to check whether the agent learns.")
        self.preset.currentTextChanged.connect(self._preset_chosen)
        self.expected = QLabel()
        self.expected.setWordWrap(True)
        self.expected.setTextFormat(Qt.TextFormat.RichText)

        def number(lo, hi, step, decimals, suffix, tip):
            w = QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(decimals)
            w.setSuffix(suffix)
            w.setToolTip(tip)
            w.valueChanged.connect(self._edited)
            return w

        self.trend = number(-100, 100, 1, 2, " bps / 100 s", "Steady price change (negative = falling).")
        self.amplitude = number(0, 500, 1, 2, " bps", "Size of the price wave (0 = no wave).")
        self.period = number(2, 100_000, 50, 0, " s", "Length of one wave cycle.")
        self.noise = number(0, 100, 0.5, 2, " bps / s", "Random noise added every second (standard deviation).")
        self.train_hours = number(0.25, 200, 0.5, 2, " h", "Hours of training data.")
        self.test_hours = number(0.25, 200, 0.5, 2, " h", "Hours of test data, right after the training data.")
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setToolTip("Seed of the random noise (same seed = same market).")
        self.seed.valueChanged.connect(self._edited)

        market = QGroupBox("Price path")
        form = QFormLayout(market)
        form.addRow("Trend", self.trend)
        form.addRow("Wave amplitude", self.amplitude)
        form.addRow("Wave period", self.period)
        form.addRow("Noise", self.noise)
        form.addRow("Seed", self.seed)
        periods = QGroupBox("Data")
        pform = QFormLayout(periods)
        pform.addRow("Training", self.train_hours)
        pform.addRow("Test", self.test_hours)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QFormLayout()
        row.addRow("Market", self.preset)
        layout.addLayout(row)
        layout.addWidget(self.expected)
        layout.addWidget(market)
        layout.addWidget(periods)
        layout.addStretch(1)
        layout.addWidget(note(
            "A generated book around $10,000 with 0.1 BTC on every $0.10 level and a one-tick spread. The mid price "
            "follows the trend, the wave and the noise. Use it to check the agent where the right answer is known "
            "before trusting it on real data. The test data continues the same price path after the training data."
        ))
        self._loading = False

    def _values(self):
        return (self.trend.value(), self.amplitude.value(), self.period.value(), self.noise.value())

    def _preset_chosen(self, name):
        if name in PRESETS and not self._loading:
            trend, amplitude, period, noise, _ = PRESETS[name]
            self._loading = True
            self.trend.setValue(trend)
            self.amplitude.setValue(amplitude)
            self.period.setValue(period)
            self.noise.setValue(noise)
            self._loading = False
        self._describe()
        self.changed.emit()

    def _edited(self):
        if self._loading:
            return
        match = next((n for n, p in PRESETS.items() if tuple(p[:4]) == self._values()), CUSTOM)
        self.preset.blockSignals(True)
        self.preset.setCurrentText(match)
        self.preset.blockSignals(False)
        self._describe()
        self.changed.emit()

    def _describe(self):
        name = self.preset.currentText()
        text = PRESETS[name][4] if name in PRESETS else "Custom parameters: compare the agent with the best fixed strategy."
        self.expected.setText("<i>Expected: %s</i>" % text)

    def set_config(self, d):
        self._loading = True
        self.trend.setValue(d.syn_trend)
        self.amplitude.setValue(d.syn_amplitude)
        self.period.setValue(d.syn_period)
        self.noise.setValue(d.syn_noise)
        self.train_hours.setValue(d.syn_train_hours)
        self.test_hours.setValue(d.syn_test_hours)
        self.seed.setValue(d.syn_seed)
        self._loading = False
        self._edited()

    def apply_to(self, d):
        d.syn_trend, d.syn_amplitude, d.syn_period, d.syn_noise = self._values()
        d.syn_train_hours, d.syn_test_hours = self.train_hours.value(), self.test_hours.value()
        d.syn_seed = self.seed.value()
