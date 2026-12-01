"""Shared UI helpers: strategy colours, number formatting, plot setup."""

import math
import os

import pyqtgraph as pg
from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QLabel

from ctc_app.core.episodes import AGENT, MARKET_NOW, RANDOM

# Okabe-Ito palette (colour blind safe). The agent gets the most salient one.
_PALETTE = ["#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#F0E442"]
_FIXED = {AGENT: "#D55E00", MARKET_NOW: "#7F7F7F", RANDOM: "#E69F00"}
_assigned = {}


def app_settings():
    """The app's persistent settings. CTC_APP_SETTINGS=<file.ini> redirects
    them, e.g. so that automated UI tests never touch the user's settings."""
    path = os.environ.get("CTC_APP_SETTINGS")
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings("ctc-executioner", "app")


def strategy_color(name):
    if name in _FIXED:
        return _FIXED[name]
    if name not in _assigned:
        used = set(_assigned.values()) | set(_FIXED.values())
        free = [c for c in _PALETTE if c not in used] or _PALETTE
        _assigned[name] = free[0]
    return _assigned[name]


def fmt(value, digits=2, signed=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return ("%+.*f" if signed else "%.*f") % (digits, value)


def fmt_ci(mean, ci, digits=2, signed=True):
    if ci is None or (isinstance(ci, float) and math.isnan(ci)):
        return fmt(mean, digits, signed)
    return "%s ± %s" % (fmt(mean, digits, signed), fmt(ci, digits))


def fmt_pct(value, digits=0):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return "%.*f%%" % (digits, 100 * value)


def is_dark():
    return QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128


def text_color():
    return QApplication.palette().color(QPalette.ColorRole.WindowText)


def muted_color():
    c = QColor(text_color())
    c.setAlpha(150)
    return c


def setup_pyqtgraph():
    pal = QApplication.palette()
    pg.setConfigOptions(
        antialias=True,
        background=pal.color(QPalette.ColorRole.Base),
        foreground=pal.color(QPalette.ColorRole.WindowText),
    )


def style_plot(plot, title=None, left=None, bottom=None, legend=True):
    """Consistent look: light grid, labelled axes, title in the text colour."""
    if title:
        plot.setTitle(title, color=text_color().name(), size="10pt")
    if left:
        plot.setLabel("left", left)
    if bottom:
        plot.setLabel("bottom", bottom)
    plot.showGrid(x=True, y=True, alpha=0.15)
    for name in ("left", "bottom", "right"):
        plot.getAxis(name).enableAutoSIPrefix(False)
    if legend:
        background = QColor(QApplication.palette().color(QPalette.ColorRole.Base))
        background.setAlpha(210)
        plot.addLegend(offset=(10, 10), labelTextColor=text_color().name(), brush=pg.mkBrush(background))
    return plot


def short_name(name):
    """Strategy name for tight spaces such as axis ticks, e.g. "10 bps
    passive", "at bid", "Market now"."""
    import re

    fixed = {"Market order now": "Market now", "Random levels": "Random", "Agent (DQN)": "Agent"}
    if name in fixed:
        return fixed[name]
    m = re.match(r"(?:Buy|Sell) (\S+(?: bps)?) (?:above|below) \w+, then market \((passive|aggressive)\)", name)
    if m:
        return "%s %s" % (m.group(1), "passive" if m.group(2) == "passive" else "aggr.")
    m = re.match(r"(?:Buy|Sell) at the (\w+), then market", name)
    if m:
        return "at " + m.group(1)
    return name.replace(", then market", "").replace("Limit at ", "")


def zero_line(plot):
    line = pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(muted_color(), width=1, style=pg.QtCore.Qt.PenStyle.DashLine))
    plot.addItem(line, ignoreBounds=True)
    return line


def note(text):
    """A wrapped, muted explanatory label."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(pg.QtCore.Qt.TextFormat.RichText)
    label.setStyleSheet("color: palette(placeholder-text);")
    return label
