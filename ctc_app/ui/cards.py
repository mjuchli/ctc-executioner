"""Building blocks of the Run page's pipeline: cards that collapse to a one-line
summary (only one open at a time), and a collapsible "advanced" section."""

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class ElidedLabel(QLabel):
    """A muted single line that is cut with "…" instead of widening its parent."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text):
        self._full = text
        self.setToolTip(text)
        self.update()

    def text(self):
        return self._full

    def minimumSizeHint(self):
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().placeholderText().color())
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, self.width()))


class _Header(QFrame):
    clicked = Signal()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class Card(QFrame):
    """A pipeline step: number, title, a one-line summary and a body that is
    shown while the card is open. Optional cards have an on/off checkbox."""

    headerClicked = Signal(object)
    enabledChanged = Signal(bool)

    def __init__(self, number, title, optional=False, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.optional = optional
        self.chevron = QLabel("▸")
        self.title = QLabel("<b>%s  %s</b>" % (number, title))
        self.summary = ElidedLabel()
        self.header = _Header()
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.clicked.connect(lambda: self.headerClicked.emit(self))
        row = QHBoxLayout(self.header)
        row.setContentsMargins(8, 6, 8, 6)
        row.addWidget(self.chevron)
        row.addWidget(self.title)
        row.addWidget(self.summary, 1)
        self.check = None
        if optional:
            self.check = QCheckBox()
            self.check.setChecked(True)
            self.check.toggled.connect(self._toggled)
            row.addWidget(self.check)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 2, 10, 10)
        self.body.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.body)

    def _toggled(self, on):
        self.body.setEnabled(on)
        self.enabledChanged.emit(on)

    def is_enabled(self):
        return self.check is None or self.check.isChecked()

    def set_enabled(self, on, locked=False, tip=""):
        """Switches an optional card; locked: the user cannot change it."""
        if self.check is None:
            return
        self.check.blockSignals(True)
        self.check.setChecked(on)
        self.check.blockSignals(False)
        self.check.setEnabled(not locked)
        self.check.setToolTip(tip)
        self.body.setEnabled(on)

    def set_summary(self, text):
        self.summary.setText(text)

    def set_expanded(self, open_):
        self.body.setVisible(open_)
        self.chevron.setText("▾" if open_ else "▸")

    def is_expanded(self):
        return not self.body.isHidden()


class CardStack(QScrollArea):
    """Cards one below the other; opening one closes the others."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        self.layout_ = QVBoxLayout(content)
        self.layout_.setContentsMargins(0, 0, 4, 0)
        self.layout_.addStretch(1)
        self.setWidget(content)
        self.cards = []

    def add(self, card):
        self.layout_.insertWidget(len(self.cards), card)
        self.cards.append(card)
        card.headerClicked.connect(self._clicked)

    def _clicked(self, card):
        self.expand(None if card.is_expanded() else card)

    def expand(self, card):
        for c in self.cards:
            c.set_expanded(c is card)


class Disclosure(QWidget):
    """A section that is collapsed until its title is clicked (advanced settings)."""

    def __init__(self, title, content, parent=None):
        super().__init__(parent)
        self.button = QToolButton()
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setArrowType(Qt.ArrowType.RightArrow)
        self.button.setStyleSheet("QToolButton { border: none; }")
        self.button.toggled.connect(self._toggled)
        self.content = content
        self.content.setVisible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        layout.addWidget(self.content)

    def _toggled(self, open_):
        self.button.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)
        self.content.setVisible(open_)
