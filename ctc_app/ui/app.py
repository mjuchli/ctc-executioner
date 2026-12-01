"""Application entry point."""

import os
import sys

from PySide6.QtWidgets import QApplication

# Relative paths (data/events, runs/) are relative to the project root.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    os.chdir(PROJECT_ROOT)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    app = QApplication(sys.argv)
    app.setApplicationName("CTC Executioner")

    from ctc_app.ui.common import setup_pyqtgraph
    from ctc_app.ui.main_window import MainWindow

    setup_pyqtgraph()
    window = MainWindow()
    window.show()
    return app.exec()
