"""Main."""
import sys
import traceback
import platform

from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QIcon
from sprite_style_diagnostics.gui.main_window import MainWindow

def handle_exception(exc_type, exc_value, exc_traceback):
    """Handle exception."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    print("Unhandled exception:", exc_value)
    traceback.print_exception(exc_type, exc_value, exc_traceback)

sys.excepthook = handle_exception

def main():
    """Main."""
    app = QApplication(sys.argv)

    if platform.system() == "Darwin":
        app.setWindowIcon(QIcon("app_icon.png"))

    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
