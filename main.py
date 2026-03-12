"""
main.py
=======
Entry point for the ICE Physics Emulator.

Mathematical approach (3-sentence summary)
------------------------------------------
The simulator maps crank angle to piston position using the exact
slider-crank equation x(θ) = r·cosθ + √(l²−r²sin²θ), from which
instantaneous cylinder volume is derived.  Each stroke is thermodynamically
modelled as either adiabatic (PV^γ = const) or isobaric (P = P_atm),
with the Ideal Gas Law (PV = mR_sT) linking pressure, volume and temperature.
Engine performance—BMEP, torque, and brake horsepower—is then calculated
from the Otto-cycle net work using the closed-form thermal efficiency
η = 1 − CR^(1−γ).

Usage
-----
    python main.py          # launch the GUI
    python -m pytest tests/ # run the unit-test suite
"""

import sys

def main() -> None:
    """Launch the PyQt6 application."""
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt
    from gui.main_window import EngineGUI

    app = QApplication(sys.argv)
    app.setApplicationName("ICE Physics Emulator")
    app.setOrganizationName("EngineEmulator")

    # Enable high-DPI rendering on Qt6 (enabled by default in Qt6, kept for clarity)
    app.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

    window = EngineGUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
