"""
gui/main_window.py
==================
EngineGUI: the main PyQt6 application window.

Layout
------
┌─────────────────────────────────────────────────────────────────────────┐
│  Toolbar: Start/Stop · Reset · About                                    │
├──────────────┬────────────────────────┬──────────────────┬──────────────┤
│  Controls    │  Piston Animation      │  P-V Diagram     │  Learning    │
│  (sliders)   │  (AnimationCanvas)     │  (PVDiagram)     │  Mode        │
│              │                        │                  │  (sidebar)   │
├──────────────┴────────────────────────┴──────────────────┴──────────────┤
│  Instantaneous Readout         │  Performance Panel                     │
└─────────────────────────────────────────────────────────────────────────┘

The GUI receives simulation data via a Qt signal (thread-safe) fired from
the SimulationEngine background thread.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout,
    QLabel, QSlider, QSpinBox, QDoubleSpinBox, QPushButton, QGroupBox,
    QStatusBar, QSplitter, QFrame, QMessageBox, QSizePolicy,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QPalette, QColor, QFont

from engine import EngineConfig, SimulationEngine
from .widgets import (
    PVDiagramCanvas, AnimationCanvas, FormulaSidebar,
    PerformancePanel, InstantReadout,
)

# ── Signal bridge (Qt signals must come from QObject) ─────────────────────────

class _SignalBridge(QObject):
    """Relay simulation callbacks (from worker thread) into Qt signals."""
    state_updated = pyqtSignal(dict)


# ── Dark theme stylesheet ──────────────────────────────────────────────────────

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
}
QGroupBox {
    border: 1px solid #44475a;
    border-radius: 4px;
    margin-top: 8px;
    font-size: 10px;
    color: #7c6af5;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QSlider::groove:horizontal {
    background: #44475a;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #7c6af5;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #7c6af5;
    border-radius: 3px;
}
QPushButton {
    background-color: #44475a;
    color: #cdd6f4;
    border: 1px solid #6272a4;
    border-radius: 4px;
    padding: 5px 12px;
    font-size: 10px;
}
QPushButton:hover { background-color: #6272a4; }
QPushButton:pressed { background-color: #7c6af5; }
QPushButton#btn_start { background-color: #285240; border-color: #50fa7b; color: #50fa7b; }
QPushButton#btn_start:hover { background-color: #50fa7b; color: #1e1e2e; }
QPushButton#btn_stop  { background-color: #4d1f1f; border-color: #ff5555; color: #ff5555; }
QPushButton#btn_stop:hover  { background-color: #ff5555; color: #1e1e2e; }
QDoubleSpinBox, QSpinBox {
    background-color: #2a2a3e;
    color: #cdd6f4;
    border: 1px solid #44475a;
    border-radius: 3px;
    padding: 2px 4px;
    font-size: 10px;
}
QLabel { font-size: 9px; }
QStatusBar { font-size: 9px; color: #6c7086; }
QSplitter::handle { background: #44475a; }
"""


class EngineGUI(QMainWindow):
    """
    Main application window for the ICE Physics Emulator.

    Responsibilities:
    * Build the complete UI layout
    * Instantiate SimulationEngine with default EngineConfig
    * Route simulation callbacks (via Qt signal) to widget updates
    * Handle all user-control interactions (sliders, spin boxes, buttons)

    The simulation runs in a background daemon thread.  All GUI updates
    happen on the main thread via PyQt6 signals, ensuring thread safety.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ICE Physics Emulator  —  Otto Cycle Simulator")
        self.setMinimumSize(1280, 760)
        self.setStyleSheet(DARK_STYLE)

        # ── Signal bridge ──────────────────────────────────────────────────
        self._bridge = _SignalBridge()
        self._bridge.state_updated.connect(self._on_state_update)

        # ── Simulation engine ──────────────────────────────────────────────
        self._sim = SimulationEngine(EngineConfig())

        # ── Build UI ───────────────────────────────────────────────────────
        self._build_ui()

        # ── Status bar ─────────────────────────────────────────────────────
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage(
            "Ready.  Press Start to begin simulation.  "
            "Adjust sliders to change engine parameters in real-time."
        )

        # ── Start simulation (paused state; timer will drive UI updates) ───
        self._running = False
        self._sim.add_callback(self._sim_callback)
        # Draw initial static state
        self._refresh_static()

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Toolbar row
        toolbar = self._build_toolbar()
        root.addLayout(toolbar)

        # Main content splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        splitter.addWidget(self._build_controls_panel())
        splitter.addWidget(self._build_animation_panel())
        splitter.addWidget(self._build_pv_panel())
        splitter.addWidget(self._build_sidebar())

        splitter.setSizes([220, 260, 460, 280])
        root.addWidget(splitter, stretch=1)

        # Bottom readout row
        bottom = QHBoxLayout()
        bottom.addWidget(self._build_instant_readout(), stretch=1)
        bottom.addWidget(self._build_performance_panel(), stretch=1)
        root.addLayout(bottom)

    def _build_toolbar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(8)

        title_lbl = QLabel("⚙  ICE Physics Emulator")
        title_lbl.setStyleSheet(
            "color: #7c6af5; font-size: 14px; font-weight: bold;"
        )
        bar.addWidget(title_lbl)
        bar.addStretch()

        self._btn_start = QPushButton("▶  Start")
        self._btn_start.setObjectName("btn_start")
        self._btn_start.clicked.connect(self._on_start)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setObjectName("btn_stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop)

        btn_reset = QPushButton("↺  Reset")
        btn_reset.clicked.connect(self._on_reset)

        btn_about = QPushButton("?  About")
        btn_about.clicked.connect(self._on_about)

        for btn in (self._btn_start, self._btn_stop, btn_reset, btn_about):
            bar.addWidget(btn)

        return bar

    def _build_controls_panel(self) -> QWidget:
        container = QWidget()
        container.setMinimumWidth(210)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # ── Geometry group ─────────────────────────────────────────────────
        geo_box = QGroupBox("Engine Geometry")
        geo_layout = QGridLayout(geo_box)
        geo_layout.setSpacing(4)

        def spinbox_mm(lo, hi, val, decimals=1):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setValue(val)
            sb.setDecimals(decimals)
            sb.setSuffix(" mm")
            return sb

        cfg = self._sim.config
        self._sb_bore   = spinbox_mm(40, 150, cfg.bore * 1000)
        self._sb_stroke = spinbox_mm(30, 130, cfg.stroke * 1000)
        self._sb_rod    = spinbox_mm(60, 250, cfg.rod_length * 1000)

        self._sp_cylinders = QSpinBox()
        self._sp_cylinders.setRange(1, 16)
        self._sp_cylinders.setValue(cfg.n_cylinders)

        for row, (label, widget) in enumerate([
            ("Bore",        self._sb_bore),
            ("Stroke",      self._sb_stroke),
            ("Rod Length",  self._sb_rod),
            ("Cylinders",   self._sp_cylinders),
        ]):
            geo_layout.addWidget(QLabel(label), row, 0)
            geo_layout.addWidget(widget, row, 1)

        layout.addWidget(geo_box)

        # ── RPM slider ─────────────────────────────────────────────────────
        rpm_box = QGroupBox("Engine Speed")
        rpm_layout = QVBoxLayout(rpm_box)
        self._rpm_label = QLabel(f"RPM: {int(cfg.rpm):,}")
        self._rpm_label.setStyleSheet("color: #f1fa8c; font-size: 11px; font-weight: bold;")
        rpm_layout.addWidget(self._rpm_label)
        self._rpm_slider = QSlider(Qt.Orientation.Horizontal)
        self._rpm_slider.setRange(500, 8000)
        self._rpm_slider.setValue(int(cfg.rpm))
        self._rpm_slider.setTickInterval(500)
        self._rpm_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        rpm_layout.addWidget(self._rpm_slider)
        layout.addWidget(rpm_box)

        # ── Compression Ratio slider ───────────────────────────────────────
        cr_box = QGroupBox("Compression Ratio")
        cr_layout = QVBoxLayout(cr_box)
        self._cr_label = QLabel(f"CR: {cfg.compression_ratio:.1f}:1")
        self._cr_label.setStyleSheet("color: #ffb86c; font-size: 11px; font-weight: bold;")
        cr_layout.addWidget(self._cr_label)
        self._cr_slider = QSlider(Qt.Orientation.Horizontal)
        self._cr_slider.setRange(60, 160)   # 6.0 – 16.0 (×10)
        self._cr_slider.setValue(int(cfg.compression_ratio * 10))
        cr_layout.addWidget(self._cr_slider)
        layout.addWidget(cr_box)

        # ── Heat input slider ──────────────────────────────────────────────
        heat_box = QGroupBox("Heat Input per Cycle")
        heat_layout = QVBoxLayout(heat_box)
        self._heat_label = QLabel(f"Q_in: {cfg.q_in:.0f} J")
        self._heat_label.setStyleSheet("color: #ff79c6; font-size: 11px; font-weight: bold;")
        heat_layout.addWidget(self._heat_label)
        self._heat_slider = QSlider(Qt.Orientation.Horizontal)
        self._heat_slider.setRange(100, 2000)
        self._heat_slider.setValue(int(cfg.q_in))
        heat_layout.addWidget(self._heat_slider)
        layout.addWidget(heat_box)

        layout.addStretch()

        # ── Apply button ───────────────────────────────────────────────────
        btn_apply = QPushButton("↺  Apply Geometry Changes")
        btn_apply.clicked.connect(self._apply_geometry)
        layout.addWidget(btn_apply)

        # ── Connect live sliders ───────────────────────────────────────────
        self._rpm_slider.valueChanged.connect(self._on_rpm_changed)
        self._cr_slider.valueChanged.connect(self._on_cr_changed)
        self._heat_slider.valueChanged.connect(self._on_heat_changed)

        return container

    def _build_animation_panel(self) -> QWidget:
        container = QGroupBox("Piston Animation")
        layout = QVBoxLayout(container)
        self._animation_canvas = AnimationCanvas()
        layout.addWidget(self._animation_canvas)
        return container

    def _build_pv_panel(self) -> QWidget:
        container = QGroupBox("P–V Diagram")
        layout = QVBoxLayout(container)
        self._pv_canvas = PVDiagramCanvas()
        layout.addWidget(self._pv_canvas)
        return container

    def _build_sidebar(self) -> QWidget:
        container = QGroupBox("Learning Mode")
        layout = QVBoxLayout(container)
        self._formula_sidebar = FormulaSidebar()
        layout.addWidget(self._formula_sidebar)
        return container

    def _build_instant_readout(self) -> QWidget:
        container = QGroupBox("Instantaneous Values")
        layout = QVBoxLayout(container)
        self._instant_readout = InstantReadout()
        layout.addWidget(self._instant_readout)
        return container

    def _build_performance_panel(self) -> QWidget:
        container = QGroupBox("Performance Summary")
        layout = QVBoxLayout(container)
        self._perf_panel = PerformancePanel()
        layout.addWidget(self._perf_panel)
        return container

    # ── Simulation callbacks ───────────────────────────────────────────────────

    def _sim_callback(self, state: dict) -> None:
        """Called from SimulationEngine worker thread; relay via signal."""
        self._bridge.state_updated.emit(state)

    def _on_state_update(self, state: dict) -> None:
        """Receive state on the Qt main thread and update all widgets."""
        self._animation_canvas.update_state(state)
        self._pv_canvas.update_diagram(state)
        self._formula_sidebar.update_stroke(state["stroke_name"])
        self._instant_readout.update_state(state)
        self._perf_panel.update_performance(state["performance"])

        # Update status bar with displacement
        perf = state["performance"]
        self._status.showMessage(
            f"  {perf['displacement_liters']:.2f} L  |  "
            f"{perf['torque_nm']:.1f} N·m  |  "
            f"{perf['power_hp']:.1f} hp  |  "
            f"η = {perf['thermal_efficiency_pct']:.1f}%  |  "
            f"BMEP = {perf['bmep_kpa']:.0f} kPa  |  "
            f"Stroke: {state['stroke_name']}"
        )

    def _refresh_static(self) -> None:
        """Draw the initial (non-animated) state of all widgets."""
        state = self._sim.get_state()
        self._animation_canvas.update_state(state)
        self._pv_canvas.update_diagram(state)
        self._formula_sidebar.update_stroke("Intake")
        self._instant_readout.update_state(state)
        self._perf_panel.update_performance(state["performance"])

    # ── Control event handlers ─────────────────────────────────────────────────

    def _on_start(self) -> None:
        if not self._running:
            self._sim.start()
            self._running = True
            self._btn_start.setEnabled(False)
            self._btn_stop.setEnabled(True)
            self._status.showMessage("Simulation running…")

    def _on_stop(self) -> None:
        self._sim.stop()
        self._running = False
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._status.showMessage("Simulation stopped.")

    def _on_reset(self) -> None:
        self._on_stop()
        self._sim = SimulationEngine(EngineConfig())
        self._sim.add_callback(self._sim_callback)
        # Reset all UI controls to defaults
        cfg = self._sim.config
        self._sb_bore.setValue(cfg.bore * 1000)
        self._sb_stroke.setValue(cfg.stroke * 1000)
        self._sb_rod.setValue(cfg.rod_length * 1000)
        self._sp_cylinders.setValue(cfg.n_cylinders)
        self._rpm_slider.setValue(int(cfg.rpm))
        self._cr_slider.setValue(int(cfg.compression_ratio * 10))
        self._heat_slider.setValue(int(cfg.q_in))
        self._refresh_static()
        self._status.showMessage("Reset to default engine configuration (1.6 L inline-4).")

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About ICE Physics Emulator",
            "<h3>Internal Combustion Engine Physics Emulator</h3>"
            "<p>A mathematically grounded simulator of the four-stroke Otto cycle.</p>"
            "<p><b>Physics model:</b></p>"
            "<ul>"
            "<li>Slider-crank kinematics: x(θ) = r·cosθ + √(l²−r²sin²θ)</li>"
            "<li>Adiabatic compression/expansion: PV^γ = const</li>"
            "<li>Ideal Gas Law: PV = mR<sub>s</sub>T</li>"
            "<li>Otto thermal efficiency: η = 1 − CR^(1−γ)</li>"
            "<li>BMEP → Torque → Power chain</li>"
            "</ul>"
            "<p><b>Stack:</b> Python · PyQt6 · Matplotlib · NumPy</p>",
        )

    def _on_rpm_changed(self, value: int) -> None:
        self._rpm_label.setText(f"RPM: {value:,}")
        self._sim.update_config(rpm=float(value))

    def _on_cr_changed(self, value: int) -> None:
        cr = value / 10.0
        self._cr_label.setText(f"CR: {cr:.1f}:1")
        self._sim.update_config(compression_ratio=cr)

    def _on_heat_changed(self, value: int) -> None:
        self._heat_label.setText(f"Q_in: {value} J")
        self._sim.update_config(q_in=float(value))

    def _apply_geometry(self) -> None:
        """Read spin boxes and apply geometry changes."""
        bore_m   = self._sb_bore.value() / 1000.0
        stroke_m = self._sb_stroke.value() / 1000.0
        rod_m    = self._sb_rod.value() / 1000.0
        n_cyl    = self._sp_cylinders.value()

        # Validate: rod length must be longer than crank radius
        if rod_m <= stroke_m / 2.0:
            QMessageBox.warning(
                self, "Invalid Geometry",
                "Connecting rod length must be greater than crank radius (stroke/2).\n"
                f"Current stroke = {stroke_m*1000:.1f} mm  →  "
                f"crank radius = {stroke_m*500:.1f} mm\n"
                f"Rod length must be > {stroke_m*500:.1f} mm"
            )
            return

        self._sim.update_config(
            bore=bore_m,
            stroke=stroke_m,
            rod_length=rod_m,
            n_cylinders=n_cyl,
        )
        self._refresh_static()
        disp_l = self._sim.config.total_displacement_liters
        self._status.showMessage(
            f"Geometry updated.  "
            f"New displacement: {disp_l:.3f} L  "
            f"(bore={bore_m*1000:.1f} mm, stroke={stroke_m*1000:.1f} mm, "
            f"{n_cyl} cyl)"
        )

    # ── Window close ──────────────────────────────────────────────────────────

    def closeEvent(self, event) -> None:  # noqa: N802
        self._sim.stop()
        event.accept()
