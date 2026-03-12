"""
gui/widgets.py
==============
Reusable PyQt6 widgets:

* ``PVDiagramCanvas``   – embedded Matplotlib figure for the P–V diagram
* ``AnimationCanvas``   – 2-D crank / piston animation drawn with QPainter
* ``FormulaSidebar``    – Learning Mode panel that shows the active formula
* ``GaugeWidget``       – simple analogue-style circular gauge
* ``PerformancePanel``  – readout of torque, power, BMEP, efficiency
"""

from __future__ import annotations
import math
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QSizePolicy,
    QScrollArea,
)
from PyQt6.QtCore import Qt, QRectF, QPointF
from PyQt6.QtGui import (
    QPainter, QPen, QBrush, QColor, QFont, QPainterPath, QLinearGradient,
)

# Matplotlib embedded in Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from engine.physics import EnginePhysics

# ── Colour palette ─────────────────────────────────────────────────────────────
C_BG       = QColor("#1e1e2e")
C_SURFACE  = QColor("#2a2a3e")
C_ACCENT   = QColor("#7c6af5")
C_BLUE     = QColor("#56b6d4")
C_GREEN    = QColor("#50fa7b")
C_ORANGE   = QColor("#ffb86c")
C_RED      = QColor("#ff5555")
C_TEXT     = QColor("#cdd6f4")
C_MUTED    = QColor("#6c7086")


# ── P-V Diagram ────────────────────────────────────────────────────────────────

class PVDiagramCanvas(FigureCanvas):
    """
    Matplotlib P–V diagram embedded in a Qt widget.

    Displays the full 4-stroke Otto cycle as a closed P-V loop with
    the four state points labelled.  The current crank position is shown
    as a moving dot on the curve.

    The diagram also annotates the *net work area* enclosed by the curve,
    which visually demonstrates why a higher compression ratio increases
    efficiency (the enclosed area grows).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        self._fig = Figure(figsize=(5, 4), facecolor="#1e1e2e")
        super().__init__(self._fig)
        self.setParent(parent)
        self._ax = self._fig.add_subplot(111)
        self._configure_axes()

        # Plot objects we'll update in-place
        self._curve_line = None
        self._dot = None
        self._state_scatter = None
        self._work_fill = None

        self._last_state: dict | None = None

    def _configure_axes(self) -> None:
        ax = self._ax
        ax.set_facecolor("#1e1e2e")
        ax.tick_params(colors="#cdd6f4", labelsize=8)
        ax.xaxis.label.set_color("#cdd6f4")
        ax.yaxis.label.set_color("#cdd6f4")
        ax.title.set_color("#cdd6f4")
        for spine in ax.spines.values():
            spine.set_edgecolor("#44475a")
        ax.set_xlabel("Volume (cc)", fontsize=9)
        ax.set_ylabel("Pressure (bar)", fontsize=9)
        ax.set_title("Pressure–Volume Diagram", fontsize=10, fontweight="bold")
        self._fig.tight_layout(pad=1.5)

    def update_diagram(self, state: dict) -> None:
        """Redraw the P–V diagram from the simulation state snapshot."""
        ax = self._ax
        ax.clear()
        self._configure_axes()

        vol = state["volume_array"]    # cc
        pres = state["pressure_array"] # bar

        # ── Draw each stroke in a different colour ─────────────────────────
        stroke_colors = {
            "Intake":      "#56b6d4",
            "Compression": "#ffb86c",
            "Power":       "#ff5555",
            "Exhaust":     "#8be9fd",
        }
        labels = state["stroke_labels"]
        for start, end, name in labels:
            color = stroke_colors.get(name, "#cdd6f4")
            ax.plot(vol[start:end+1], pres[start:end+1],
                    color=color, linewidth=1.8, label=name)

        # ── State points ───────────────────────────────────────────────────
        sp = state["state_points"]
        sx = [sp[k]["V"] * 1e6 for k in sorted(sp)]
        sy = [sp[k]["P"] / 1e5 for k in sorted(sp)]
        ax.scatter(sx, sy, color="#f1fa8c", zorder=5, s=40)
        for k in sorted(sp):
            ax.annotate(
                f"  {k}",
                (sp[k]["V"] * 1e6, sp[k]["P"] / 1e5),
                fontsize=7, color="#f1fa8c",
            )

        # ── Moving dot ─────────────────────────────────────────────────────
        ci = state["angle_idx"]
        ax.scatter([vol[ci]], [pres[ci]], color="#50fa7b", zorder=6, s=70,
                   marker="o", label="Current")

        ax.legend(
            fontsize=7, loc="upper right",
            facecolor="#2a2a3e", edgecolor="#44475a", labelcolor="#cdd6f4",
        )
        self._fig.tight_layout(pad=1.5)
        self.draw_idle()


# ── Crank / Piston Animation ───────────────────────────────────────────────────

class AnimationCanvas(QWidget):
    """
    2-D kinematic animation of the piston–connecting-rod–crankshaft system.

    Drawn with QPainter using the exact slider-crank geometry from
    EnginePhysics.  The animation renders:

    * Cylinder walls and head
    * Piston rectangle (moves up/down)
    * Connecting rod (line)
    * Crank circle and pin (rotates)
    * Crank centre crosshair
    * Stroke label overlay
    * Pressure indicator bar on the left
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(220, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._state: dict | None = None

    def update_state(self, state: dict) -> None:
        """Receive latest simulation state and schedule a repaint."""
        self._state = state
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw(painter)
        painter.end()

    def _draw(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        if self._state is None:
            p.setPen(QPen(C_MUTED))
            p.drawText(10, h // 2, "Waiting for simulation…")
            return

        state = self._state
        cfg = state["config"]

        # ── Layout constants (all in widget pixels) ────────────────────────
        cx = w // 2          # horizontal centre
        margin_top = 20
        margin_bottom = 30

        # Crank centre is placed in the lower third of the widget
        crank_y = int(h * 0.72)

        # Scale: map stroke to pixels.  Use 40% of widget height for stroke.
        scale = (h * 0.40) / cfg.stroke

        r_px = cfg.crank_radius * scale        # crank radius in pixels
        l_px = cfg.rod_length * scale          # rod length in pixels

        # Cylinder walls – width proportional to bore
        bore_px = max(40, int(cfg.bore * scale * 1.2))
        wall_x1 = cx - bore_px // 2
        wall_x2 = cx + bore_px // 2

        # TDC piston top y-coordinate
        # At TDC: piston pin at crank_y - (r_px + l_px)
        tdc_pin_y = crank_y - (r_px + l_px)
        piston_h = max(16, bore_px // 3)

        # ── Cylinder head ─────────────────────────────────────────────────
        head_y = tdc_pin_y - piston_h - 8
        head_rect_h = 18
        p.setPen(Qt.PenStyle.NoPen)
        grad = QLinearGradient(wall_x1, head_y, wall_x2, head_y)
        grad.setColorAt(0.0, QColor("#44475a"))
        grad.setColorAt(1.0, QColor("#6272a4"))
        p.setBrush(QBrush(grad))
        p.drawRect(wall_x1 - 4, head_y - head_rect_h, bore_px + 8, head_rect_h)

        # Combustion chamber highlight when in Power stroke
        stroke_name = state["stroke_name"]
        if stroke_name == "Power":
            glow = QColor(255, 80, 40, 60)
            p.setBrush(QBrush(glow))
            p.drawRect(wall_x1, head_y - head_rect_h, bore_px, head_rect_h)

        # ── Cylinder walls ────────────────────────────────────────────────
        wall_pen = QPen(QColor("#6272a4"), 3)
        p.setPen(wall_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        bdc_y = crank_y + r_px + 8
        p.drawLine(wall_x1, head_y, wall_x1, bdc_y)
        p.drawLine(wall_x2, head_y, wall_x2, bdc_y)

        # ── Compute crank angle and piston position ───────────────────────
        theta = cfg.stroke / 2.0  # placeholder; use actual theta from state
        theta_rad = math.radians(state["theta_deg"])

        # Crank pin position
        crank_pin_x = cx + r_px * math.sin(theta_rad)
        crank_pin_y = crank_y - r_px * math.cos(theta_rad)

        # Piston pin (top of connecting rod)
        r = cfg.crank_radius
        l = cfg.rod_length
        x_piston = EnginePhysics.piston_position(theta_rad, r, l)
        x_tdc = EnginePhysics.piston_position(0.0, r, l)
        s = x_tdc - x_piston  # displacement from TDC [m]
        piston_pin_y = tdc_pin_y + int(s * scale) + piston_h // 2

        # ── Connecting rod ────────────────────────────────────────────────
        rod_pen = QPen(C_ORANGE, 3)
        p.setPen(rod_pen)
        p.drawLine(int(crank_pin_x), int(crank_pin_y),
                   cx, int(piston_pin_y))

        # ── Crank circle ──────────────────────────────────────────────────
        p.setPen(QPen(C_ACCENT, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QRectF(cx - r_px, crank_y - r_px, 2 * r_px, 2 * r_px))

        # ── Crank pin ─────────────────────────────────────────────────────
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(C_ORANGE))
        p.drawEllipse(QRectF(crank_pin_x - 5, crank_pin_y - 5, 10, 10))

        # ── Crank centre ──────────────────────────────────────────────────
        p.setPen(QPen(C_TEXT, 1))
        p.setBrush(QBrush(C_TEXT))
        p.drawEllipse(QRectF(cx - 4, crank_y - 4, 8, 8))

        # ── Piston ────────────────────────────────────────────────────────
        piston_top_y = piston_pin_y - piston_h // 2
        # Colour piston by stroke
        stroke_colors_piston = {
            "Intake":      QColor("#56b6d4"),
            "Compression": QColor("#ffb86c"),
            "Power":       QColor("#ff5555"),
            "Exhaust":     QColor("#8be9fd"),
        }
        piston_color = stroke_colors_piston.get(stroke_name, C_SURFACE)
        p.setPen(QPen(QColor("#cdd6f4"), 1))
        p.setBrush(QBrush(piston_color))
        p.drawRect(wall_x1 + 3, piston_top_y, bore_px - 6, piston_h)

        # ── Piston pin dot ────────────────────────────────────────────────
        p.setBrush(QBrush(C_TEXT))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(cx - 4, piston_pin_y - 4, 8, 8))

        # ── Pressure bar (left) ───────────────────────────────────────────
        bar_x = wall_x1 - 22
        bar_h = int(h * 0.5)
        bar_y = h // 4
        p.setPen(QPen(C_MUTED, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(bar_x - 8, bar_y, 10, bar_h)

        max_p_bar = 80.0
        frac = min(state["pressure_bar"] / max_p_bar, 1.0)
        fill_h = int(bar_h * frac)
        grad2 = QLinearGradient(0, bar_y + bar_h - fill_h, 0, bar_y + bar_h)
        grad2.setColorAt(0.0, C_RED)
        grad2.setColorAt(1.0, C_GREEN)
        p.setBrush(QBrush(grad2))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRect(bar_x - 7, bar_y + bar_h - fill_h, 8, fill_h)

        # Pressure label
        p.setPen(QPen(C_TEXT))
        small_font = QFont("Monospace", 7)
        p.setFont(small_font)
        p.drawText(bar_x - 18, bar_y - 4, f"{state['pressure_bar']:.1f} bar")

        # ── Stroke label overlay ──────────────────────────────────────────
        stroke_font = QFont("Monospace", 9, QFont.Weight.Bold)
        p.setFont(stroke_font)
        p.setPen(QPen(piston_color))
        p.drawText(5, h - 12, f"↻ {stroke_name}")

        # Crank angle
        p.setPen(QPen(C_MUTED))
        small_font2 = QFont("Monospace", 7)
        p.setFont(small_font2)
        p.drawText(w - 60, h - 12, f"{state['theta_deg']:.0f}°")


# ── Formula Sidebar ────────────────────────────────────────────────────────────

class FormulaSidebar(QWidget):
    """
    Learning Mode panel that displays the active thermodynamic formula and
    a plain-English explanation.

    Updated whenever the stroke changes.  Formulas are sourced from
    ``EnginePhysics.FORMULA_REGISTRY``.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(260)
        self._build_ui()
        self._current_stroke = ""

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Title
        title = QLabel("Learning Mode")
        title.setStyleSheet(
            "color: #7c6af5; font-size: 13px; font-weight: bold;"
        )
        layout.addWidget(title)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #44475a;")
        layout.addWidget(sep)

        # Active stroke label
        self._stroke_label = QLabel("Stroke: —")
        self._stroke_label.setStyleSheet(
            "color: #f1fa8c; font-size: 11px; font-weight: bold;"
        )
        layout.addWidget(self._stroke_label)

        # Formula name
        self._formula_name = QLabel()
        self._formula_name.setStyleSheet("color: #50fa7b; font-size: 10px; font-weight: bold;")
        self._formula_name.setWordWrap(True)
        layout.addWidget(self._formula_name)

        # Formula box
        self._formula_box = QLabel()
        self._formula_box.setStyleSheet(
            "background: #282a36; color: #ffb86c; font-family: Monospace; "
            "font-size: 11px; padding: 8px; border-radius: 4px; border: 1px solid #44475a;"
        )
        self._formula_box.setWordWrap(True)
        layout.addWidget(self._formula_box)

        # Explanation area (scrollable)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("background: transparent; border: none;")
        self._explanation = QLabel()
        self._explanation.setWordWrap(True)
        self._explanation.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._explanation.setStyleSheet(
            "color: #cdd6f4; font-size: 9px; padding: 4px;"
        )
        scroll.setWidget(self._explanation)
        layout.addWidget(scroll, stretch=1)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #44475a;")
        layout.addWidget(sep2)

        # Kinematics section (always visible)
        kin_label = QLabel("Kinematics")
        kin_label.setStyleSheet("color: #8be9fd; font-size: 10px; font-weight: bold;")
        layout.addWidget(kin_label)

        kin = EnginePhysics.FORMULA_REGISTRY["Kinematics"]
        kin_box = QLabel(kin["formula"])
        kin_box.setStyleSheet(
            "background: #282a36; color: #bd93f9; font-family: Monospace; "
            "font-size: 9px; padding: 6px; border-radius: 4px;"
        )
        kin_box.setWordWrap(True)
        layout.addWidget(kin_box)

    def update_stroke(self, stroke_name: str) -> None:
        """Update displayed formula to match the current stroke."""
        if stroke_name == self._current_stroke:
            return
        self._current_stroke = stroke_name
        self._stroke_label.setText(f"Stroke: {stroke_name}")

        reg = EnginePhysics.FORMULA_REGISTRY
        # Combustion is a special state between Compression and Power
        key = stroke_name if stroke_name in reg else "Intake"
        entry = reg[key]

        self._formula_name.setText(entry["name"])
        self._formula_box.setText(entry["formula"])
        self._explanation.setText(entry["explanation"])


# ── Performance Panel ──────────────────────────────────────────────────────────

class PerformancePanel(QWidget):
    """
    Readout panel showing real-time engine performance metrics:
    thermal efficiency, BMEP, torque, power (hp & kW), mean piston speed.
    """

    # (attribute_key, display_label, unit, color)
    FIELDS = [
        ("thermal_efficiency_pct", "Thermal Eff.",   "%",    "#50fa7b"),
        ("bmep_kpa",               "BMEP",           "kPa",  "#ffb86c"),
        ("torque_nm",              "Torque",         "N·m",  "#ff79c6"),
        ("power_hp",               "Power",          "hp",   "#ff5555"),
        ("power_kw",               "Power",          "kW",   "#bd93f9"),
        ("mean_piston_speed_ms",   "Mean Piston Spd","m/s",  "#8be9fd"),
        ("displacement_liters",    "Displacement",   "L",    "#f1fa8c"),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        title = QLabel("Engine Performance")
        title.setStyleSheet("color: #7c6af5; font-size: 12px; font-weight: bold;")
        layout.addWidget(title)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #44475a;")
        layout.addWidget(sep)

        self._labels: dict[str, QLabel] = {}
        for key, name, unit, color in self.FIELDS:
            row = QHBoxLayout()
            lbl = QLabel(f"{name}:")
            lbl.setStyleSheet(f"color: {color}; font-size: 9px;")
            lbl.setFixedWidth(110)
            val = QLabel("—")
            val.setStyleSheet(
                f"color: {color}; font-size: 9px; font-family: Monospace; font-weight: bold;"
            )
            row.addWidget(lbl)
            row.addWidget(val)
            row.addWidget(QLabel(unit))
            layout.addLayout(row)
            self._labels[key] = val

        layout.addStretch()

    def update_performance(self, perf: dict) -> None:
        """Refresh displayed values from the performance dict."""
        for key, _, _, _ in self.FIELDS:
            val = perf.get(key)
            if val is not None:
                if key in ("displacement_liters",):
                    self._labels[key].setText(f"{val:.3f}")
                elif key in ("thermal_efficiency_pct",):
                    self._labels[key].setText(f"{val:.1f}")
                else:
                    self._labels[key].setText(f"{val:.2f}")


# ── Instantaneous Readout ──────────────────────────────────────────────────────

class InstantReadout(QWidget):
    """
    Small panel with live scalar readouts:
    crank angle, volume, pressure, temperature, piston speed.
    """

    FIELDS = [
        ("theta_deg",      "Crank Angle",   "°",    "#f1fa8c"),
        ("volume_cc",      "Volume",        "cc",   "#8be9fd"),
        ("pressure_bar",   "Pressure",      "bar",  "#ff5555"),
        ("temperature_k",  "Temperature",   "K",    "#ffb86c"),
        ("piston_speed_ms","Piston Speed",  "m/s",  "#50fa7b"),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        title = QLabel("Instantaneous Values")
        title.setStyleSheet("color: #7c6af5; font-size: 12px; font-weight: bold;")
        layout.addWidget(title)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #44475a;")
        layout.addWidget(sep)

        self._labels: dict[str, QLabel] = {}
        for key, name, unit, color in self.FIELDS:
            row = QHBoxLayout()
            lbl = QLabel(f"{name}:")
            lbl.setStyleSheet(f"color: {color}; font-size: 9px;")
            lbl.setFixedWidth(100)
            val = QLabel("—")
            val.setStyleSheet(
                f"color: {color}; font-size: 9px; font-family: Monospace; font-weight: bold;"
            )
            row.addWidget(lbl)
            row.addWidget(val)
            row.addWidget(QLabel(unit))
            layout.addLayout(row)
            self._labels[key] = val

        layout.addStretch()

    def update_state(self, state: dict) -> None:
        for key, _, _, _ in self.FIELDS:
            val = state.get(key)
            if val is not None:
                self._labels[key].setText(f"{val:.2f}")
