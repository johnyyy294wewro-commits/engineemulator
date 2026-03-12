"""
engine/simulation.py
====================
SimulationEngine: manages the live state of the running simulation.

This class bridges EnginePhysics (pure math) and the GUI.  It holds the
current engine configuration, pre-computes the full Otto-cycle dataset
whenever parameters change, and provides a thread-safe ``step()`` method
that advances the crank angle at the correct rate for a given RPM.
"""

from __future__ import annotations
import time
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import Callable
from .physics import EnginePhysics, P_ATM, T_AMB, GAMMA

# Number of angle samples for one complete 4-stroke cycle (720°)
N_POINTS = 720


@dataclass
class EngineConfig:
    """
    All user-configurable engine parameters.

    Attributes
    ----------
    bore            : cylinder bore [m]          – default 86 mm (1.6 L family)
    stroke          : piston stroke [m]          – default 86 mm (square engine)
    n_cylinders     : number of cylinders        – default 4 (inline-4)
    rod_length      : connecting rod length [m]  – default 147 mm (typical i4)
    compression_ratio: CR (dimensionless)        – default 10.5
    rpm             : engine speed [rev/min]     – default 3000
    p_intake        : intake manifold pressure [Pa] – default 1 atm
    t_intake        : intake charge temperature [K] – default 298 K
    q_in            : heat released per cycle per cylinder [J] – default 600 J
    gamma           : ratio of specific heats    – default 1.4 (air)
    volumetric_eff  : volumetric efficiency 0–1  – default 0.85
    """
    bore: float = 0.086          # m
    stroke: float = 0.086        # m
    n_cylinders: int = 4
    rod_length: float = 0.147    # m
    compression_ratio: float = 10.5
    rpm: float = 3000.0
    p_intake: float = P_ATM
    t_intake: float = T_AMB
    q_in: float = 600.0          # J per cylinder per cycle
    gamma: float = GAMMA
    volumetric_eff: float = 0.85

    # ── Derived properties ─────────────────────────────────────────────────────

    @property
    def crank_radius(self) -> float:
        """Half the stroke [m]."""
        return self.stroke / 2.0

    @property
    def displacement_per_cylinder(self) -> float:
        """Swept volume per cylinder [m³]."""
        return EnginePhysics.displacement_volume(self.bore, self.stroke)

    @property
    def total_displacement(self) -> float:
        """Total engine displacement [m³] = V_d × n_cylinders."""
        return self.displacement_per_cylinder * self.n_cylinders

    @property
    def total_displacement_liters(self) -> float:
        """Total engine displacement in litres (1 m³ = 1000 L)."""
        return self.total_displacement * 1000.0

    @property
    def omega(self) -> float:
        """Angular velocity [rad/s]."""
        return 2.0 * np.pi * self.rpm / 60.0


class SimulationEngine:
    """
    Manages real-time progression of the Otto-cycle simulation.

    The engine operates a timer loop (driven by a background thread) that
    increments the crank angle at the correct angular rate for the current
    RPM.  Whenever the configuration changes, the full P–V dataset is
    recomputed via EnginePhysics.

    Thread-safety: ``_lock`` guards shared state accessed by the timer
    thread and the GUI thread simultaneously.

    Usage
    -----
    >>> cfg = EngineConfig(bore=0.086, stroke=0.086, rpm=4000)
    >>> sim = SimulationEngine(cfg)
    >>> sim.start(callback=my_update_fn)
    >>> sim.set_rpm(5000)
    >>> sim.stop()
    """

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._callbacks: list[Callable] = []

        # Current crank angle index (0 … N_POINTS-1)
        self._angle_idx: int = 0

        # Cycle data arrays (recomputed on config change)
        self._cycle: dict = {}
        self._performance: dict = {}

        # Pre-compute initial dataset
        self._recompute()

    # ── Configuration updates ──────────────────────────────────────────────────

    def update_config(self, **kwargs) -> None:
        """
        Update one or more engine parameters and recompute cycle data.

        Parameters are the same as EngineConfig field names, e.g.::

            sim.update_config(rpm=4500, compression_ratio=11.0)
        """
        with self._lock:
            for key, value in kwargs.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
            self._recompute()

    def _recompute(self) -> None:
        """Recompute the full cycle dataset from current config (call with lock held)."""
        cfg = self.config
        self._cycle = EnginePhysics.full_otto_cycle_pv(
            bore=cfg.bore,
            stroke=cfg.stroke,
            cr=cfg.compression_ratio,
            rod_length=cfg.rod_length,
            p_intake=cfg.p_intake,
            t_intake=cfg.t_intake,
            q_in=cfg.q_in,
            gamma=cfg.gamma,
            n_points=N_POINTS,
        )
        self._compute_performance()

    def _compute_performance(self) -> None:
        """Derive summary performance numbers from current config."""
        cfg = self.config
        v_d = cfg.displacement_per_cylinder
        v_total = cfg.total_displacement

        eta = EnginePhysics.otto_thermal_efficiency(cfg.compression_ratio, cfg.gamma)
        w_net_cyl = EnginePhysics.net_work_per_cycle(cfg.q_in, cfg.compression_ratio, cfg.gamma)
        bm = EnginePhysics.bmep(w_net_cyl, v_d)
        t_nm = EnginePhysics.torque(bm, v_total)
        hp = EnginePhysics.power_hp(t_nm, cfg.rpm)
        ps_mean = EnginePhysics.mean_piston_speed(cfg.stroke, cfg.rpm)

        self._performance = {
            "thermal_efficiency_pct": eta * 100.0,
            "net_work_per_cylinder_j": w_net_cyl,
            "bmep_kpa": bm / 1000.0,
            "torque_nm": t_nm,
            "power_hp": hp,
            "power_kw": EnginePhysics.power_watts(t_nm, cfg.rpm) / 1000.0,
            "mean_piston_speed_ms": ps_mean,
            "displacement_liters": cfg.total_displacement_liters,
        }

    # ── Animation control ──────────────────────────────────────────────────────

    def start(self, callback: Callable | None = None) -> None:
        """
        Start the simulation timer loop.

        Parameters
        ----------
        callback : callable invoked after each step with the current state dict
        """
        if callback:
            self._callbacks.append(callback)
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the simulation loop."""
        self._running = False

    def add_callback(self, fn: Callable) -> None:
        """Register an additional callback invoked every animation step."""
        self._callbacks.append(fn)

    def _loop(self) -> None:
        """
        Background timer loop.

        Advances the crank angle one sample per frame and fires callbacks.
        The target frame rate is 60 fps; the actual crank angle step per
        frame is computed from the current RPM so that the animation speed
        matches real engine speed.
        """
        TARGET_FPS = 60.0
        frame_duration = 1.0 / TARGET_FPS

        while self._running:
            t_start = time.perf_counter()

            with self._lock:
                # Degrees per second at current RPM: 360 * (RPM / 60)
                # In 4-stroke cycle, the full P-V array covers 720° (2 rev)
                # Crank angle increment per frame:
                rpm = self.config.rpm
                deg_per_sec = 360.0 * rpm / 60.0
                deg_per_frame = deg_per_sec / TARGET_FPS
                # Convert to index steps: 720 samples / 720 degrees = 1 idx per deg
                idx_step = max(1, int(round(deg_per_frame * N_POINTS / 720.0)))
                self._angle_idx = (self._angle_idx + idx_step) % N_POINTS
                state = self._build_state()

            for cb in self._callbacks:
                try:
                    cb(state)
                except Exception:
                    pass

            elapsed = time.perf_counter() - t_start
            sleep_time = frame_duration - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _build_state(self) -> dict:
        """
        Build a snapshot of the current engine state.

        Called with ``_lock`` held.

        Returns
        -------
        dict with instantaneous values and full-cycle arrays for the GUI.
        """
        idx = self._angle_idx
        cycle = self._cycle
        cfg = self.config

        theta = cycle["theta"][idx]
        volume = cycle["volume"][idx]
        pressure = cycle["pressure"][idx]
        temperature = cycle["temperature"][idx]

        # Real piston speed at current RPM (cycle stores speed at 1 RPM)
        piston_speed_ms = abs(cycle["piston_speed"][idx]) * cfg.rpm

        # Determine which stroke we are in
        stroke_name = self._stroke_at(idx)

        return {
            # Instantaneous scalars
            "angle_idx": idx,
            "theta_deg": np.degrees(theta),
            "volume_cc": volume * 1e6,          # m³ → cc
            "pressure_bar": pressure / 1e5,     # Pa → bar
            "temperature_k": temperature,
            "piston_speed_ms": piston_speed_ms,
            "stroke_name": stroke_name,
            # Full-cycle arrays (for P-V diagram refresh)
            "theta": cycle["theta"],
            "volume_array": cycle["volume"] * 1e6,    # cc
            "pressure_array": cycle["pressure"] / 1e5,  # bar
            "temperature_array": cycle["temperature"],
            "stroke_labels": cycle["stroke_labels"],
            "state_points": cycle["state_points"],
            # Performance summary
            "performance": dict(self._performance),
            # Config snapshot
            "config": cfg,
        }

    def _stroke_at(self, idx: int) -> str:
        """Return the stroke name for the given sample index."""
        for start, end, name in self._cycle["stroke_labels"]:
            if start <= idx < end:
                return name
        return "Exhaust"

    # ── Convenience properties ─────────────────────────────────────────────────

    @property
    def performance(self) -> dict:
        """Current performance summary (thread-safe snapshot)."""
        with self._lock:
            return dict(self._performance)

    @property
    def cycle_data(self) -> dict:
        """Full pre-computed cycle arrays (thread-safe snapshot)."""
        with self._lock:
            return dict(self._cycle)

    def get_state(self) -> dict:
        """Return the current animation frame state without advancing."""
        with self._lock:
            return self._build_state()

    def seek(self, angle_deg: float) -> None:
        """
        Jump the simulation to a specific crank angle.

        Parameters
        ----------
        angle_deg : target crank angle [degrees], 0–720
        """
        idx = int(round((angle_deg % 720.0) / 720.0 * N_POINTS)) % N_POINTS
        with self._lock:
            self._angle_idx = idx
