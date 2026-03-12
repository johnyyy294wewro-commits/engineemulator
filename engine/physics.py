"""
engine/physics.py
=================
EnginePhysics: Pure, stateless mathematical functions for a four-stroke
Otto-cycle internal combustion engine.

Mathematical approach
---------------------
* **Kinematics** – the slider-crank mechanism maps crank angle θ to piston
  displacement via x(θ) = r·cosθ + √(l²−r²sin²θ), giving instantaneous
  position and velocity without numerical integration.
* **Thermodynamics** – each stroke is modelled as either an adiabatic
  (PV^γ = const) or constant-pressure process; the Ideal Gas Law (PV=nRT)
  converts between pressure, volume and temperature at every state point.
* **Performance** – brake mean effective pressure (BMEP) is derived from the
  Otto-cycle net work, which in turn yields shaft torque and brake horsepower
  as functions of displacement and engine speed.

All angles are in **radians** unless the function name contains "_deg".
All pressures are in **Pa**, temperatures in **K**, volumes in **m³**.
"""

from __future__ import annotations
import numpy as np

# ── Physical constants ─────────────────────────────────────────────────────────
R_UNIVERSAL: float = 8.314        # J/(mol·K)  – universal gas constant
GAMMA: float = 1.4                # ratio of specific heats for air (cp/cv)
CV_AIR: float = 718.0             # J/(kg·K)   – specific heat at const. volume
CP_AIR: float = 1005.0            # J/(kg·K)   – specific heat at const. pressure
RHO_AIR_STP: float = 1.204        # kg/m³      – air density at 20 °C, 101325 Pa
P_ATM: float = 101_325.0          # Pa         – standard atmospheric pressure
T_AMB: float = 298.15             # K          – ambient temperature (25 °C)


class EnginePhysics:
    """
    Stateless collection of engine physics calculations.

    Every method is a ``@staticmethod`` so the class acts as a namespaced
    library.  No mutable state is held here; all results are pure functions
    of their inputs.

    The docstring on each method explains *why* the chosen formula applies,
    its derivation assumptions, and the physical meaning of every term.
    """

    # ── Geometry ───────────────────────────────────────────────────────────────

    @staticmethod
    def displacement_volume(bore: float, stroke: float) -> float:
        """
        Swept (displacement) volume of a single cylinder.

        V_d = (π / 4) · B² · S

        **Why this formula?**
        The piston sweeps a perfect cylinder from BDC (bottom dead centre)
        to TDC (top dead centre).  Its cross-sectional area is the circle
        π·B²/4; multiplying by the stroke S gives the displaced volume.
        This is the fundamental parameter that determines how much air–fuel
        charge the engine can ingest each cycle.

        Parameters
        ----------
        bore   : float – cylinder bore diameter [m]
        stroke : float – piston stroke length [m]

        Returns
        -------
        float – displacement volume [m³]
        """
        return (np.pi / 4.0) * bore**2 * stroke

    @staticmethod
    def clearance_volume(v_d: float, cr: float) -> float:
        """
        Dead (clearance) volume above the piston at TDC.

        V_c = V_d / (CR − 1)

        **Why this formula?**
        The compression ratio is defined as CR = (V_d + V_c) / V_c.
        Rearranging: V_c · CR = V_d + V_c  →  V_c = V_d / (CR − 1).
        V_c is the volume trapped above the piston at TDC; it cannot be
        zero because of combustion chamber geometry, valve recesses, and
        head gasket thickness.

        Parameters
        ----------
        v_d : float – displacement volume per cylinder [m³]
        cr  : float – compression ratio (dimensionless, e.g. 10.0)

        Returns
        -------
        float – clearance volume [m³]
        """
        return v_d / (cr - 1.0)

    @staticmethod
    def compression_ratio(v_d: float, v_c: float) -> float:
        """
        Compression ratio from geometric volumes.

        CR = (V_d + V_c) / V_c

        **Why this formula?**
        CR is the ratio of the *maximum* cylinder volume (piston at BDC) to
        the *minimum* volume (piston at TDC).  A higher CR extracts more work
        from each charge because the adiabatic expansion reaches a lower final
        pressure—directly improving thermal efficiency.

        Parameters
        ----------
        v_d : float – displacement volume [m³]
        v_c : float – clearance volume [m³]

        Returns
        -------
        float – dimensionless compression ratio
        """
        return (v_d + v_c) / v_c

    # ── Kinematics ─────────────────────────────────────────────────────────────

    @staticmethod
    def piston_position(
        theta: float | np.ndarray,
        crank_radius: float,
        rod_length: float,
    ) -> float | np.ndarray:
        """
        Distance from crank centre to piston pin (slider-crank kinematics).

        x(θ) = r·cos θ + √(l² − r²·sin²θ)

        **Why this formula?**
        This is the exact closed-form solution for a *slider-crank* mechanism
        (piston + connecting rod + crank).  Projecting the crank pin onto the
        cylinder axis gives r·cosθ.  The connecting-rod contribution is found
        by applying the Pythagorean theorem to the triangle formed by the rod,
        the vertical offset r·sinθ, and the cylinder axis, yielding the square-
        root term.

        The approximation  x ≈ r·cosθ + l − (r²sin²θ)/(2l)  (useful for
        hand calculations) is *not* used here so that even high stroke-to-rod
        ratios (short rods) are modelled correctly.

        Parameters
        ----------
        theta        : float or ndarray – crank angle [rad], 0 = TDC
        crank_radius : float – half the stroke (r = S/2) [m]
        rod_length   : float – centre-to-centre connecting rod length [m]

        Returns
        -------
        float or ndarray – piston pin distance from crank centre [m]
        """
        r, l = crank_radius, rod_length
        return r * np.cos(theta) + np.sqrt(l**2 - (r * np.sin(theta))**2)

    @staticmethod
    def piston_displacement_from_tdc(
        theta: float | np.ndarray,
        crank_radius: float,
        rod_length: float,
    ) -> float | np.ndarray:
        """
        Distance the piston has travelled *below* TDC.

        s(θ) = x(0) − x(θ)   where x(0) is the TDC position.

        **Why this formula?**
        At θ=0 the piston is at TDC (maximum x).  Subtracting the current
        position from the TDC position gives the downward travel, which is
        directly proportional to the additional cylinder volume swept.

        Parameters
        ----------
        theta        : crank angle [rad]
        crank_radius : r = stroke/2 [m]
        rod_length   : connecting rod length [m]

        Returns
        -------
        float or ndarray – displacement from TDC [m]  (≥ 0)
        """
        x_tdc = EnginePhysics.piston_position(0.0, crank_radius, rod_length)
        return x_tdc - EnginePhysics.piston_position(theta, crank_radius, rod_length)

    @staticmethod
    def cylinder_volume(
        theta: float | np.ndarray,
        bore: float,
        crank_radius: float,
        rod_length: float,
        clearance_volume: float,
    ) -> float | np.ndarray:
        """
        Instantaneous cylinder volume as a function of crank angle.

        V(θ) = V_c + (π·B²/4)·s(θ)

        **Why this formula?**
        The cylinder volume equals the fixed clearance volume V_c plus the
        volume swept by the piston below TDC.  The swept contribution is the
        piston area (π·B²/4) multiplied by the piston displacement s(θ).
        This gives the continuous function needed for the P–V diagram.

        Parameters
        ----------
        theta           : crank angle [rad]
        bore            : cylinder bore [m]
        crank_radius    : r = stroke/2 [m]
        rod_length      : connecting rod length [m]
        clearance_volume: V_c [m³]

        Returns
        -------
        float or ndarray – cylinder volume [m³]
        """
        area = (np.pi / 4.0) * bore**2
        s = EnginePhysics.piston_displacement_from_tdc(theta, crank_radius, rod_length)
        return clearance_volume + area * s

    @staticmethod
    def instantaneous_piston_speed(
        theta: float | np.ndarray,
        omega: float,
        crank_radius: float,
        rod_length: float,
    ) -> float | np.ndarray:
        """
        Instantaneous piston velocity obtained by differentiating x(θ).

        v_p(θ) = −r·ω · [sin θ + (r·sin θ·cos θ) / √(l²−r²sin²θ)]

        **Why this formula?**
        Differentiating x(θ) with respect to time using the chain rule
        dx/dt = (dx/dθ)·(dθ/dt) = (dx/dθ)·ω.  The derivative of the
        square-root term requires the chain rule again.  The sign convention
        is positive = moving toward BDC (downward stroke).

        The *mean* piston speed  v_mean = 2·S·N  (where N is rev/s) is a
        common rule-of-thumb; this function provides the exact instantaneous
        value used for friction and gas dynamics calculations.

        Parameters
        ----------
        theta        : crank angle [rad]
        omega        : angular velocity [rad/s]  (= 2π·RPM/60)
        crank_radius : r = stroke/2 [m]
        rod_length   : connecting rod length [m]

        Returns
        -------
        float or ndarray – piston velocity [m/s]  (positive = toward BDC)
        """
        r, l = crank_radius, rod_length
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        sqrt_term = np.sqrt(l**2 - (r * sin_t)**2)
        dxdt = -r * omega * (sin_t + (r * sin_t * cos_t) / sqrt_term)
        return dxdt

    @staticmethod
    def mean_piston_speed(stroke: float, rpm: float) -> float:
        """
        Mean piston speed – a widely used engine stress metric.

        v_mean = 2 · S · N

        **Why this formula?**
        In one revolution the piston travels 2·S (down one stroke, up one
        stroke).  Multiplying by rotational speed N [rev/s] gives mean speed
        in m/s.  Values above ~20 m/s are considered high-stress; sports
        engines can reach 25 m/s.

        Parameters
        ----------
        stroke : float – piston stroke [m]
        rpm    : float – engine speed [rev/min]

        Returns
        -------
        float – mean piston speed [m/s]
        """
        n_rps = rpm / 60.0
        return 2.0 * stroke * n_rps

    # ── Thermodynamics – Otto cycle ────────────────────────────────────────────

    @staticmethod
    def adiabatic_pressure(
        p1: float,
        v1: float,
        v2: float,
        gamma: float = GAMMA,
    ) -> float:
        """
        Pressure after adiabatic (isentropic) compression or expansion.

        P₂ = P₁ · (V₁ / V₂)^γ

        **Why this formula?**
        For a reversible adiabatic (isentropic) process, the first law and the
        ideal-gas relations combine to give PV^γ = const.  Rearranging:
        P₂ = P₁·(V₁/V₂)^γ.  The compression and power strokes of the ideal
        Otto cycle are modelled as isentropic because the stroke is fast
        compared to heat transfer across the cylinder walls—a reasonable
        approximation for a well-insulated cylinder.

        γ = c_p / c_v = 1.4 for diatomic gases (air) at moderate temperatures.

        Parameters
        ----------
        p1    : initial pressure [Pa]
        v1    : initial volume [m³]
        v2    : final volume [m³]
        gamma : ratio of specific heats (default 1.4 for air)

        Returns
        -------
        float – final pressure [Pa]
        """
        return p1 * (v1 / v2) ** gamma

    @staticmethod
    def adiabatic_temperature(
        t1: float,
        v1: float,
        v2: float,
        gamma: float = GAMMA,
    ) -> float:
        """
        Temperature after isentropic compression or expansion.

        T₂ = T₁ · (V₁ / V₂)^(γ−1)

        **Why this formula?**
        From the ideal gas law P = ρRT and PV^γ = const, eliminating P gives
        TV^(γ−1) = const  →  T₂ = T₁·(V₁/V₂)^(γ−1).
        This is used to find the temperature at the end of the compression
        stroke (state 2) and again after the power stroke (state 4).

        High compression ratios increase T₂, which is why high-CR engines
        need knock-resistant (high-octane) fuel.

        Parameters
        ----------
        t1    : initial temperature [K]
        v1    : initial volume [m³]
        v2    : final volume [m³]
        gamma : ratio of specific heats (default 1.4)

        Returns
        -------
        float – final temperature [K]
        """
        return t1 * (v1 / v2) ** (gamma - 1.0)

    @staticmethod
    def combustion_temperature(
        t2: float,
        q_in: float,
        mass_air: float,
        cv: float = CV_AIR,
    ) -> float:
        """
        Peak cycle temperature after constant-volume heat addition (combustion).

        T₃ = T₂ + Q_in / (m · c_v)

        **Why this formula?**
        The Otto cycle assumes *instantaneous* heat addition at constant
        volume (at TDC).  From the first law for a closed system at constant
        volume:  δQ = m·c_v·dT  →  T₃ = T₂ + Q_in/(m·c_v).
        This gives the maximum temperature in the cycle, which directly sets
        the peak pressure P₃ via the ideal gas law.

        Parameters
        ----------
        t2       : temperature at end of compression [K]
        q_in     : heat added per cycle per cylinder [J]
        mass_air : trapped air mass per cylinder [kg]
        cv       : specific heat at constant volume [J/(kg·K)]

        Returns
        -------
        float – peak cycle temperature [K]
        """
        return t2 + q_in / (mass_air * cv)

    @staticmethod
    def ideal_gas_pressure(
        mass: float,
        r_specific: float,
        temperature: float,
        volume: float,
    ) -> float:
        """
        Gas pressure from the Ideal Gas Law.

        P = m · R_specific · T / V

        **Why this formula?**
        PV = nRT (molar form) is equivalent to PV = m·R_s·T where
        R_s = R_universal / M_molar is the specific gas constant.
        For air, R_s ≈ 287 J/(kg·K).  This equation of state is valid
        over the pressure–temperature range of a naturally-aspirated engine
        (up to ~60 bar, ~2800 K) with errors under a few percent.

        Parameters
        ----------
        mass        : gas mass [kg]
        r_specific  : specific gas constant [J/(kg·K)]  – 287 for air
        temperature : gas temperature [K]
        volume      : cylinder volume [m³]

        Returns
        -------
        float – gas pressure [Pa]
        """
        return mass * r_specific * temperature / volume

    @staticmethod
    def trapped_air_mass(
        v_d: float,
        p_intake: float = P_ATM,
        t_intake: float = T_AMB,
        volumetric_efficiency: float = 0.85,
        r_specific: float = 287.0,
    ) -> float:
        """
        Mass of air trapped in the cylinder at BDC (start of compression).

        m = η_v · ρ_ambient · V_d  =  η_v · (P_intake / (R_s · T_intake)) · V_d

        **Why this formula?**
        The maximum possible trapped mass is ρ·V_d (if filling were perfect).
        In practice, intake port losses, valve timing, and residual exhaust
        gas reduce this by the volumetric efficiency η_v (typically 0.80–0.95
        for a naturally-aspirated engine).

        Parameters
        ----------
        v_d                  : displacement volume per cylinder [m³]
        p_intake             : intake manifold pressure [Pa]
        t_intake             : intake charge temperature [K]
        volumetric_efficiency: η_v (0–1)
        r_specific           : specific gas constant for air [J/(kg·K)]

        Returns
        -------
        float – trapped air mass per cylinder per cycle [kg]
        """
        rho = p_intake / (r_specific * t_intake)
        return volumetric_efficiency * rho * v_d

    # ── Performance metrics ────────────────────────────────────────────────────

    @staticmethod
    def otto_thermal_efficiency(cr: float, gamma: float = GAMMA) -> float:
        """
        Ideal Otto-cycle thermal efficiency.

        η_th = 1 − CR^(1−γ)  =  1 − 1/CR^(γ−1)

        **Why this formula?**
        By integrating the heat addition and rejection over the ideal cycle and
        applying PV^γ = const to the isentropic strokes, the net work divided
        by the heat input simplifies to this elegant expression.  It shows that
        efficiency depends *only* on CR and γ—not on the fuel or air quantity.
        Real engines achieve 25–35 % thermal efficiency due to heat losses,
        friction, and finite combustion time.

        Parameters
        ----------
        cr    : compression ratio (dimensionless)
        gamma : ratio of specific heats (default 1.4)

        Returns
        -------
        float – thermal efficiency (0–1)
        """
        return 1.0 - cr ** (1.0 - gamma)

    @staticmethod
    def net_work_per_cycle(
        q_in: float,
        cr: float,
        gamma: float = GAMMA,
    ) -> float:
        """
        Net work output per power stroke (one cylinder, one cycle).

        W_net = η_th · Q_in

        **Why this formula?**
        For the ideal Otto cycle, the net work equals the heat supplied minus
        the heat rejected.  Since η_th = W_net/Q_in by definition, and we have
        a closed-form expression for η_th, the net work is simply their product.

        Parameters
        ----------
        q_in  : heat added per cycle per cylinder [J]
        cr    : compression ratio
        gamma : ratio of specific heats

        Returns
        -------
        float – net work per cycle [J]
        """
        eta = EnginePhysics.otto_thermal_efficiency(cr, gamma)
        return eta * q_in

    @staticmethod
    def bmep(
        w_net: float,
        v_d: float,
        strokes: int = 4,
    ) -> float:
        """
        Brake Mean Effective Pressure.

        BMEP = W_net · strokes / V_d

        **Why this formula?**
        BMEP is a *normalised* measure of engine work output: the
        hypothetical constant pressure that, acting over the displacement
        volume for one revolution, would produce the same net work.
        For a 4-stroke engine one power stroke occurs every *two* revolutions,
        so the denominator includes the ``strokes`` factor (= 2 for 4-stroke,
        1 for 2-stroke).  Typical naturally-aspirated BMEP is 0.85–1.1 MPa.

        Parameters
        ----------
        w_net   : net work per cycle per cylinder [J]
        v_d     : displacement volume per cylinder [m³]
        strokes : number of strokes per cycle (4 for most engines)

        Returns
        -------
        float – BMEP [Pa]
        """
        # For a 4-stroke engine, power stroke fires every 2 revolutions.
        revolutions_per_cycle = strokes / 2
        return w_net * revolutions_per_cycle / v_d

    @staticmethod
    def torque(
        bmep: float,
        total_displacement: float,
        strokes: int = 4,
    ) -> float:
        """
        Engine torque from BMEP and total displacement.

        T = BMEP · V_total / (2π · strokes/2)
          = BMEP · V_total / (4π)   [4-stroke]

        **Why this formula?**
        Torque is defined as T = W / (2π) per revolution.  In a 4-stroke
        engine, one complete thermodynamic cycle spans 2 revolutions, so the
        work per revolution is W_cycle / 2.  Substituting W_cycle = BMEP·V_d
        and W_rev = W_cycle/2:  T = BMEP·V_d / (4π).

        Parameters
        ----------
        bmep               : brake mean effective pressure [Pa]
        total_displacement : V_d × n_cylinders [m³]
        strokes            : strokes per cycle (default 4)

        Returns
        -------
        float – torque [N·m]
        """
        return bmep * total_displacement / (2.0 * np.pi * (strokes / 2))

    @staticmethod
    def power_watts(torque_nm: float, rpm: float) -> float:
        """
        Shaft power from torque and rotational speed.

        P = T · ω = T · 2π · N / 60

        **Why this formula?**
        Power is the rate of doing work.  For rotary motion P = τ·ω where
        ω = 2π·N/60 converts RPM to rad/s.  This is the fundamental
        relationship between torque (effort) and power (rate).

        Parameters
        ----------
        torque_nm : torque [N·m]
        rpm       : engine speed [rev/min]

        Returns
        -------
        float – brake power [W]
        """
        omega = 2.0 * np.pi * rpm / 60.0
        return torque_nm * omega

    @staticmethod
    def power_hp(torque_nm: float, rpm: float) -> float:
        """
        Shaft power in horsepower.

        HP = P_watts / 745.7

        **Why this formula?**
        One mechanical horsepower = 745.699872 W (James Watt's definition,
        based on lifting 33,000 lb·ft per minute).  Converting watts to
        horsepower allows direct comparison with manufacturer specifications.

        Parameters
        ----------
        torque_nm : torque [N·m]
        rpm       : engine speed [rev/min]

        Returns
        -------
        float – brake power [hp]
        """
        return EnginePhysics.power_watts(torque_nm, rpm) / 745.7

    # ── Full cycle P-V data ────────────────────────────────────────────────────

    @staticmethod
    def full_otto_cycle_pv(
        bore: float,
        stroke: float,
        cr: float,
        rod_length: float,
        p_intake: float = P_ATM,
        t_intake: float = T_AMB,
        q_in: float = 600.0,
        gamma: float = GAMMA,
        n_points: int = 720,
    ) -> dict:
        """
        Compute the full P-V dataset for one 4-stroke Otto cycle.

        Returns a dictionary with arrays for crank angle, cylinder volume,
        cylinder pressure, gas temperature, piston speed, and labels for
        each stroke.  This is the primary data source for the P–V diagram
        and the animation.

        The cycle is divided into four strokes:
        0–π  : **Intake**  – isobaric intake at P_atm, volume increases BDC→TDC
        π–2π : **Compression** – adiabatic compression, volume decreases BDC→TDC
        2π   : **Combustion** – instantaneous constant-volume heat addition
        2π–3π: **Power** – adiabatic expansion, volume increases TDC→BDC
        3π–4π: **Exhaust** – isobaric exhaust at P_atm, volume decreases BDC→TDC

        Parameters
        ----------
        bore       : bore diameter [m]
        stroke     : piston stroke [m]
        cr         : compression ratio
        rod_length : connecting rod length [m]
        p_intake   : intake pressure [Pa]
        t_intake   : intake temperature [K]
        q_in       : heat released per cycle per cylinder [J]
        gamma      : ratio of specific heats
        n_points   : number of angular sample points (default 720 = 0.5°/step)

        Returns
        -------
        dict with keys:
            'theta'    – crank angle array [rad], length n_points
            'volume'   – cylinder volume [m³]
            'pressure' – cylinder pressure [Pa]
            'temperature' – gas temperature [K]
            'piston_speed' – instantaneous piston speed [m/s]
            'stroke_labels' – list of (start_idx, end_idx, name) tuples
            'state_points' – dict with P, V, T at states 1–4
        """
        r = stroke / 2.0
        v_d = EnginePhysics.displacement_volume(bore, stroke)
        v_c = EnginePhysics.clearance_volume(v_d, cr)
        v_bdc = v_d + v_c   # maximum volume (piston at BDC)
        v_tdc = v_c          # minimum volume (piston at TDC)

        theta = np.linspace(0.0, 4.0 * np.pi, n_points)
        volume = EnginePhysics.cylinder_volume(theta, bore, r, rod_length, v_c)
        pressure = np.zeros(n_points)
        temperature = np.zeros(n_points)

        # ── State 1: BDC at end of intake stroke (start of compression) ─────
        # Compute trapped air mass for thermodynamic calculations
        mass_air = EnginePhysics.trapped_air_mass(v_d, p_intake, t_intake)
        R_s = 287.0  # specific gas constant for air [J/(kg·K)]

        p1 = p_intake
        t1 = t_intake
        v1 = v_bdc

        # ── State 2: TDC at end of compression ──────────────────────────────
        p2 = EnginePhysics.adiabatic_pressure(p1, v1, v_tdc, gamma)
        t2 = EnginePhysics.adiabatic_temperature(t1, v1, v_tdc, gamma)
        v2 = v_tdc

        # ── State 3: TDC immediately after combustion ────────────────────────
        t3 = EnginePhysics.combustion_temperature(t2, q_in, mass_air)
        p3 = EnginePhysics.ideal_gas_pressure(mass_air, R_s, t3, v_tdc)
        v3 = v_tdc

        # ── State 4: BDC at end of power stroke ──────────────────────────────
        p4 = EnginePhysics.adiabatic_pressure(p3, v3, v_bdc, gamma)
        t4 = EnginePhysics.adiabatic_temperature(t3, v3, v_bdc, gamma)

        # ── Fill arrays stroke by stroke ──────────────────────────────────────
        # Stroke index boundaries (approximate quarter-splits on 0–4π)
        half = n_points // 2
        quarter = n_points // 4
        three_quarter = 3 * quarter

        for i, th in enumerate(theta):
            v = volume[i]
            if i < quarter:
                # Intake 0→π: isobaric at p_intake
                pressure[i] = p_intake
                temperature[i] = t_intake
            elif i < half:
                # Compression π→2π: adiabatic from (v_bdc, p1) upward
                pressure[i] = EnginePhysics.adiabatic_pressure(p1, v1, v, gamma)
                temperature[i] = EnginePhysics.adiabatic_temperature(t1, v1, v, gamma)
            elif i < three_quarter:
                # Power 2π→3π: adiabatic expansion from (v_tdc, p3) downward
                pressure[i] = EnginePhysics.adiabatic_pressure(p3, v3, v, gamma)
                temperature[i] = EnginePhysics.adiabatic_temperature(t3, v3, v, gamma)
            else:
                # Exhaust 3π→4π: isobaric at p_intake
                pressure[i] = p_intake
                temperature[i] = t_intake

        # Combustion spike: at the transition between compression and power
        pressure[half] = p3
        temperature[half] = t3

        # ── Piston speed ──────────────────────────────────────────────────────
        # omega is computed for 1 RPM; the GUI scales by actual RPM
        omega_unit = 2.0 * np.pi / 60.0  # rad/s at 1 RPM
        piston_speed = EnginePhysics.instantaneous_piston_speed(
            theta, omega_unit, r, rod_length
        )

        state_points = {
            1: {"P": p1, "V": v1, "T": t1, "label": "State 1 – BDC (end intake)"},
            2: {"P": p2, "V": v2, "T": t2, "label": "State 2 – TDC (end compression)"},
            3: {"P": p3, "V": v3, "T": t3, "label": "State 3 – TDC (post-combustion)"},
            4: {"P": p4, "V": v_bdc, "T": t4, "label": "State 4 – BDC (end power)"},
        }

        stroke_labels = [
            (0, quarter,        "Intake"),
            (quarter, half,     "Compression"),
            (half, three_quarter, "Power"),
            (three_quarter, n_points - 1, "Exhaust"),
        ]

        return {
            "theta": theta,
            "volume": volume,
            "pressure": pressure,
            "temperature": temperature,
            "piston_speed": piston_speed,
            "stroke_labels": stroke_labels,
            "state_points": state_points,
        }

    # ── Formula registry (used by the Learning Mode sidebar) ──────────────────

    FORMULA_REGISTRY: dict[str, dict] = {
        "Intake": {
            "name": "Isobaric Intake",
            "formula": "P = P_atm  (constant pressure intake)",
            "latex":   "P = P_{\\mathrm{atm}}",
            "explanation": (
                "During the intake stroke the piston descends from TDC to BDC while the "
                "inlet valve is open.  The pressure is approximately atmospheric because "
                "the cylinder communicates with the intake manifold.  Volume increases "
                "linearly with piston travel per x(θ)."
            ),
        },
        "Compression": {
            "name": "Adiabatic Compression",
            "formula": "P₂ = P₁·(V₁/V₂)^γ",
            "latex":   "P_2 = P_1 \\left(\\frac{V_1}{V_2}\\right)^{\\gamma}",
            "explanation": (
                "Both valves are closed and the piston ascends.  The process is modelled "
                "as reversible and adiabatic (isentropic): PV^γ = const.  Temperature "
                "rises to T₂ = T₁·(V₁/V₂)^(γ−1), which can reach 600–700 K."
            ),
        },
        "Combustion": {
            "name": "Constant-Volume Heat Addition",
            "formula": "T₃ = T₂ + Q_in / (m·c_v);  P₃ = m·R_s·T₃ / V_TDC",
            "latex":   "T_3 = T_2 + \\frac{Q_{\\rm in}}{m\\,c_v}",
            "explanation": (
                "The spark fires at TDC.  The ideal Otto cycle assumes instantaneous "
                "combustion at constant volume (no piston movement).  Heat Q_in raises "
                "the temperature from T₂ to T₃, and the ideal gas law gives the peak "
                "pressure P₃.  In reality combustion takes ~20–40° of crank rotation."
            ),
        },
        "Power": {
            "name": "Adiabatic Expansion (Power Stroke)",
            "formula": "P = P₃·(V₃/V)^γ",
            "latex":   "P = P_3 \\left(\\frac{V_3}{V}\\right)^{\\gamma}",
            "explanation": (
                "Hot gases push the piston from TDC to BDC.  Like compression, this is "
                "modelled as isentropic: PV^γ = const.  The pressure and temperature "
                "both fall as the gas expands, converting thermal energy to shaft work."
            ),
        },
        "Exhaust": {
            "name": "Isobaric Exhaust",
            "formula": "P = P_atm  (constant pressure exhaust)",
            "latex":   "P = P_{\\mathrm{atm}}",
            "explanation": (
                "The exhaust valve opens near BDC and the piston rises, pushing burnt "
                "gases out at approximately atmospheric pressure.  The cycle then "
                "repeats from the intake stroke."
            ),
        },
        "Kinematics": {
            "name": "Slider-Crank Piston Position",
            "formula": "x(θ) = r·cosθ + √(l²−r²sin²θ)",
            "latex":   "x(\\theta) = r\\cos\\theta + \\sqrt{l^2 - r^2\\sin^2\\theta}",
            "explanation": (
                "The piston pin position is the sum of the crank arm projection "
                "(r·cosθ) and the connecting-rod projection onto the cylinder axis "
                "(Pythagorean theorem).  Differentiating with respect to time gives "
                "instantaneous piston speed; differentiating again gives acceleration."
            ),
        },
        "Performance": {
            "name": "BMEP, Torque & Power",
            "formula": "BMEP = W_net/V_d · 2;  T = BMEP·V_d/(4π);  P = T·ω",
            "latex":   "\\mathrm{BMEP} = \\frac{2\\,W_{\\rm net}}{V_d},\\quad T = \\frac{\\mathrm{BMEP}\\cdot V_d}{4\\pi}",
            "explanation": (
                "BMEP normalises net work over displacement for easy comparison between "
                "engines.  Torque follows directly from BMEP and displacement.  Power "
                "(watts) = torque × angular velocity; divide by 745.7 to get horsepower."
            ),
        },
    }
