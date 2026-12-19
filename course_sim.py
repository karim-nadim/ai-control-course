"""
course_sim.py - simulators for the elective
"AI-Driven Control and Adaptive Manufacturing Systems" (GUC).

This one file contains everything the tutorials need:

  * HotEnd        - a 3D-printer / extruder hot end (thermal process)
  * ConveyorDrive - a belt conveyor driven by a DC motor (motion process)
  * PID           - a discrete PID controller with output limits and anti-windup
  * GainScheduledController - a PID whose gains are set from a scheduling signal
  * run_closed_loop - runs a plant and a controller together, returns a DataFrame
  * metrics       - IAE, ITAE, overshoot, settling time, rise time

Both plants have the same interface, so one controller works on both:

    plant.reset(seed=None, **conditions)   # start a new experiment
    plant.apply_input(u)                   # set heater % or motor voltage
    plant.step()                           # move time forward by plant.dt
    plant.read_sensor()                    # noisy measurement of the output
    plant.dt, plant.t, plant.u_min, plant.u_max

IMPORTANT: these are simplified textbook models with illustrative parameter
values. They are not models of a specific commercial printer or conveyor.

Textbook references (codes as in the course outline):
  [SEMD] Seborg et al., Process Dynamics and Control, 4th ed. - Ch. 2 (energy
         balances), Ch. 7 (first-order-plus-dead-time models).
  [NISE] Nise, Control Systems Engineering, 8th ed. - Sec. 2.7 (gears and
         reflected inertia), Sec. 2.8 (armature-controlled DC motor).
  [FBS]  Astrom & Murray, Feedback Systems, 2nd ed. - Ch. 11 (PID,
         integrator windup, implementation).
  [AW]   Astrom & Wittenmark, Adaptive Control, 2nd ed. - Ch. 9 (gain
         scheduling).

Only numpy and pandas are needed. Works on the free Google Colab tier.
"""

import math
from collections import deque

import numpy as np
import pandas as pd

__version__ = "0.1.0"

GRAVITY_M_S2 = 9.81

__all__ = [
    "HotEnd", "ConveyorDrive", "PID", "GainScheduledController",
    "run_closed_loop", "iae", "itae", "overshoot_pct", "settling_time_s",
    "rise_time_s", "step_metrics", "__version__",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _rk4_step(deriv, x, dt):
    """One fixed-step Runge-Kutta (4th order) step for a list of floats.

    deriv(x) must return a list with the same length as x.
    """
    k1 = deriv(x)
    k2 = deriv([xi + 0.5 * dt * ki for xi, ki in zip(x, k1)])
    k3 = deriv([xi + 0.5 * dt * ki for xi, ki in zip(x, k2)])
    k4 = deriv([xi + dt * ki for xi, ki in zip(x, k3)])
    return [xi + dt / 6.0 * (a + 2.0 * b + 2.0 * c + d)
            for xi, a, b, c, d in zip(x, k1, k2, k3, k4)]


def _check_number(value, name):
    """Raise a friendly error if value is not a real number."""
    if value is Ellipsis or value is None:
        raise ValueError(
            f"{name} has no value yet (it is {value!r}). "
            "Did you forget to fill in a TODO?")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, but got {value!r}.") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, but got {value!r}.")
    return value


# ---------------------------------------------------------------------------
# Base class with the common interface
# ---------------------------------------------------------------------------

class _Plant:
    """Common code for both plants. Students use the subclasses."""

    name = "plant"
    output_name = "output"
    output_unit = ""
    input_name = "input"
    input_unit = ""
    DEFAULT_SEED = 0

    def __init__(self, dt, u_min, u_max):
        self.dt = float(dt)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.t = 0.0
        self._u = 0.0
        self._rng = np.random.default_rng(self.DEFAULT_SEED)

    # -- interface ---------------------------------------------------------
    def apply_input(self, u):
        """Set the input for the next step. Values outside
        [u_min, u_max] are clipped (actuator saturation)."""
        u = _check_number(u, "u")
        self._u = min(max(u, self.u_min), self.u_max)
        return self._u

    @property
    def u_applied(self):
        """The input after saturation (what the actuator really gives)."""
        return self._u

    def _new_rng(self, seed):
        if seed is None:
            seed = self.DEFAULT_SEED
        self.seed = seed
        self._rng = np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Plant 1: 3D-printer hot end
# ---------------------------------------------------------------------------

class HotEnd(_Plant):
    """3D-printer / extruder hot end: heater block, nozzle and thermistor.

    Model (lumped energy balance, modelling principles of [SEMD] Ch. 2):

        C * dT/dt = P_heater(t - theta) - G(T) * (1 + f_fan * fan) * (T - T_amb)
        tau_s * dT_s/dt = T - T_s                      (thermistor lag)
        measured = T_s + noise

    with
        P_heater = heater_max_W * u / 100,   u = heater command in % (0-100)
        G(T)     = G0 * (1 + alpha * (T - T_amb))   heat-loss coefficient, W/K

    G(T) grows with temperature (radiation and natural convection both grow
    with temperature). Because of this, the process gain K and the time
    constant tau are smaller at high temperature than at low temperature.
    theta is a small dead time (heat needs time to reach the block from the
    heater cartridge). The cooling fan (on/off) increases the heat loss.

    Parameter values are ILLUSTRATIVE, chosen to have realistic orders of
    magnitude for a hobby FDM hot end (40 W cartridge heater, aluminium
    heater block, brass nozzle). They are not from a specific product.

    Conditions accepted by reset():
        temp_C       starting block (and sensor) temperature, default ambient
        heater_pct   starting heater command (also fills the dead-time buffer)
        fan_on       starting fan state, default False
        ambient_C    ambient temperature, default 25
    """

    name = "hot end"
    output_name = "nozzle temperature"
    output_unit = "degC"
    input_name = "heater command"
    input_unit = "%"

    DEFAULTS = dict(
        dt_s=0.1,                  # sample time of sensor and controller
        heat_capacity_J_K=12.0,    # C: block + nozzle + cartridge
        heater_max_W=40.0,         # cartridge heater power at 100 %
        ambient_C=25.0,            # room temperature
        loss_coeff_W_K=0.05,       # G0: heat-loss coefficient near ambient
        loss_temp_coeff_1_K=0.004,  # alpha: growth of G with temperature
        fan_loss_factor=0.35,      # fan on -> heat loss 35 % larger
        sensor_tau_s=3.0,          # thermistor time constant
        dead_time_s=1.0,           # heater-to-block transport delay
        noise_std_C=0.3,           # measurement noise (standard deviation)
    )

    def __init__(self, **params):
        unknown = set(params) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown HotEnd parameter(s): {sorted(unknown)}")
        p = dict(self.DEFAULTS)
        p.update(params)
        self.params = p
        super().__init__(dt=p["dt_s"], u_min=0.0, u_max=100.0)
        self.reset()

    # -- physics -----------------------------------------------------------
    def loss_coeff_W_K(self, temp_C, fan_on=None):
        """Heat-loss coefficient G(T)*(1 + f_fan*fan) in W/K."""
        p = self.params
        if fan_on is None:
            fan_on = self.fan_on
        g = p["loss_coeff_W_K"] * (1.0 + p["loss_temp_coeff_1_K"] * (temp_C - self.ambient_C))
        return g * (1.0 + p["fan_loss_factor"] * (1.0 if fan_on else 0.0))

    def heat_loss_W(self, temp_C, fan_on=None):
        """Heat lost to the surroundings at block temperature temp_C, in W."""
        return self.loss_coeff_W_K(temp_C, fan_on) * (temp_C - self.ambient_C)

    def _deriv(self, x, heater_W):
        temp_C, sensor_C = x
        p = self.params
        dtemp = (heater_W - self.heat_loss_W(temp_C)) / p["heat_capacity_J_K"]
        dsensor = (temp_C - sensor_C) / p["sensor_tau_s"]
        return [dtemp, dsensor]

    # -- steady state and linearisation (useful for checks) ----------------
    def steady_state_temp_C(self, heater_pct, fan_on=False):
        """Temperature at which heater power equals heat loss (exact)."""
        p = self.params
        power_W = p["heater_max_W"] * min(max(heater_pct, 0.0), 100.0) / 100.0
        g0 = p["loss_coeff_W_K"] * (1.0 + p["fan_loss_factor"] * (1.0 if fan_on else 0.0))
        a = g0 * p["loss_temp_coeff_1_K"]
        # a*dT^2 + g0*dT - P = 0, with dT = T - T_amb >= 0
        if a == 0:
            d_temp = power_W / g0
        else:
            d_temp = (-g0 + math.sqrt(g0 * g0 + 4.0 * a * power_W)) / (2.0 * a)
        return self.ambient_C + d_temp

    def heater_pct_for_temp(self, temp_C, fan_on=False):
        """Heater command (%) that holds the block at temp_C (steady state)."""
        p = self.params
        return 100.0 * self.heat_loss_W(temp_C, fan_on) / p["heater_max_W"]

    def linear_model(self, temp_C, fan_on=False):
        """Local first-order model around temp_C (linearisation).

        Returns (K_C_per_pct, tau_s): process gain in degC per % heater and
        time constant in s of the heater block. The sensor lag and dead
        time are not included.
        """
        p = self.params
        g0 = p["loss_coeff_W_K"] * (1.0 + p["fan_loss_factor"] * (1.0 if fan_on else 0.0))
        d_temp = temp_C - self.ambient_C
        dloss_dT = g0 * (1.0 + 2.0 * p["loss_temp_coeff_1_K"] * d_temp)
        K = (p["heater_max_W"] / 100.0) / dloss_dT
        tau = p["heat_capacity_J_K"] / dloss_dT
        return K, tau

    # -- interface ---------------------------------------------------------
    def reset(self, seed=None, temp_C=None, heater_pct=0.0, fan_on=False, ambient_C=None):
        """Start a new experiment. Same seed -> same noise -> same results."""
        p = self.params
        self._new_rng(seed)
        self.t = 0.0
        self.ambient_C = float(p["ambient_C"] if ambient_C is None else ambient_C)
        start_C = self.ambient_C if temp_C is None else float(temp_C)
        self.temp_C = start_C
        self.sensor_temp_C = start_C
        self.fan_on = bool(fan_on)
        self._u = min(max(float(heater_pct), self.u_min), self.u_max)
        n_delay = int(round(p["dead_time_s"] / self.dt))
        self._delay = deque([self._u] * n_delay)
        self._heater_now_pct = self._u
        self._measure()
        return self

    def set_fan(self, on):
        """Switch the cooling fan on (True) or off (False)."""
        self.fan_on = bool(on)

    def step(self):
        """Advance the simulation by dt seconds."""
        if self._delay:
            self._delay.append(self._u)
            self._heater_now_pct = self._delay.popleft()
        else:
            self._heater_now_pct = self._u
        heater_W = self.params["heater_max_W"] * self._heater_now_pct / 100.0
        self.temp_C, self.sensor_temp_C = _rk4_step(
            lambda x: self._deriv(x, heater_W), [self.temp_C, self.sensor_temp_C], self.dt)
        self.t += self.dt
        self._measure()

    def _measure(self):
        self._measured = self.sensor_temp_C + self.params["noise_std_C"] * self._rng.standard_normal()

    def read_sensor(self):
        """Measured nozzle temperature in degC (thermistor, with noise)."""
        return self._measured

    def measured_clean(self):
        """Sensor value without random noise (used for performance metrics)."""
        return self.sensor_temp_C

    def get_state(self):
        """Key internal states for logging."""
        return {
            "temp_C": self.temp_C,
            "sensor_temp_C": self.sensor_temp_C,
            "heater_W": self.params["heater_max_W"] * self._heater_now_pct / 100.0,
            "fan_on": self.fan_on,
        }


# ---------------------------------------------------------------------------
# Plant 2: conveyor drive (armature-controlled DC motor)
# ---------------------------------------------------------------------------

class ConveyorDrive(_Plant):
    """Belt conveyor driven by an armature-controlled DC motor and a gearbox.

    Motor model ([NISE] Sec. 2.8), all quantities on the MOTOR shaft:

        L * di/dt       = V - R*i - Kb*w
        J_total * dw/dt = Kt*i - B*w - T_load - T_coulomb * tanh(w / w_s)

    i = armature current (A), w = motor speed (rad/s), V = voltage (V).
    tanh(w/w_s) is a smooth version of sign(w), so Coulomb friction always
    opposes motion without numerical chattering at w = 0.

    Gearbox and belt (reflected inertia, [NISE] Sec. 2.7). With gear ratio
    N = (motor speed / drum speed) and drum radius r:

        J_total = J_motor + J_gearbox
                  + ( J_drums + (m_belt + m_load) * r**2 ) / N**2

    A mass m moving with the belt at speed v = w*r/N stores the same kinetic
    energy as an inertia m*r**2 on the drum shaft, which is J/N**2 on the
    motor shaft.

    Coulomb friction (motor side) has a bearing part and a belt part
    (rolling resistance of the loaded belt):

        T_coulomb = T_bearing + mu_roll * (m_belt + m_load) * g * r / N

    So a heavier load increases BOTH the inertia and the friction.

    Belt speed:  v_belt = w * r / N   (m/s)

    Sensors: speed (encoder, noise) and armature current (noise).
    Actuator: voltage limited to +/- supply_V.

    Faults (for Week 7), added with add_fault():
        "bearing_wear": bearing friction (viscous and Coulomb) grows as
                        1 + rate_per_s * (t - start_s), up to max_factor
        "jam":          extra load torque torque_Nm from start_s (to end_s)
        "sensor_bias":  speed sensor reads bias_rad_s too high from start_s

    Parameter values are ILLUSTRATIVE: a 24 V brushed gear-motor driving a
    small belt conveyor (about 0.4 m/s belt speed). Nominal load 20 kg;
    the load can go from 0 (empty) to 3 x nominal (60 kg).

    Conditions accepted by reset():
        load_kg      load mass on the belt, default 0 (empty)
        speed_rad_s  starting motor speed, default 0 (at rest)
        current_A    starting current; default: steady-state value for
                     speed_rad_s and load_kg
    """

    name = "conveyor drive"
    output_name = "motor speed"
    output_unit = "rad/s"
    input_name = "motor voltage"
    input_unit = "V"

    DEFAULTS = dict(
        dt_s=0.001,                    # sample time (1 kHz speed loop)
        supply_V=24.0,                 # voltage limit (+/-)
        resistance_ohm=1.2,            # R, armature resistance
        inductance_H=0.003,            # L, armature inductance
        torque_const_Nm_A=0.07,        # Kt
        backemf_const_V_s_rad=0.07,    # Kb (equal to Kt in SI units)
        motor_inertia_kg_m2=1.2e-4,    # rotor inertia
        gearbox_inertia_kg_m2=2.0e-5,  # gearbox inertia seen at motor shaft
        viscous_Nm_s_rad=2.0e-5,       # B, viscous friction (bearings)
        bearing_coulomb_Nm=0.01,       # Coulomb friction of motor/bearings
        friction_smoothing_rad_s=0.5,  # w_s in tanh(w / w_s)
        gear_ratio=15.0,               # N = motor speed / drum speed
        drum_radius_m=0.04,            # r
        drums_inertia_kg_m2=2.4e-3,    # both drums, on the drum shaft
        belt_mass_kg=3.0,
        nominal_load_kg=20.0,
        max_load_factor=3.0,           # load can go up to 3 x nominal
        rolling_friction_coeff=0.05,   # mu_roll of the loaded belt
        speed_noise_std_rad_s=0.3,     # speed sensor noise
        current_noise_std_A=0.05,      # current sensor noise
    )

    def __init__(self, **params):
        unknown = set(params) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown ConveyorDrive parameter(s): {sorted(unknown)}")
        p = dict(self.DEFAULTS)
        p.update(params)
        self.params = p
        super().__init__(dt=p["dt_s"], u_min=-p["supply_V"], u_max=p["supply_V"])
        self.reset()

    # -- load-dependent quantities -----------------------------------------
    @property
    def max_load_kg(self):
        return self.params["max_load_factor"] * self.params["nominal_load_kg"]

    def total_inertia_kg_m2(self, load_kg=None):
        """J_total on the motor shaft for a given load mass (kg)."""
        p = self.params
        if load_kg is None:
            load_kg = self.load_kg
        r, N = p["drum_radius_m"], p["gear_ratio"]
        return (p["motor_inertia_kg_m2"] + p["gearbox_inertia_kg_m2"]
                + (p["drums_inertia_kg_m2"] + (p["belt_mass_kg"] + load_kg) * r * r) / (N * N))

    def coulomb_friction_Nm(self, load_kg=None, friction_factor=1.0):
        """Coulomb friction torque on the motor shaft (N*m)."""
        p = self.params
        if load_kg is None:
            load_kg = self.load_kg
        belt = (p["rolling_friction_coeff"] * (p["belt_mass_kg"] + load_kg)
                * GRAVITY_M_S2 * p["drum_radius_m"] / p["gear_ratio"])
        return p["bearing_coulomb_Nm"] * friction_factor + belt

    def steady_state_speed_rad_s(self, voltage_V, load_kg=None, load_torque_Nm=0.0):
        """Analytic steady-state speed for a constant voltage (forward motion).

        Setting di/dt = 0 and dw/dt = 0 (and tanh -> 1 for w >> w_s):
            w = (Kt*V/R - T_coulomb - T_load) / (B + Kt*Kb/R)
        """
        p = self.params
        R, Kt, Kb, B = (p["resistance_ohm"], p["torque_const_Nm_A"],
                        p["backemf_const_V_s_rad"], p["viscous_Nm_s_rad"])
        w = (Kt * voltage_V / R - self.coulomb_friction_Nm(load_kg) - load_torque_Nm) / (B + Kt * Kb / R)
        return max(w, 0.0)

    def steady_state_current_A(self, speed_rad_s, load_kg=None, load_torque_Nm=0.0):
        """Current needed to hold a constant forward speed (no faults)."""
        p = self.params
        torque = (p["viscous_Nm_s_rad"] * speed_rad_s
                  + self.coulomb_friction_Nm(load_kg) * math.tanh(speed_rad_s / p["friction_smoothing_rad_s"])
                  + load_torque_Nm)
        return torque / p["torque_const_Nm_A"]

    def voltage_for_speed_V(self, speed_rad_s, load_kg=None):
        """Voltage that holds a constant speed (steady state, no faults)."""
        p = self.params
        i = self.steady_state_current_A(speed_rad_s, load_kg)
        return p["resistance_ohm"] * i + p["backemf_const_V_s_rad"] * speed_rad_s

    # -- faults --------------------------------------------------------------
    def add_fault(self, kind, start_s, **kwargs):
        """Add a fault that starts at time start_s (seconds).

        kind="bearing_wear", rate_per_s=..., max_factor=10
        kind="jam",          torque_Nm=..., end_s=None
        kind="sensor_bias",  bias_rad_s=...
        """
        allowed = {"bearing_wear": {"rate_per_s", "max_factor"},
                   "jam": {"torque_Nm", "end_s"},
                   "sensor_bias": {"bias_rad_s"}}
        if kind not in allowed:
            raise ValueError(f"Unknown fault kind {kind!r}. Use one of {sorted(allowed)}.")
        extra = set(kwargs) - allowed[kind]
        if extra:
            raise ValueError(f"Unknown argument(s) for {kind!r}: {sorted(extra)}")
        fault = {"kind": kind, "start_s": float(start_s)}
        fault.update(kwargs)
        self.faults.append(fault)
        return fault

    def clear_faults(self):
        self.faults = []

    def _fault_values(self, t):
        """Return (friction_factor, load_torque_Nm, bias_rad_s) at time t."""
        friction_factor, jam_Nm, bias = 1.0, 0.0, 0.0
        for f in self.faults:
            if t < f["start_s"]:
                continue
            if f["kind"] == "bearing_wear":
                factor = 1.0 + f.get("rate_per_s", 0.0) * (t - f["start_s"])
                friction_factor *= min(factor, f.get("max_factor", 10.0))
            elif f["kind"] == "jam":
                end = f.get("end_s")
                if end is None or t < end:
                    jam_Nm += f.get("torque_Nm", 0.0)
            elif f["kind"] == "sensor_bias":
                bias += f.get("bias_rad_s", 0.0)
        return friction_factor, jam_Nm, bias

    # -- physics -------------------------------------------------------------
    def _deriv(self, x, voltage_V, J, B, T_c, T_load):
        i, w = x
        p = self.params
        di = (voltage_V - p["resistance_ohm"] * i - p["backemf_const_V_s_rad"] * w) / p["inductance_H"]
        dw = (p["torque_const_Nm_A"] * i - B * w - T_load
              - T_c * math.tanh(w / p["friction_smoothing_rad_s"])) / J
        return [di, dw]

    # -- interface -----------------------------------------------------------
    def reset(self, seed=None, load_kg=0.0, speed_rad_s=0.0, current_A=None):
        """Start a new experiment. Removes all faults.
        Same seed -> same noise -> same results."""
        self._new_rng(seed)
        self.t = 0.0
        self.faults = []
        self.set_load(load_kg)
        self.speed_rad_s = float(speed_rad_s)
        if current_A is None:
            current_A = self.steady_state_current_A(self.speed_rad_s, self.load_kg)
        self.current_A = float(current_A)
        self._u = 0.0
        self._measure()
        return self

    def set_load(self, load_kg):
        """Change the load mass on the belt (kg). Can be called during a run.
        The speed does not jump; the new inertia and friction act from now on."""
        load_kg = _check_number(load_kg, "load_kg")
        if not 0.0 <= load_kg <= self.max_load_kg + 1e-9:
            raise ValueError(f"load_kg must be between 0 and {self.max_load_kg:g} kg, got {load_kg:g}.")
        self.load_kg = load_kg

    def step(self):
        """Advance the simulation by dt seconds (one RK4 step)."""
        p = self.params
        ff, jam_Nm, _ = self._fault_values(self.t)
        J = self.total_inertia_kg_m2()
        B = p["viscous_Nm_s_rad"] * ff
        T_c = self.coulomb_friction_Nm(friction_factor=ff)
        V = self._u
        self.current_A, self.speed_rad_s = _rk4_step(
            lambda x: self._deriv(x, V, J, B, T_c, jam_Nm),
            [self.current_A, self.speed_rad_s], self.dt)
        self.t += self.dt
        self._measure()

    def _measure(self):
        p = self.params
        _, _, bias = self._fault_values(self.t)
        self._speed_clean = self.speed_rad_s + bias
        self._speed_meas = self._speed_clean + p["speed_noise_std_rad_s"] * self._rng.standard_normal()
        self._current_meas = self.current_A + p["current_noise_std_A"] * self._rng.standard_normal()

    def read_sensor(self):
        """Measured motor speed in rad/s (encoder, with noise)."""
        return self._speed_meas

    def read_current_A(self):
        """Measured armature current in A (with noise)."""
        return self._current_meas

    def measured_clean(self):
        """Speed sensor value without random noise (bias included)."""
        return self._speed_clean

    def get_state(self):
        """Key internal states for logging."""
        p = self.params
        ff, jam_Nm, _ = self._fault_values(self.t)
        return {
            "speed_rad_s": self.speed_rad_s,
            "current_A": self.current_A,
            "current_meas_A": self._current_meas,
            "belt_speed_m_s": self.speed_rad_s * p["drum_radius_m"] / p["gear_ratio"],
            "load_kg": self.load_kg,
            "friction_factor": ff,
            "jam_torque_Nm": jam_Nm,
        }


# ---------------------------------------------------------------------------
# PID controller
# ---------------------------------------------------------------------------

class PID:
    """Discrete PID controller, parallel form ([FBS] Ch. 11).

        u = Kp*e + I + D,        e = setpoint - measurement
        I[k+1] = I[k] + Ki*dt*e[k]                    (integral part)
        D = -Kd * d(measurement)/dt, filtered         (derivative on measurement)
        u is clipped to [u_min, u_max]

    The derivative acts on the measurement (not the error), so a setpoint
    step does not cause a large "derivative kick". It is low-pass filtered
    with time constant Tf = Kd / (Kp * N).

    Anti-windup options (antiwindup=...):
      "clamping"  (default) conditional integration: the integral is frozen
                  while the output is saturated AND the error would push it
                  further into saturation.
      "backcalc"  back-calculation (tracking), the scheme drawn in [FBS]
                  Ch. 11: I += Ki*dt*e + dt/Tt*(u - v), Tt = tracking time.
      None        no anti-windup (to show windup).

    The integral part I is stored directly (not the integral of the error),
    so changing Ki during a run does not make the output jump (bumpless
    gain change, needed for gain scheduling).

    Units: if e is in rad/s and u in V, then Kp is in V/(rad/s),
    Ki in V/rad (= V/(rad/s)/s), Kd in V*s/(rad/s).
    """

    def __init__(self, Kp, Ki=0.0, Kd=0.0, dt=None, u_min=-math.inf, u_max=math.inf,
                 antiwindup="clamping", deriv_filter_N=10.0, tracking_time_s=None):
        if dt is None:
            raise ValueError("PID needs the sample time dt (use dt=plant.dt).")
        self.dt = _check_number(dt, "dt")
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if antiwindup not in ("clamping", "backcalc", None):
            raise ValueError('antiwindup must be "clamping", "backcalc" or None.')
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        if self.u_min >= self.u_max:
            raise ValueError("u_min must be smaller than u_max.")
        self.antiwindup = antiwindup
        self.deriv_filter_N = float(deriv_filter_N)
        self.tracking_time_s = tracking_time_s
        self.Kp = _check_number(Kp, "Kp")
        self.Ki = _check_number(Ki, "Ki")
        self.Kd = _check_number(Kd, "Kd")
        self.set_gains()
        self.reset()

    def set_gains(self, Kp=None, Ki=None, Kd=None):
        """Change one or more gains. The integral part is kept (bumpless)."""
        if Kp is not None:
            self.Kp = _check_number(Kp, "Kp")
        if Ki is not None:
            self.Ki = _check_number(Ki, "Ki")
        if Kd is not None:
            self.Kd = _check_number(Kd, "Kd")
        for name in ("Kp", "Ki", "Kd"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative (got {getattr(self, name)}).")

    def reset(self, integral=0.0):
        """Clear the controller memory. integral sets the starting I part
        (use it for a bumpless start from a known steady state)."""
        self.I = float(integral)
        self.D = 0.0
        self._y_prev = None
        self.P = 0.0
        self.v = 0.0      # output before saturation
        self.u = 0.0      # output after saturation

    def update(self, setpoint, measurement):
        """Compute the new control output from setpoint and measurement."""
        h = self.dt
        e = setpoint - measurement
        # proportional part
        self.P = self.Kp * e
        # derivative part on the measurement, with a first-order filter
        if self.Kd > 0 and self._y_prev is not None:
            Tf = self.Kd / (self.Kp * self.deriv_filter_N) if self.Kp > 0 else 10.0 * h
            self.D = (Tf * self.D - self.Kd * (measurement - self._y_prev)) / (Tf + h)
        elif self.Kd == 0:
            self.D = 0.0
        self._y_prev = measurement
        # output, then saturation
        self.v = self.P + self.I + self.D
        self.u = min(max(self.v, self.u_min), self.u_max)
        # integral update for the next step
        if self.antiwindup == "clamping":
            pushing_up = self.v > self.u_max and e > 0
            pushing_down = self.v < self.u_min and e < 0
            if not (pushing_up or pushing_down):
                self.I += self.Ki * h * e
        elif self.antiwindup == "backcalc":
            if self.tracking_time_s is not None:
                Tt = self.tracking_time_s
            elif self.Ki > 0:
                Tt = max(self.Kp / self.Ki, h)     # Tt = Ti for a PI controller
            else:
                Tt = 1.0
            self.I += self.Ki * h * e + h / Tt * (self.u - self.v)
        else:
            self.I += self.Ki * h * e
        return self.u

    def __call__(self, setpoint, measurement):
        return self.update(setpoint, measurement)

    def __repr__(self):
        return (f"PID(Kp={self.Kp:.4g}, Ki={self.Ki:.4g}, Kd={self.Kd:.4g}, "
                f"dt={self.dt:g}, limits=[{self.u_min:g}, {self.u_max:g}], antiwindup={self.antiwindup!r})")


class GainScheduledController:
    """A PID whose gains are chosen from a scheduling signal ([AW] Ch. 9).

        z = scheduling_signal()          e.g. the load, or an estimate of it
        gains = schedule(z)              dict like {"Kp": ..., "Ki": ...}
        pid.set_gains(**gains); u = pid.update(setpoint, measurement)

    There is no feedback from performance: the gains depend only on z.
    The PID keeps its integral part when the gains change (bumpless).
    """

    def __init__(self, pid, schedule, scheduling_signal):
        self.pid = pid
        self.schedule = schedule
        self.scheduling_signal = scheduling_signal
        self.z = None

    def update(self, setpoint, measurement):
        self.z = self.scheduling_signal()
        gains = self.schedule(self.z)
        self.pid.set_gains(**gains)
        return self.pid.update(setpoint, measurement)

    def reset(self, integral=0.0):
        self.pid.reset(integral)

    def __call__(self, setpoint, measurement):
        return self.update(setpoint, measurement)


# ---------------------------------------------------------------------------
# Closed-loop runner
# ---------------------------------------------------------------------------

def run_closed_loop(plant, controller, setpoint, duration, events=None):
    """Run plant + controller for `duration` seconds and log everything.

    The plant is NOT reset here: call plant.reset(...) first.

    plant       HotEnd or ConveyorDrive (or any object with the same interface)
    controller  an object with update(setpoint, measurement) -> u,
                or a plain function f(setpoint, measurement) -> u
    setpoint    a number, or a function of time f(t_s) -> setpoint
    duration    run length in seconds
    events      list of (time_s, function) pairs; function(plant) is called
                once when the time is reached. Example:
                    events=[(0.5, lambda p: p.set_load(60.0))]

    Each step:  read sensor -> controller -> apply input -> log -> step plant.

    Returns a pandas DataFrame with one row per sample:
        t_s, setpoint, measured, measured_clean, u, u_applied,
        plus the plant's internal states (see plant.get_state()).
    "measured_clean" is the sensor value without random noise; the metric
    functions use it by default.
    """
    duration = _check_number(duration, "duration")
    sp_fn = setpoint if callable(setpoint) else (lambda t, _v=float(setpoint): _v)
    ctrl_fn = controller.update if hasattr(controller, "update") else controller
    pending = sorted(events or [], key=lambda ev: ev[0])
    n_steps = int(round(duration / plant.dt))
    rows = []
    for _ in range(n_steps):
        t = plant.t
        while pending and pending[0][0] <= t + 1e-9:
            pending.pop(0)[1](plant)
        y = plant.read_sensor()
        r = sp_fn(t)
        u = ctrl_fn(r, y)
        u_applied = plant.apply_input(u)
        row = {"t_s": t, "setpoint": r, "measured": y,
               "measured_clean": plant.measured_clean(), "u": u, "u_applied": u_applied}
        row.update(plant.get_state())
        rows.append(row)
        plant.step()
    df = pd.DataFrame(rows)
    df.attrs["plant"] = getattr(plant, "name", "plant")
    df.attrs["output_unit"] = getattr(plant, "output_unit", "")
    df.attrs["input_unit"] = getattr(plant, "input_unit", "")
    df.attrs["dt"] = plant.dt
    return df


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------
# Integrals use the rectangle rule with the sample time (sum * dt), which
# matches a discrete controller. All times are in seconds.

def _dt_of(t_s):
    t_s = np.asarray(t_s, dtype=float)
    return float(np.median(np.diff(t_s))) if len(t_s) > 1 else 0.0


def iae(t_s, error, t_start_s=None):
    """Integral of Absolute Error: sum(|e|) * dt (from t_start_s if given)."""
    t_s, error = np.asarray(t_s, float), np.asarray(error, float)
    mask = np.ones_like(t_s, bool) if t_start_s is None else t_s >= t_start_s - 1e-12
    return float(np.sum(np.abs(error[mask])) * _dt_of(t_s))


def itae(t_s, error, t_start_s=0.0):
    """Integral of Time-weighted Absolute Error: sum((t - t_start)*|e|) * dt.
    Late errors count more than early errors."""
    t_s, error = np.asarray(t_s, float), np.asarray(error, float)
    mask = t_s >= t_start_s - 1e-12
    return float(np.sum((t_s[mask] - t_start_s) * np.abs(error[mask])) * _dt_of(t_s))


def overshoot_pct(y, y_initial, y_final):
    """Percent overshoot of a step response: how far y goes past y_final,
    as a percentage of the step size |y_final - y_initial|. 0 if none."""
    y = np.asarray(y, float)
    step = y_final - y_initial
    if step == 0:
        return 0.0
    peak_past = np.max((y - y_final) * np.sign(step))
    return float(max(peak_past, 0.0) / abs(step) * 100.0)


def settling_time_s(t_s, y, y_initial, y_final, band_frac=0.02, t_start_s=0.0):
    """Time after t_start_s until y stays inside y_final +/- band.
    The band is band_frac (default 2 %) of the step size |y_final - y_initial|.
    Returns nan if y is outside the band at the end of the data."""
    t_s, y = np.asarray(t_s, float), np.asarray(y, float)
    mask = t_s >= t_start_s - 1e-12
    t_s, y = t_s[mask], y[mask]
    band = band_frac * abs(y_final - y_initial)
    outside = np.abs(y - y_final) > band
    if not outside.any():
        return 0.0
    last_out = np.nonzero(outside)[0][-1]
    if last_out == len(y) - 1:
        return float("nan")
    return float(t_s[last_out + 1] - t_start_s)


def rise_time_s(t_s, y, y_initial, y_final, low=0.1, high=0.9, t_start_s=0.0):
    """Time to go from 10 % to 90 % of the step (default). nan if not reached."""
    t_s, y = np.asarray(t_s, float), np.asarray(y, float)
    mask = t_s >= t_start_s - 1e-12
    t_s, y = t_s[mask], y[mask]
    frac = (y - y_initial) / (y_final - y_initial)
    lo, hi = np.nonzero(frac >= low)[0], np.nonzero(frac >= high)[0]
    if len(lo) == 0 or len(hi) == 0:
        return float("nan")
    return float(t_s[hi[0]] - t_s[lo[0]])


def step_metrics(df, t_step_s=0.0, column="measured_clean", y_initial=None, y_final=None):
    """All step-response metrics from a run_closed_loop DataFrame.

    t_step_s   time of the setpoint step
    column     which output column to judge (default: noise-free sensor)
    y_initial  output before the step (default: value at t_step_s)
    y_final    target value (default: last setpoint)

    Returns a dict: IAE, ITAE, overshoot_pct, settling_time_s, rise_time_s.
    """
    t = df["t_s"].to_numpy()
    y = df[column].to_numpy()
    if y_initial is None:
        y_initial = float(np.interp(t_step_s, t, y))
    if y_final is None:
        y_final = float(df["setpoint"].iloc[-1])
    err = df["setpoint"].to_numpy() - y
    after = t >= t_step_s - 1e-12
    return {
        "IAE": iae(t, err, t_step_s),
        "ITAE": itae(t, err, t_step_s),
        "overshoot_pct": overshoot_pct(y[after], y_initial, y_final),
        "settling_time_s": settling_time_s(t, y, y_initial, y_final, t_start_s=t_step_s),
        "rise_time_s": rise_time_s(t, y, y_initial, y_final, t_start_s=t_step_s),
    }
