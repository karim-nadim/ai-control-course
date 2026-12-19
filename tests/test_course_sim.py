"""Unit tests for course_sim.py.   Run from the repository root:  pytest -q"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import course_sim as cs  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def open_loop(plant, u, duration_s):
    """Run the plant with a constant input; return the plant."""
    plant.apply_input(u)
    for _ in range(int(round(duration_s / plant.dt))):
        plant.step()
    return plant


# ---------------------------------------------------------------------------
# Hot end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("heater_pct", [10.0, 37.1875, 60.0])
def test_hotend_steady_state_matches_energy_balance(heater_pct):
    h = cs.HotEnd(noise_std_C=0.0)
    h.reset()
    open_loop(h, heater_pct, 3000.0)            # > 15 time constants
    expected = h.steady_state_temp_C(heater_pct)
    assert h.temp_C == pytest.approx(expected, abs=0.01)
    assert h.sensor_temp_C == pytest.approx(expected, abs=0.01)
    # energy balance: heater power in = heat loss out
    heater_W = h.params["heater_max_W"] * heater_pct / 100
    assert h.heat_loss_W(h.temp_C) == pytest.approx(heater_W, abs=1e-3)


def test_hotend_heater_for_temp_is_inverse_of_steady_state():
    h = cs.HotEnd()
    for temp in [60.0, 200.0, 250.0]:
        for fan in [False, True]:
            u = h.heater_pct_for_temp(temp, fan_on=fan)
            assert h.steady_state_temp_C(u, fan_on=fan) == pytest.approx(temp, abs=1e-9)


def test_hotend_gain_and_time_constant_change_with_temperature():
    """Small step tests from equilibrium agree with the linear model,
    and K and tau are clearly smaller at 200 degC than at 60 degC."""
    h = cs.HotEnd(noise_std_C=0.0, dead_time_s=0.0, sensor_tau_s=0.01)
    results = {}
    for temp in [60.0, 200.0]:
        u0 = h.heater_pct_for_temp(temp)
        h.reset(temp_C=temp, heater_pct=u0)
        open_loop(h, u0 + 1.0, 3000.0)
        K_sim = (h.temp_C - temp) / 1.0
        K_lin, tau_lin = h.linear_model(temp)
        assert K_sim == pytest.approx(K_lin, rel=0.03)
        results[temp] = (K_lin, tau_lin)
    assert results[200.0][0] < 0.7 * results[60.0][0]
    assert results[200.0][1] < 0.7 * results[60.0][1]


def test_hotend_fan_increases_heat_loss():
    h = cs.HotEnd()
    assert h.steady_state_temp_C(40, fan_on=True) < h.steady_state_temp_C(40, fan_on=False) - 20


def test_hotend_dead_time_delays_response():
    h = cs.HotEnd(noise_std_C=0.0)
    h.reset()
    h.apply_input(100.0)
    for _ in range(9):                        # 0.9 s < 1.0 s dead time
        h.step()
    assert h.temp_C == pytest.approx(h.ambient_C, abs=1e-12)
    for _ in range(5):
        h.step()
    assert h.temp_C > h.ambient_C


def test_hotend_input_saturation():
    h = cs.HotEnd()
    assert h.apply_input(150) == 100.0
    assert h.apply_input(-5) == 0.0


def test_hotend_plausible_numbers():
    h = cs.HotEnd()
    assert 300 < h.steady_state_temp_C(100) < 450      # unregulated max temperature
    assert 20 < h.heater_pct_for_temp(200) < 60         # heater duty to hold 200 degC
    # heat-up 25 -> 200 degC at full power in 40-150 s
    h.reset(); h.params["noise_std_C"] = 0.0
    h.apply_input(100)
    t = 0.0
    while h.temp_C < 200:
        h.step(); t += h.dt
    assert 40 < t < 150


# ---------------------------------------------------------------------------
# Conveyor drive
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("load_kg", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("voltage_V", [6.0, 12.0, 24.0])
def test_motor_steady_state_speed_matches_analytic(load_kg, voltage_V):
    m = cs.ConveyorDrive(speed_noise_std_rad_s=0.0, current_noise_std_A=0.0)
    m.reset(load_kg=load_kg)
    open_loop(m, voltage_V, 3.0)              # > 20 mechanical time constants
    expected = m.steady_state_speed_rad_s(voltage_V, load_kg)
    assert m.speed_rad_s == pytest.approx(expected, rel=1e-4)
    # current matches the torque balance too
    assert m.current_A == pytest.approx(m.steady_state_current_A(m.speed_rad_s, load_kg), rel=1e-4)


def test_motor_reflected_inertia_formula():
    m = cs.ConveyorDrive()
    p = m.params
    load = 37.0
    manual = (p["motor_inertia_kg_m2"] + p["gearbox_inertia_kg_m2"]
              + (p["drums_inertia_kg_m2"] + (p["belt_mass_kg"] + load) * p["drum_radius_m"] ** 2)
              / p["gear_ratio"] ** 2)
    assert m.total_inertia_kg_m2(load) == pytest.approx(manual, rel=1e-12)
    assert 3.0 < m.total_inertia_kg_m2(60) / m.total_inertia_kg_m2(0) < 4.0


def test_motor_initial_acceleration_uses_total_inertia():
    """From rest with current already flowing, dw/dt = (Kt*i - friction)/J_total."""
    m = cs.ConveyorDrive(speed_noise_std_rad_s=0.0)
    for load in [0.0, 60.0]:
        m.reset(load_kg=load, speed_rad_s=50.0)
        i = 5.0
        dw = m._deriv([i, 50.0], 0.0, m.total_inertia_kg_m2(), m.params["viscous_Nm_s_rad"],
                      m.coulomb_friction_Nm(), 0.0)[1]
        expected = (m.params["torque_const_Nm_A"] * i - m.params["viscous_Nm_s_rad"] * 50
                    - m.coulomb_friction_Nm() * math.tanh(50 / 0.5)) / m.total_inertia_kg_m2()
        assert dw == pytest.approx(expected, rel=1e-12)


def test_motor_voltage_saturation():
    m = cs.ConveyorDrive()
    assert m.apply_input(100) == 24.0
    assert m.apply_input(-100) == -24.0


def test_motor_load_limits_and_change_during_run():
    m = cs.ConveyorDrive()
    with pytest.raises(ValueError):
        m.reset(load_kg=61.0)
    m.reset(load_kg=0.0)
    pid = cs.PID(0.3, 6.0, dt=m.dt, u_min=m.u_min, u_max=m.u_max)
    df = cs.run_closed_loop(m, pid, 100.0, 0.6, events=[(0.3, lambda p: p.set_load(60.0))])
    assert df.loc[df.t_s < 0.3, "load_kg"].eq(0.0).all()
    assert df.loc[df.t_s >= 0.3, "load_kg"].eq(60.0).all()
    # more load -> more current needed at the same speed
    assert df.loc[df.t_s > 0.55, "current_A"].mean() > df.loc[(df.t_s > 0.2) & (df.t_s < 0.3), "current_A"].mean() + 0.8


def test_motor_faults():
    def steady(fault=None, **kw):
        m = cs.ConveyorDrive(speed_noise_std_rad_s=0.0, current_noise_std_A=0.0)
        m.reset(load_kg=20.0)
        if fault:
            m.add_fault(fault, start_s=0.0, **kw)
        open_loop(m, 12.0, 2.0)
        return m
    base = steady()
    wear = steady("bearing_wear", rate_per_s=1.0)            # factor 3 after 2 s
    assert wear.current_A > base.current_A + 0.1
    jam = steady("jam", torque_Nm=0.3)
    expected = base.steady_state_speed_rad_s(12.0, 20.0, load_torque_Nm=0.3)
    assert jam.speed_rad_s == pytest.approx(expected, rel=1e-3)
    bias = steady("sensor_bias", bias_rad_s=5.0)
    assert bias.read_sensor() == pytest.approx(bias.speed_rad_s + 5.0, abs=1e-9)
    with pytest.raises(ValueError):
        base.add_fault("explosion", 0.0)


def test_motor_plausible_numbers():
    m = cs.ConveyorDrive()
    w_noload = m.steady_state_speed_rad_s(24.0, 0.0)
    assert 250 < w_noload < 400                               # about 2400-3800 rpm
    belt = w_noload * m.params["drum_radius_m"] / m.params["gear_ratio"]
    assert 0.5 < belt < 1.2                                   # m/s, typical light conveyor
    assert m.steady_state_current_A(100, 60) < 3.0            # well below stall current 20 A


# ---------------------------------------------------------------------------
# Numerical step size
# ---------------------------------------------------------------------------

def test_hotend_step_size_converged():
    def run(dt):
        h = cs.HotEnd(dt_s=dt, noise_std_C=0.0)
        h.reset()
        pid = cs.PID(3.0, 0.03, dt=h.dt, u_min=0, u_max=100)
        return cs.run_closed_loop(h, pid, 200.0, 300.0)
    coarse, fine = run(0.1), run(0.01)
    fine_on_coarse = np.interp(coarse.t_s, fine.t_s, fine.temp_C)
    assert np.max(np.abs(coarse.temp_C - fine_on_coarse)) < 0.5     # degC, controller dt also differs


def test_conveyor_integration_step_converged():
    """Same input sequence, plant integrated with dt and dt/10."""
    def run(dt):
        m = cs.ConveyorDrive(dt_s=dt, speed_noise_std_rad_s=0.0)
        m.reset(load_kg=0.0)                  # empty belt = fastest dynamics
        out = []
        n = int(round(0.2 / dt))
        for k in range(n):
            t = k * dt
            m.apply_input(24.0 if t < 0.05 else (6.0 if t < 0.1 else 12.0))
            m.step()
            out.append((m.t, m.speed_rad_s, m.current_A))
        return np.array(out)
    a, b = run(1e-3), run(1e-4)
    b_on_a = np.interp(a[:, 0], b[:, 0], b[:, 1])
    assert np.max(np.abs(a[:, 1] - b_on_a)) < 0.01 * np.max(np.abs(b[:, 1]))


# ---------------------------------------------------------------------------
# PID
# ---------------------------------------------------------------------------

def test_p_only_offset_and_pi_removes_it():
    h = cs.HotEnd()
    h.reset(seed=1)
    df_p = cs.run_closed_loop(h, cs.PID(3.0, dt=h.dt, u_min=0, u_max=100), 200.0, 600.0)
    h.reset(seed=1)
    df_pi = cs.run_closed_loop(h, cs.PID(3.0, 0.03, dt=h.dt, u_min=0, u_max=100), 200.0, 600.0)
    offset_p = 200.0 - df_p.measured_clean.iloc[-500:].mean()
    offset_pi = 200.0 - df_pi.measured_clean.iloc[-500:].mean()
    assert offset_p > 5.0
    assert abs(offset_pi) < 0.3


def test_antiwindup_clamping_freezes_integral_when_saturated():
    pid = cs.PID(1.0, 1.0, dt=0.1, u_min=-10.0, u_max=10.0, antiwindup="clamping")
    for _ in range(50):
        u = pid.update(setpoint=100.0, measurement=0.0)   # huge error, output saturated high
    assert u == 10.0
    assert pid.I == 0.0                                    # never integrated
    # an error that pulls the output back inside the limits is integrated again
    pid.update(setpoint=0.0, measurement=5.0)              # v = -5, inside [-10, 10]
    assert pid.I < 0.0


def test_no_antiwindup_integral_grows():
    pid = cs.PID(1.0, 1.0, dt=0.1, u_min=0.0, u_max=10.0, antiwindup=None)
    for _ in range(50):
        pid.update(100.0, 0.0)
    assert pid.I == pytest.approx(50 * 0.1 * 100.0)


@pytest.mark.parametrize("method", ["clamping", "backcalc"])
def test_antiwindup_reduces_overshoot_on_hot_end(method):
    def overshoot(aw):
        h = cs.HotEnd()
        h.reset(seed=3)
        pid = cs.PID(4.0, 0.08, dt=h.dt, u_min=0, u_max=100, antiwindup=aw)
        df = cs.run_closed_loop(h, pid, 200.0, 400.0)
        return cs.step_metrics(df)["overshoot_pct"]
    without = overshoot(None)
    with_aw = overshoot(method)
    assert without > 20.0                    # windup clearly visible
    assert with_aw < 0.25 * without


def test_pid_bumpless_gain_change():
    pid = cs.PID(1.0, 2.0, dt=0.01)
    for _ in range(100):
        pid.update(1.0, 0.5)
    u_before = pid.update(1.0, 0.5)
    I_before = pid.I
    pid.set_gains(Ki=10.0)
    assert pid.I == I_before
    u_after = pid.update(1.0, 0.5)
    assert abs(u_after - u_before) < 0.1     # only one step of new integration


def test_pid_derivative_on_measurement_no_kick():
    pid = cs.PID(1.0, 0.0, 5.0, dt=0.01)
    pid.update(0.0, 0.0)
    u = pid.update(10.0, 0.0)                # setpoint step, measurement unchanged
    assert u == pytest.approx(10.0)          # only P acts, no derivative kick


def test_pid_friendly_errors():
    with pytest.raises(ValueError, match="TODO"):
        cs.PID(None, 1.0, dt=0.1)
    with pytest.raises(ValueError, match="dt"):
        cs.PID(1.0, 1.0)
    with pytest.raises(ValueError):
        cs.PID(-1.0, 1.0, dt=0.1)


def test_gain_scheduled_controller_switches_gains():
    m = cs.ConveyorDrive()
    m.reset(load_kg=0.0)
    pid = cs.PID(0.2, 5.0, dt=m.dt, u_min=m.u_min, u_max=m.u_max)
    ctrl = cs.GainScheduledController(pid, lambda z: {"Kp": 0.2 + 0.01 * z, "Ki": 5.0},
                                      scheduling_signal=lambda: m.load_kg)
    cs.run_closed_loop(m, ctrl, 100.0, 0.1, events=[(0.05, lambda p: p.set_load(50.0))])
    assert pid.Kp == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Determinism and the closed-loop runner
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("plant_cls,sp,dur", [(cs.HotEnd, 200.0, 50.0), (cs.ConveyorDrive, 100.0, 0.3)])
def test_same_seed_same_results(plant_cls, sp, dur):
    def run(seed):
        plant = plant_cls()
        plant.reset(seed=seed)
        pid = cs.PID(0.3, 5.0, dt=plant.dt, u_min=plant.u_min, u_max=plant.u_max)
        return cs.run_closed_loop(plant, pid, sp, dur)
    pd.testing.assert_frame_equal(run(7), run(7))
    pd.testing.assert_frame_equal(run(None), run(None))       # default seed is fixed too
    assert not run(7)["measured"].equals(run(8)["measured"])


def test_run_closed_loop_columns_and_length():
    h = cs.HotEnd()
    h.reset()
    df = cs.run_closed_loop(h, lambda r, y: 50.0, lambda t: 100.0 if t > 1 else 50.0, 5.0)
    assert len(df) == 50
    for col in ["t_s", "setpoint", "measured", "measured_clean", "u", "u_applied",
                "temp_C", "sensor_temp_C", "heater_W", "fan_on"]:
        assert col in df.columns
    assert df.setpoint.iloc[0] == 50.0 and df.setpoint.iloc[-1] == 100.0


def test_fan_event_disturbance_visible():
    h = cs.HotEnd()
    h.reset(seed=1, temp_C=200.0, heater_pct=h.heater_pct_for_temp(200.0))
    pid = cs.PID(3.0, 0.03, dt=h.dt, u_min=0, u_max=100)
    pid.reset(integral=h.heater_pct_for_temp(200.0))
    df = cs.run_closed_loop(h, pid, 200.0, 200.0, events=[(50.0, lambda p: p.set_fan(True))])
    dip = 200.0 - df.loc[df.t_s > 50, "measured_clean"].min()
    assert 2.0 < dip < 15.0
    assert df.loc[df.t_s > 50, "fan_on"].all()


def test_relay_feedback_gives_sustained_oscillation():
    """Hot end supports a relay experiment (Week 10): steady limit cycle."""
    h = cs.HotEnd()
    h.reset(seed=1, temp_C=200.0, heater_pct=h.heater_pct_for_temp(200.0))
    state = {"high": True}

    def relay(r, y, hyst=0.5):
        if y < r - hyst:
            state["high"] = True
        elif y > r + hyst:
            state["high"] = False
        return 60.0 if state["high"] else 15.0

    df = cs.run_closed_loop(h, relay, 200.0, 300.0)
    late = df[df.t_s > 150].measured_clean
    amplitude = (late.max() - late.min()) / 2
    assert 1.0 < amplitude < 20.0
    # count switches of the relay in the late part: several periods
    switches = (df[df.t_s > 150].u.diff().abs() > 0).sum()
    assert switches >= 6


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_metrics_on_first_order_response():
    tau = 2.0
    t = np.arange(0, 40, 0.001)
    y = 1 - np.exp(-t / tau)
    assert cs.rise_time_s(t, y, 0, 1) == pytest.approx(tau * math.log(9), rel=1e-3)
    assert cs.settling_time_s(t, y, 0, 1) == pytest.approx(tau * math.log(50), rel=1e-3)
    assert cs.overshoot_pct(y, 0, 1) == 0.0
    e = 1 - y
    assert cs.iae(t, e) == pytest.approx(tau, rel=1e-3)
    assert cs.itae(t, e) == pytest.approx(tau ** 2, rel=1e-3)


def test_overshoot_and_negative_steps():
    assert cs.overshoot_pct([0, 1.2, 1.0], 0, 1) == pytest.approx(20.0)
    assert cs.overshoot_pct([10, 4.0, 5.0], 10, 5) == pytest.approx(20.0)
    t = np.arange(5.0)
    assert math.isnan(cs.settling_time_s(t, [0, 0.5, 0.7, 0.8, 0.9], 0, 1))
