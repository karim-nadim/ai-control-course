"""
course_lab.py - helper code for the virtual labs of the elective
"AI-Driven Control and Adaptive Manufacturing Systems" (GUC).

You do NOT need to read this file to do the labs. It is here for curious
students. It uses the course simulator (course_sim.py) and adds:

  Experiment 1   step_test, show_step_test
  Experiment 2-4 run_belt, show
  Experiment 4   tuning_data, find_best_gains, plot_rule, table_Kp

All numbers come from a simplified textbook model of a conveyor
(DC motor + gearbox + belt). It is not a specific commercial machine.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import course_sim as cs

# ---------------------------------------------------------------------------
# Settings used by all experiments
# ---------------------------------------------------------------------------
SPEED_BEFORE = 100.0      # rad/s, belt speed before the change
SPEED_AFTER = 110.0       # rad/s, new setpoint
STEP_TIME = 0.1           # s, time of the setpoint change
END_TIME = 0.6            # s, end of the test
MAX_LOAD_KG = 60.0        # the belt is designed for 0 to 60 kg

OVERSHOOT_LIMIT = 5.0     # %  (target)
SETTLING_LIMIT = 50.0     # ms (target)
BAND = 0.05               # settled = inside +/- 5 % of the speed change
WORN_FACTOR = 5.0         # a worn bearing has 5 times the normal bearing friction

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#a8a7a1", "#52514e"

# The three machines of Experiment 1: (load in kg, bearing is worn?)
_MACHINES = {"normal": (20.0, False), "A": (50.0, False), "B": (20.0, True), "C": (0.0, True)}

_history = {}             # earlier runs of each experiment (for the plots)


def _number_ok(name, value, low, high):
    """True if value is a number from low to high. If not, print a hint."""
    is_number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if is_number and low <= value <= high:
        return True
    print(f"Please choose a number from {low:g} to {high:g} for {name}. You typed: {value!r}")
    return False


def _add_worn_bearing(plant):
    """The bearing is already worn when the test starts."""
    plant.add_fault("bearing_wear", start_s=0.0, rate_per_s=1e9, max_factor=WORN_FACTOR)


def _remember(experiment, result):
    """Store the run. The same values are stored only once. Keep the last 4 runs."""
    old = [r for r in _history.get(experiment, []) if r["name"] != result["name"]]
    _history[experiment] = (old + [result])[-4:]
    return _history[experiment]


def _style(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------
# Experiment 1: step test without a controller (8 V -> 10 V)
# ---------------------------------------------------------------------------
def step_test(machine):
    """Voltage step from 8 V to 10 V. Returns the current and the response time."""
    if machine not in _MACHINES:
        print(f'Please choose "A", "B" or "C". You typed: {machine!r}')
        return None
    load_kg, worn = _MACHINES[machine]
    plant = cs.ConveyorDrive(speed_noise_std_rad_s=0.0, current_noise_std_A=0.0)
    plant.reset(load_kg=load_kg, speed_rad_s=100.0)
    if worn:
        _add_worn_bearing(plant)
    plant.apply_input(8.0)
    for _ in range(2000):                      # wait until the speed is constant
        plant.step()
    current_A = plant.current_A
    speed = [plant.speed_rad_s]
    plant.apply_input(10.0)
    for _ in range(1000):
        plant.step()
        speed.append(plant.speed_rad_s)
    percent = 100 * (np.array(speed) - speed[0]) / (speed[-1] - speed[0])
    time_ms = np.arange(len(speed)) * plant.dt * 1000
    # response time = time to reach 63 % of the change (whole milliseconds)
    response_ms = int(np.interp(63.2, percent, time_ms))
    return {"name": machine, "current_A": current_A, "response_ms": response_ms,
            "time_ms": time_ms, "percent": percent}


def show_step_test(result):
    """Plot the tested machine together with the normal machine."""
    if result is None:
        return
    normal = step_test("normal")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(normal["time_ms"], normal["percent"], color=GRAY, lw=5, label="normal machine (20 kg)")
    ax.plot(result["time_ms"], result["percent"], color=BLUE, lw=2, label=f"machine {result['name']}")
    ax.axhline(63.2, color=INK, lw=1, ls=":")
    ax.text(395, 60, "63 %", color=INK, ha="right", va="top")
    ax.set_xlim(0, 400)
    ax.set_xlabel("time after the voltage step (ms)")
    _style(ax, "speed change (%)")
    ax.set_title("Step test: how fast does the speed change?", loc="left")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
    print(f"{'':16s}{'current':>10s}{'response time':>16s}")
    for name, r in [("normal machine", normal), (f"machine {result['name']}", result)]:
        print(f"{name:16s}{r['current_A']:8.2f} A{r['response_ms']:13d} ms")


# ---------------------------------------------------------------------------
# Experiments 2 to 4: the belt with a PI controller
# ---------------------------------------------------------------------------
def simulate(load_kg, Kp, Ki, seed=1, plant=None):
    """Speed change 100 -> 110 rad/s with a PI controller. No input checks."""
    if plant is None:
        plant = cs.ConveyorDrive()
    plant.reset(seed=seed, load_kg=load_kg, speed_rad_s=SPEED_BEFORE)
    start_voltage = plant.voltage_for_speed_V(SPEED_BEFORE, load_kg)
    pi = cs.PID(Kp, Ki, dt=plant.dt, u_min=plant.u_min, u_max=plant.u_max)
    pi.reset(integral=start_voltage)           # the belt already runs at 100 rad/s

    def setpoint(t):
        return SPEED_BEFORE if t < STEP_TIME - 1e-9 else SPEED_AFTER

    data = cs.run_closed_loop(plant, pi, setpoint, END_TIME)
    time, speed = data["t_s"].to_numpy(), data["measured_clean"].to_numpy()
    after = time >= STEP_TIME - 1e-9
    overshoot = cs.overshoot_pct(speed[after], SPEED_BEFORE, SPEED_AFTER)
    settling = 1000 * cs.settling_time_s(time, speed, SPEED_BEFORE, SPEED_AFTER, BAND, STEP_TIME)
    itae = cs.itae(time, data["setpoint"].to_numpy() - speed, STEP_TIME)
    return {"load_kg": load_kg, "Kp": Kp, "Ki": Ki, "overshoot": overshoot, "settling_ms": settling,
            "itae": itae, "time_ms": 1000 * (time - STEP_TIME), "speed": speed,
            "voltage": data["u_applied"].to_numpy()}


def run_belt(load_kg, Kp, Ki):
    """Run one test. Returns None (with a hint) if a value is not possible."""
    if Kp is None:
        print('Kp has no value. Please check the word that you typed for "schedule".')
        return None
    if not (_number_ok("load_kg", load_kg, 0, MAX_LOAD_KG) and _number_ok("Kp", Kp, 0, 3)
            and _number_ok("Ki", Ki, 0, 60)):
        return None
    return simulate(float(load_kg), float(Kp), float(Ki))


def target_reached(result):
    """True if overshoot <= 5 % and settling time <= 50 ms."""
    return result["overshoot"] <= OVERSHOOT_LIMIT and result["settling_ms"] <= SETTLING_LIMIT


def show(result, experiment, label=""):
    """Plot this run (blue) and your earlier runs (gray), and print a table."""
    if result is None:
        return
    text = f"load {result['load_kg']:g} kg, Kp {result['Kp']:.2f}, Ki {result['Ki']:g}"
    result["name"] = f"{label}: {text}" if label else text
    runs = _remember(experiment, result)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 5.5), gridspec_kw={"height_ratios": [2.4, 1]})
    ax1.axhspan(SPEED_AFTER - 10 * BAND, SPEED_AFTER + 10 * BAND, color="#e3efe6", label="target band (± 5 % of the change)")
    ax1.plot([-50, 0, 0, 400], [SPEED_BEFORE, SPEED_BEFORE, SPEED_AFTER, SPEED_AFTER],
             color=INK, lw=1.2, ls="--", label="setpoint")
    for run, line in zip(runs[:-1], [":", "-.", "--"]):
        ax1.plot(run["time_ms"], run["speed"], color=GRAY, lw=1.8, ls=line, label=run["name"])
    ax1.plot(result["time_ms"], result["speed"], color=BLUE, lw=2.2, label="NOW: " + result["name"])
    ax2.plot(result["time_ms"], result["voltage"], color=BLUE, lw=1.5)
    top = max(114, min(118, 1 + max(r["speed"].max() for r in runs)))
    ax1.set_ylim(98, top)
    ax1.set_xlim(-50, 400)
    _style(ax1, "motor speed (rad/s)")
    _style(ax2, "voltage (V)")
    ax1.set_title("Speed change from 100 to 110 rad/s", loc="left")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax2.set_xlabel("time after the speed change (ms)")
    plt.tight_layout()
    plt.show()

    print("Target: overshoot 5 % or less, settling time 50 ms or less\n")
    print(f"{'':5s}{'load':>7s}{'Kp':>7s}{'Ki':>6s}{'overshoot':>12s}{'settling time':>16s}   target")
    for run in runs:
        now = "NOW" if run is result else ""
        settling = f"{run['settling_ms']:.0f} ms" if np.isfinite(run["settling_ms"]) else "over 500 ms"
        answer = "yes" if target_reached(run) else "no"
        print(f"{now:5s}{run['load_kg']:4g} kg{run['Kp']:7.2f}{run['Ki']:6g}{run['overshoot']:10.1f} %"
              f"{settling:>16s}   {answer:4s} {run['name'].split(':')[0] if ':' in run['name'] else ''}")


# ---------------------------------------------------------------------------
# Experiment 4: gain table and learned rule
# ---------------------------------------------------------------------------
def table_Kp(load_kg):
    """Gain table with three load regions."""
    if load_kg < 20:
        return 0.28
    if load_kg < 40:
        return 0.46
    return 0.62


def tuning_data():
    """Best PI gains at 7 loads. They were found with find_best_gains (below),
    before the lesson, because the search takes some time."""
    return pd.DataFrame({
        "load_kg": [0, 10, 20, 30, 40, 50, 60],
        "Kp": [0.190, 0.277, 0.400, 0.457, 0.585, 0.616, 0.721],
        "Ki": [5.0, 5.0, 5.4, 5.0, 5.4, 5.0, 5.0],
    })


def find_best_gains(load_kg, seeds=(1, 2, 3, 4, 5)):
    """Grid search: try many (Kp, Ki) pairs and keep the pair with the smallest
    ITAE (error x time) that has an overshoot of 5 % or less. Every pair is
    tested with 5 different sensor-noise signals, and the average counts.
    Takes about 10 s for one load."""
    def search(Kp_values, Ki_values):
        best_score, best_pair = np.inf, None
        for Kp in Kp_values:
            for Ki in Ki_values:
                runs = [simulate(load_kg, Kp, Ki, seed=s) for s in seeds]
                score = np.mean([r["itae"] for r in runs])
                overshoot = np.mean([r["overshoot"] for r in runs])
                if overshoot <= OVERSHOOT_LIMIT and score < best_score:
                    best_score, best_pair = score, (Kp, Ki)
        return best_pair
    Kp, Ki = search(np.geomspace(0.05, 5, 12), np.geomspace(0.5, 200, 12))
    for width in (1.43, 1.12):                 # search again, closer to the best pair
        steps = np.geomspace(1 / width, width, 7)
        Kp, Ki = search(Kp * steps, Ki * steps)
    return Kp, Ki


def plot_rule(data, slope, start):
    """Plot the tuning data, the learned line and the gain table."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for low, high in [(0, 20), (20, 40), (40, 60)]:
        ax.plot([low, high], [table_Kp(low)] * 2, color=ORANGE, lw=2, ls="--",
                label="gain table" if low == 0 else None)
    ax.plot([0, 60], [start, start + 60 * slope], color=BLUE, lw=2, label="learned rule (straight line)")
    ax.plot(data["load_kg"], data["Kp"], "o", color=INK, ms=8, label="best Kp from tuning")
    ax.set_xlabel("load (kg)")
    _style(ax, "Kp")
    ax.set_ylim(0, 1)
    ax.set_title("Which Kp for which load?", loc="left")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()
