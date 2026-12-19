# AI-Driven Control and Adaptive Manufacturing Systems — course code

Simulators and tutorial notebooks for the GUC elective *AI-Driven Control and Adaptive Manufacturing Systems*.
Everything runs on the free Google Colab tier with numpy, scipy, pandas, matplotlib and scikit-learn (no extra installs).

> The simulators are **simplified textbook models with illustrative parameter values**. They are not models of a specific commercial 3D printer or conveyor.

## Folder layout

```
course_sim.py                 the simulator module (both machines, PID, closed-loop runner, metrics)
requirements.txt              libraries (all pre-installed in Colab)
notebooks/
  week09_gain_scheduling_student.ipynb      student version (blanks + checks)
  week09_gain_scheduling_instructor.ipynb   instructor version (solutions, saved outputs, teaching notes)
figures/
  week09/                     expected plots of the Week 9 notebook
  simulator_checks/           reference plots of the hot end (offset, windup, step tests)
data/                         datasets of outline Section 5 (empty for now)
tests/test_course_sim.py      unit tests (pytest)
tools/                        notebook builder, test scripts, figure scripts
docs/simulator_design_notes.md  equations, parameters, interface, references
TEST_REPORT.md                what was tested and the results
```

## Using it in Google Colab

**1. Repository address.** The setup cell of each notebook downloads the simulator from this address (set in `tools/build_week09.py`; change it there and rebuild if the repository moves or is renamed):

```python
COURSE_REPO_RAW = "https://raw.githubusercontent.com/karim-nadim/ai-control-course/main"
```

**2. Open the student notebook in Colab** with this link (works because the repository is public):

```
https://colab.research.google.com/github/karim-nadim/ai-control-course/blob/main/notebooks/week09_gain_scheduling_student.ipynb
```

**3. Run the setup cell.** It looks for `course_sim.py` next to the notebook, then one folder up, and otherwise downloads it from `COURSE_REPO_RAW` (one small file, about 40 KB). Students can then use `import course_sim as cs`.

If the repository is private, students cannot download from it without a token. In that case upload `course_sim.py` to the Colab session (Files panel → Upload) before running the setup cell.

**Recommendation: one file, pinned to a tag.** The module is a single file on purpose: one download, one import, nothing to install, easy to read. Before the semester, create a Git tag (for example `v1.0`) and point `COURSE_REPO_RAW` to `.../YOUR-REPO/v1.0` instead of `.../main`. Then later edits to the repository cannot change a notebook in the middle of the semester. The notebook prints `course_sim.__version__` so you can see which version a student used.

## Quick example

```python
import course_sim as cs

plant = cs.ConveyorDrive()
plant.reset(seed=1, load_kg=60.0)                  # tripled load
pi = cs.PID(Kp=0.22, Ki=5.6, dt=plant.dt, u_min=plant.u_min, u_max=plant.u_max)
df = cs.run_closed_loop(plant, pi, setpoint=100.0, duration=0.5)
print(cs.step_metrics(df))                         # IAE, ITAE, overshoot, settling and rise time
```

The hot end works the same way (`cs.HotEnd()`, heater command 0–100 %, `dt` = 0.1 s). Both plants have `reset(seed=None, **conditions)`, `apply_input(u)`, `step()`, `read_sensor()` and the attributes `dt`, `t`, `u_min`, `u_max`. See `docs/simulator_design_notes.md` for the full interface.

## Checking the code yourself

```bash
pip install pytest nbclient nbformat ipykernel      # only needed on your own computer
pytest -q                                          # 42 unit tests, about 2 s
python tools/acceptance_checks.py                  # hot-end and numerical numbers used in the test report
python tools/build_week09.py --filled              # rebuild both notebooks (+ a filled test copy)
python tools/test_week09_checks.py                 # blank / filled / wrong-answer tests of the Core checks
python tools/run_notebook.py notebooks/week09_gain_scheduling_instructor.ipynb --save notebooks/week09_gain_scheduling_instructor.ipynb
python tools/extract_figures.py notebooks/week09_gain_scheduling_instructor.ipynb figures/week09
```

Edit notebook content in `tools/build_week09.py`, not in the `.ipynb` files: the builder writes the student and instructor versions from one source so that they cannot drift apart. Delete `notebooks/_test_week09_student_filled.ipynb` after testing (it contains the solutions).

## Data

`data/` is empty. Put the files of outline Section 5 there (`data/ai4i2020.csv`, `data/3dprinter.csv`, optional `data/fdm_mendeley/`). Check the Kaggle licence before committing `3dprinter.csv` to a public repository.
