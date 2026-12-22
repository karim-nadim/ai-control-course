# AI-Driven Control and Adaptive Manufacturing Systems — course code

Simulators, data module and tutorial notebooks for the GUC elective *AI-Driven Control and Adaptive Manufacturing Systems*.
Everything runs on the free Google Colab tier with numpy, scipy, pandas, matplotlib and scikit-learn (no extra installs).

> The simulators are **simplified textbook models with illustrative parameter values**. They are not models of a specific commercial 3D printer or conveyor.

## Folder layout

```
course_sim.py                 the simulator module (both machines, PID, closed-loop runner, metrics)
course_data.py                loads, renames and checks the datasets in data/ (Weeks 3, 5, 6, 8)
requirements.txt              libraries (all pre-installed in Colab)
data/                         ai4i2020.csv, 3dprinter.csv (outline Section 5)
notebooks/
  week03_ml_workflow_student.ipynb          Week 3: data and the ML workflow (AI4I)
  week05_trees_forests_student.ipynb        Week 5: decision trees, random forests, boosting (AI4I)
  week06_model_evaluation_student.ipynb     Week 6: confusion matrix, cross-validation, cost threshold (AI4I)
  week08_supervisory_control_student.ipynb  Week 8: AI supervisor selects print settings + hot-end setpoint
  week09_gain_scheduling_student.ipynb      Week 9: gain scheduling (conveyor)
tests/                        unit tests (pytest): test_course_sim.py, test_course_data.py
```

Instructor notebooks (solutions), the notebook builders (`tools/`), the expected figures and the test reports are kept in the instructor's private folder, not in this repository.

## Using it in Google Colab

**1. Repository address.** The setup cell of each notebook downloads the simulator from this address (set in `tools/build_week09.py` and, for the data notebooks, in `tools/nbbuild.py`; change it there and rebuild if the repository moves or is renamed):

```python
COURSE_REPO_RAW = "https://raw.githubusercontent.com/karim-nadim/ai-control-course/main"
```

**2. Open a student notebook in Colab** with this link (works because the repository is public; replace the file name for other weeks):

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
pytest -q                                          # 57 unit tests (simulator + data), about 5 s
python tools/acceptance_checks.py                  # hot-end and numerical numbers used in the test report
python tools/build_week09.py --filled              # rebuild both notebooks (+ a filled test copy)
python tools/test_week09_checks.py                 # blank / filled / wrong-answer tests of the Core checks
python tools/run_notebook.py notebooks/week09_gain_scheduling_instructor.ipynb --save notebooks/week09_gain_scheduling_instructor.ipynb
python tools/extract_figures.py notebooks/week09_gain_scheduling_instructor.ipynb figures/week09
```

Data notebooks (Weeks 3, 5, 6, 8):

```bash
python course_data.py                              # check the two data files
python tools/build_week03.py                       # also build_week05.py, build_week06.py, build_week08.py
python tools/test_data_notebooks.py                # 24 tests: instructor, filled, blank, wrong answers, empty-folder download
python tools/extract_data_figures.py notebooks/week08_supervisory_control_instructor.ipynb figures/week08
```

Edit notebook content in `tools/build_week09.py`, not in the `.ipynb` files: the builder writes the student and instructor versions from one source so that they cannot drift apart. Delete `notebooks/_test_week09_student_filled.ipynb` after testing (it contains the solutions).

## Data

The data notebooks load the datasets with `course_data.py`:

```python
import course_data as cd
df = cd.load_ai4i()        # AI4I 2020, simple column names, checked (Weeks 3, 5, 6)
pr = cd.load_printer()     # 3D-printer data, tension_strenght -> tensile_strength (Week 8)
```

The loaders look in `data/` and `../data/`; in Colab they download the files from this repository. Run `python course_data.py` to check both files. See `data/README.md` for sources, licences and notes.
