# data/

Datasets for Weeks 3, 5, 6 and 8 (see Section 5 of the course outline). The files are kept exactly as downloaded; `course_data.py` renames and checks them when a notebook loads them.

| File | Dataset | Used in | Licence |
|---|---|---|---|
| `ai4i2020.csv` | AI4I 2020 Predictive Maintenance Dataset (Matzka 2020), UCI Machine Learning Repository, doi:10.24432/C5HS5C — 10,000 rows, 339 failures | Weeks 3, 5, 6 | CC BY 4.0 |
| `3dprinter.csv` | 3D Printer Dataset for Mechanical Engineers (Okudan 2016), Kaggle: afumetto/3dprinter — 50 prints | Week 8, project Track A | see the Kaggle page |
| `fdm_mendeley/` | optional, project only: FDM 3D Printing Dataset (Aktepe & Ergün 2026), Mendeley Data | project | CC BY 4.0 |

Check both files: `python course_data.py`.

**Notes**
- AI4I: the failure-mode columns (TWF, HDF, PWF, OSF, RNF) are labels only, never model inputs (data leakage). 9 failures have no mode flag and 18 random-failure flags have no machine failure; these rows are kept as they are.
- 3D printer: the column `tension_strenght` is renamed to `tensile_strength`. Bed temperature and fan speed are fixed by material + nozzle temperature in this designed experiment, so the models do not use them as inputs.
