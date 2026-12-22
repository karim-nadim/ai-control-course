"""course_data.py - load, rename and check the course datasets.

Course: AI-Driven Control and Adaptive Manufacturing Systems (GUC).
Outline Section 5 ("Dataset download and preparation").

Every data notebook (Weeks 3, 5, 6, 8) loads the data with this module, so
all notebooks use the same column names and the same checks:

    import course_data as cd
    df = cd.load_ai4i()        # AI4I 2020 Predictive Maintenance (Weeks 3, 5, 6)
    pr = cd.load_printer()     # 3D Printer Dataset for Mechanical Engineers (Week 8)

The raw CSV files stay exactly as downloaded (data/ai4i2020.csv,
data/3dprinter.csv). The loaders look for them in data/ and ../data/; if they
are not there (for example in Google Colab), they download them from the
course GitHub repository (COURSE_REPO_RAW).

Run "python course_data.py" to check both files and print a short report.
"""

import os
import urllib.request

import numpy as np
import pandas as pd

__version__ = "0.1.0"

COURSE_REPO_RAW = "https://raw.githubusercontent.com/karim-nadim/ai-control-course/main"

# ---------------------------------------------------------------------------
# AI4I 2020 Predictive Maintenance (Matzka 2020, UCI, CC BY 4.0)
# ---------------------------------------------------------------------------
AI4I_FILE = "ai4i2020.csv"

# Square brackets in column names break some libraries (e.g. XGBoost), so
# every column gets a simple name with its unit at the end.
AI4I_RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "product_type",
    "Air temperature [K]": "air_temp_K",
    "Process temperature [K]": "process_temp_K",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_Nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "TWF", "HDF": "HDF", "PWF": "PWF", "OSF": "OSF", "RNF": "RNF",
}

AI4I_TARGET = "machine_failure"

# The five failure modes. They are LABELS ONLY: never use them as model
# inputs, because they reveal the answer (data leakage, Week 6).
AI4I_FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
AI4I_MODE_NAMES = {
    "TWF": "tool wear failure",
    "HDF": "heat dissipation failure",
    "PWF": "power failure",
    "OSF": "overstrain failure",
    "RNF": "random failure",
}

# Measured inputs (product_type is categorical: L, M, H = low, medium, high quality)
AI4I_NUMERIC = ["air_temp_K", "process_temp_K", "rot_speed_rpm", "torque_Nm", "tool_wear_min"]
AI4I_INPUTS = ["product_type"] + AI4I_NUMERIC

# Two physically meaningful features (Week 3, Part B)
AI4I_ENGINEERED = ["power_W", "temp_diff_K"]

AI4I_EXPECTED_ROWS = 10_000
AI4I_EXPECTED_FAILURES = 339

# ---------------------------------------------------------------------------
# 3D Printer Dataset for Mechanical Engineers (Okudan 2016, Kaggle)
# ---------------------------------------------------------------------------
PRINTER_FILE = "3dprinter.csv"

PRINTER_RENAME = {"tension_strenght": "tensile_strength"}   # fix the spelling

PRINTER_CATEGORICAL = ["infill_pattern", "material"]
PRINTER_SETTINGS = ["layer_height", "wall_thickness", "infill_density", "infill_pattern",
                    "nozzle_temperature", "bed_temperature", "print_speed", "material",
                    "fan_speed"]
PRINTER_TARGETS = ["roughness", "tensile_strength", "elongation"]

# In this designed experiment, bed temperature and fan speed are fixed by the
# material and the nozzle temperature (they always change together). A model
# cannot separate their effects, so they are NOT used as model inputs
# (course decision, 22 Dec 2026).
PRINTER_LINKED = ["bed_temperature", "fan_speed"]
PRINTER_INPUTS = [c for c in PRINTER_SETTINGS if c not in PRINTER_LINKED]

# Units as given by the dataset description on Kaggle (instructor: confirm
# on the Kaggle page, outline Section 5.2 step 4).
PRINTER_UNITS = {
    "layer_height": "mm", "wall_thickness": "mm", "infill_density": "%",
    "infill_pattern": "-", "nozzle_temperature": "degC", "bed_temperature": "degC",
    "print_speed": "mm/s", "material": "-", "fan_speed": "%",
    "roughness": "um", "tensile_strength": "MPa", "elongation": "%",
}

PRINTER_EXPECTED_ROWS = 50


# ---------------------------------------------------------------------------
# Finding the files
# ---------------------------------------------------------------------------
def find_data_file(filename, data_dir=None, download=True, verbose=True):
    """Return the path of a data file.

    Looks in data_dir (if given), then data/ and ../data/. If the file is not
    found and download=True, downloads it from COURSE_REPO_RAW/data/ into
    data/ (this is what happens in Google Colab).
    """
    places = []
    if data_dir is not None:
        places.append(os.path.join(data_dir, filename))
    places += [os.path.join("data", filename), os.path.join("..", "data", filename)]
    for path in places:
        if os.path.exists(path):
            return path
    if not download:
        raise FileNotFoundError(
            f"{filename} not found in {places}. Put the file in a data/ folder "
            "(see Section 5 of the course outline).")
    os.makedirs("data", exist_ok=True)
    target = os.path.join("data", filename)
    url = COURSE_REPO_RAW.rstrip("/") + "/data/" + filename
    if verbose:
        print(f"Downloading {filename} from the course repository ...")
    try:
        urllib.request.urlretrieve(url, target)
    except Exception as err:                         # no internet, wrong address, ...
        raise FileNotFoundError(
            f"Could not download {url} ({err}). Upload {filename} to the Colab "
            "session (Files panel -> Upload) and run the cell again.") from err
    return target


def _check(condition, message):
    if not condition:
        raise ValueError("Data check failed: " + message)


# ---------------------------------------------------------------------------
# AI4I 2020
# ---------------------------------------------------------------------------
def load_ai4i(path=None, verbose=True):
    """Load AI4I 2020, rename the columns and check the file.

    Returns a DataFrame with simple column names (see AI4I_RENAME) and
    product_type as a categorical column with the order L < M < H.
    """
    path = path or find_data_file(AI4I_FILE, verbose=verbose)
    raw = pd.read_csv(path, encoding="utf-8-sig")    # the UCI file starts with a byte-order mark

    missing_cols = [c for c in AI4I_RENAME if c not in raw.columns]
    _check(not missing_cols, f"columns not found in {path}: {missing_cols}. "
                             "Is this the original ai4i2020.csv from UCI?")
    df = raw.rename(columns=AI4I_RENAME)[list(AI4I_RENAME.values())]

    _check(len(df) == AI4I_EXPECTED_ROWS, f"expected {AI4I_EXPECTED_ROWS} rows, found {len(df)}.")
    _check(int(df.isna().sum().sum()) == 0, "the file has missing values.")
    _check(df["udi"].is_unique, "UDI values are not unique.")
    _check(set(df["product_type"].unique()) <= {"L", "M", "H"}, "unknown product type.")
    for col in [AI4I_TARGET] + AI4I_FAILURE_MODES:
        _check(set(df[col].unique()) <= {0, 1}, f"{col} should only contain 0 and 1.")

    df["product_type"] = pd.Categorical(df["product_type"], categories=["L", "M", "H"], ordered=True)
    for col in [AI4I_TARGET] + AI4I_FAILURE_MODES:
        df[col] = df[col].astype(int)

    if verbose:
        n_fail = int(df[AI4I_TARGET].sum())
        print(f"AI4I 2020: {len(df):,} rows, {df.shape[1]} columns, no missing values.")
        print(f"Machine failures: {n_fail} ({100 * n_fail / len(df):.2f} % of rows).")
        print("Failure-mode columns (TWF, HDF, PWF, OSF, RNF) are labels only - never model inputs.")
    return df


def add_physics_features(df):
    """Add the two Week 3 features (returns a new DataFrame).

    power_W     = torque * angular speed = torque_Nm * rot_speed_rpm * 2*pi/60
    temp_diff_K = process temperature - air temperature
    """
    out = df.copy()
    out["power_W"] = out["torque_Nm"] * out["rot_speed_rpm"] * 2.0 * np.pi / 60.0
    out["temp_diff_K"] = out["process_temp_K"] - out["air_temp_K"]
    return out


def ai4i_inconsistent_labels(df):
    """Rows where machine_failure disagrees with the failure-mode flags.

    Returns two DataFrames: (failure but no mode flag, mode flag but no failure).
    """
    any_mode = df[AI4I_FAILURE_MODES].sum(axis=1) > 0
    no_mode = df[(df[AI4I_TARGET] == 1) & ~any_mode]
    no_failure = df[(df[AI4I_TARGET] == 0) & any_mode]
    return no_mode, no_failure


def ai4i_X_y(df, features=None):
    """Model inputs X (all numeric) and target y for tree-based models.

    product_type is coded as product_type_code = 0 (L), 1 (M), 2 (H); the
    order is meaningful (product quality), so trees can split on it.
    The failure-mode columns are never included.
    """
    data = add_physics_features(df) if "power_W" not in df.columns else df.copy()
    data["product_type_code"] = data["product_type"].cat.codes.astype(int)
    if features is None:
        features = ["product_type_code"] + AI4I_NUMERIC + AI4I_ENGINEERED
    leaked = [c for c in features if c in AI4I_FAILURE_MODES or c == AI4I_TARGET]
    _check(not leaked, f"{leaked} must not be model inputs (data leakage).")
    return data[features], data[AI4I_TARGET]


def ai4i_split(df, test_size=0.2, random_state=42):
    """The course train/test split: stratified 80/20, fixed seed.

    Returns X_train, X_test, y_train, y_test (inputs from ai4i_X_y).
    Weeks 5 and 6 use exactly this split.
    """
    from sklearn.model_selection import train_test_split
    X, y = ai4i_X_y(df)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


# ---------------------------------------------------------------------------
# 3D printer dataset
# ---------------------------------------------------------------------------
def load_printer(path=None, verbose=True):
    """Load the 3D-printer dataset, fix the column name and check the file.

    material and infill_pattern become categorical columns.
    """
    path = path or find_data_file(PRINTER_FILE, verbose=verbose)
    raw = pd.read_csv(path, encoding="utf-8-sig")
    df = raw.rename(columns=PRINTER_RENAME)

    expected = PRINTER_SETTINGS + PRINTER_TARGETS
    missing_cols = [c for c in expected if c not in df.columns]
    _check(not missing_cols, f"columns not found in {path}: {missing_cols}. "
                             "Is this data.csv from the Kaggle dataset 'afumetto/3dprinter'?")
    df = df[expected]

    _check(40 <= len(df) <= 60, f"expected about {PRINTER_EXPECTED_ROWS} rows, found {len(df)}.")
    _check(int(df.isna().sum().sum()) == 0, "the file has missing values.")
    _check(set(df["material"].unique()) <= {"abs", "pla"}, "unknown material.")
    _check(set(df["infill_pattern"].unique()) <= {"grid", "honeycomb"}, "unknown infill pattern.")
    for col in PRINTER_CATEGORICAL:
        df[col] = pd.Categorical(df[col].astype(str), categories=sorted(df[col].astype(str).unique()))

    if verbose:
        print(f"3D printer data: {len(df)} prints, {df.shape[1]} columns, no missing values.")
        print("Column 'tension_strenght' renamed to 'tensile_strength'.")
        if linked_settings_report(df)["linked"]:
            print("Note: bed_temperature and fan_speed are fixed by material + nozzle_temperature "
                  "(not used as model inputs).")
    return df


def linked_settings_report(df):
    """Check whether bed temperature and fan speed are fixed by material + nozzle temperature.

    Returns a dict: {"linked": bool, "bed_temperature": int, "fan_speed": int}
    where the numbers are the largest count of different values found for one
    (material, nozzle_temperature) pair (1 = completely fixed).
    """
    groups = df.groupby(["material", "nozzle_temperature"], observed=True)
    result = {col: int(groups[col].nunique().max()) for col in PRINTER_LINKED}
    result["linked"] = all(result[col] == 1 for col in PRINTER_LINKED)
    return result


def printer_paired_settings(df, material, nozzle_temperature):
    """Bed temperature and fan speed that were used in the data with this
    material and nozzle temperature (None if this pair was never printed).

    The models do not use these two columns, but a recommended recipe should
    still use the values that were actually tested with it.
    """
    rows = df[(df["material"].astype(str) == material)
              & (df["nozzle_temperature"] == nozzle_temperature)]
    if rows.empty:
        return None
    return {col: rows[col].iloc[0].item() for col in PRINTER_LINKED}


def printer_X(df):
    """Numeric model inputs for the 3D-printer data (no bed temperature, no fan speed).

    material -> material_pla (1 = PLA, 0 = ABS)
    infill_pattern -> pattern_honeycomb (1 = honeycomb, 0 = grid)
    Works for the dataset and for a table of candidate settings.
    """
    X = pd.DataFrame(index=df.index)
    X["layer_height"] = df["layer_height"].astype(float)
    X["wall_thickness"] = df["wall_thickness"].astype(float)
    X["infill_density"] = df["infill_density"].astype(float)
    X["pattern_honeycomb"] = (df["infill_pattern"].astype(str) == "honeycomb").astype(int)
    X["nozzle_temperature"] = df["nozzle_temperature"].astype(float)
    X["print_speed"] = df["print_speed"].astype(float)
    X["material_pla"] = (df["material"].astype(str) == "pla").astype(int)
    return X


# ---------------------------------------------------------------------------
# Command-line check
# ---------------------------------------------------------------------------
def main():
    print(f"course_data {__version__}\n")
    df = load_ai4i()
    modes = df[AI4I_FAILURE_MODES].sum()
    print("Failures per mode:", ", ".join(f"{m} {int(n)}" for m, n in modes.items()))
    no_mode, no_failure = ai4i_inconsistent_labels(df)
    print(f"Label quirks: {len(no_mode)} failures without a mode flag, "
          f"{len(no_failure)} mode flags without a failure (kept as they are).")
    print("Product types:", df["product_type"].value_counts().sort_index().to_dict())
    if int(df[AI4I_TARGET].sum()) != AI4I_EXPECTED_FAILURES:
        print(f"WARNING: expected {AI4I_EXPECTED_FAILURES} failures.")
    print()
    pr = load_printer()
    print("Prints per material:", pr["material"].value_counts().sort_index().to_dict())
    rep = linked_settings_report(pr)
    print(f"Linked settings: {rep}")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
