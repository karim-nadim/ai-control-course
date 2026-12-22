"""Unit tests for course_data.py (run: pytest -q)."""
import os
import pathlib

import numpy as np
import pandas as pd
import pytest

import course_data as cd

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ai4i():
    return cd.load_ai4i(path=str(REPO / "data" / cd.AI4I_FILE), verbose=False)


@pytest.fixture(scope="module")
def printer():
    return cd.load_printer(path=str(REPO / "data" / cd.PRINTER_FILE), verbose=False)


# ---------------------------------------------------------------- AI4I
def test_ai4i_shape_and_names(ai4i):
    assert ai4i.shape == (10_000, 14)
    assert list(ai4i.columns) == list(cd.AI4I_RENAME.values())
    assert not any("[" in c or " " in c for c in ai4i.columns)


def test_ai4i_counts(ai4i):
    assert int(ai4i["machine_failure"].sum()) == 339
    assert ai4i[cd.AI4I_FAILURE_MODES].sum().to_dict() == {"TWF": 46, "HDF": 115, "PWF": 95, "OSF": 98, "RNF": 19}
    assert ai4i["product_type"].value_counts().to_dict() == {"L": 6000, "M": 2997, "H": 1003}


def test_ai4i_types(ai4i):
    assert isinstance(ai4i["product_type"].dtype, pd.CategoricalDtype)
    assert list(ai4i["product_type"].cat.categories) == ["L", "M", "H"]
    assert ai4i["machine_failure"].dtype.kind == "i"


def test_inconsistent_labels(ai4i):
    no_mode, no_failure = cd.ai4i_inconsistent_labels(ai4i)
    assert len(no_mode) == 9 and len(no_failure) == 18
    assert int(no_failure["RNF"].sum()) == 18


def test_physics_features(ai4i):
    f = cd.add_physics_features(ai4i)
    row = f.iloc[0]
    assert row["power_W"] == pytest.approx(42.8 * 1551 * 2 * np.pi / 60)
    assert row["temp_diff_K"] == pytest.approx(308.6 - 298.1)
    assert "power_W" not in ai4i.columns          # the input is not changed


def test_documented_rules_match_labels(ai4i):
    f = cd.add_physics_features(ai4i)
    pwf_rule = (f["power_W"] < 3500) | (f["power_W"] > 9000)
    hdf_rule = (f["temp_diff_K"] < 8.6) & (f["rot_speed_rpm"] < 1380)
    assert (pwf_rule == (f["PWF"] == 1)).all()
    assert (hdf_rule == (f["HDF"] == 1)).all()


def test_X_y_has_no_leakage(ai4i):
    X, y = cd.ai4i_X_y(ai4i)
    assert not set(X.columns) & set(cd.AI4I_FAILURE_MODES + [cd.AI4I_TARGET])
    assert X.shape == (10_000, 8) and (X.dtypes != object).all()
    assert set(X["product_type_code"].unique()) == {0, 1, 2}
    with pytest.raises(ValueError, match="leakage"):
        cd.ai4i_X_y(ai4i, features=["torque_Nm", "HDF"])


def test_split_is_stratified_and_fixed(ai4i):
    a = cd.ai4i_split(ai4i)
    b = cd.ai4i_split(ai4i)
    X_train, X_test, y_train, y_test = a
    assert len(X_train) == 8000 and len(X_test) == 2000
    assert int(y_test.sum()) == 68
    assert a[1].index.equals(b[1].index)          # same split every time


def test_bad_ai4i_file_gives_clear_error(tmp_path):
    bad = tmp_path / "ai4i2020.csv"
    pd.DataFrame({"a": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="columns not found"):
        cd.load_ai4i(path=str(bad), verbose=False)


# ---------------------------------------------------------------- 3D printer
def test_printer_load(printer):
    assert printer.shape == (50, 12)
    assert "tensile_strength" in printer.columns and "tension_strenght" not in printer.columns
    for col in cd.PRINTER_CATEGORICAL:
        assert isinstance(printer[col].dtype, pd.CategoricalDtype)


def test_printer_linked_settings(printer):
    rep = cd.linked_settings_report(printer)
    assert rep == {"bed_temperature": 1, "fan_speed": 1, "linked": True}
    assert cd.printer_paired_settings(printer, "pla", 220) == {"bed_temperature": 80, "fan_speed": 100}
    assert cd.printer_paired_settings(printer, "abs", 220) == {"bed_temperature": 60, "fan_speed": 0}
    assert cd.printer_paired_settings(printer, "pla", 250) is None


def test_printer_X(printer):
    X = cd.printer_X(printer)
    assert list(X.columns) == ["layer_height", "wall_thickness", "infill_density", "pattern_honeycomb",
                               "nozzle_temperature", "print_speed", "material_pla"]
    assert not set(X.columns) & set(cd.PRINTER_LINKED)
    assert X["material_pla"].sum() == 25
    # works on a plain table of candidates (strings, not categoricals)
    cand = pd.DataFrame([{"layer_height": 0.1, "wall_thickness": 5, "infill_density": 50, "infill_pattern": "grid",
                          "nozzle_temperature": 210, "print_speed": 60, "material": "pla"}])
    assert cd.printer_X(cand).iloc[0].tolist() == [0.1, 5, 50, 0, 210, 60, 1]


# ---------------------------------------------------------------- finding / downloading files
def test_find_local_then_parent(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.csv").write_text("a\n1\n")
    sub = tmp_path / "notebooks"
    sub.mkdir()
    monkeypatch.chdir(sub)
    assert cd.find_data_file("x.csv", download=False) == os.path.join("..", "data", "x.csv")


def test_download_when_missing(tmp_path, monkeypatch):
    """Simulates Colab: no data folder, the file is fetched from COURSE_REPO_RAW (here a file:// URL)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cd, "COURSE_REPO_RAW", REPO.as_uri())
    path = cd.find_data_file(cd.PRINTER_FILE, verbose=False)
    assert path == os.path.join("data", cd.PRINTER_FILE) and os.path.exists(path)
    assert cd.load_printer(verbose=False).shape == (50, 12)


def test_download_failure_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cd, "COURSE_REPO_RAW", (tmp_path / "nowhere").as_uri())
    with pytest.raises(FileNotFoundError, match="Upload"):
        cd.find_data_file("missing.csv", verbose=False)
