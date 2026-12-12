"""Loading, validation and cleaning of the tabular data (Participant 1).

Two data sources are handled here:

* MAGIC Gamma Telescope: 19,020 simulated air showers, 10 Hillas image
  parameters and a class label (g = gamma ray, h = hadron background).
* GWTC-1 (confident events): the first gravitational-wave catalogue of
  LIGO/Virgo, one row per event.

Course links
------------
* PW3 task 1 / PW4 A2: load with pandas, check NaN and duplicates, and remove
  duplicates BEFORE any split (a repeated row would land in both train and
  test and inflate the score).
* PW4 A1: raw data is saved once to ``data/processed`` so later steps do not
  depend on the internet.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# MAGIC
# --------------------------------------------------------------------------
MAGIC_FEATURES = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist",
]
MAGIC_CLASS = "class"
MAGIC_CLASSES = ("g", "h")  # g = gamma, h = hadron

# Physical limits of the Hillas parameters (inclusive). fAsym, fM3Long and
# fM3Trans can be negative, so they have no bounds.
MAGIC_BOUNDS = {
    "fLength": (0.0, np.inf),   # mm, major axis of the ellipse
    "fWidth": (0.0, np.inf),    # mm, minor axis
    "fSize": (0.0, np.inf),     # log10 of the total pixel content
    "fConc": (0.0, 1.0),        # ratio, two brightest pixels / fSize
    "fConc1": (0.0, 1.0),       # ratio, brightest pixel / fSize
    "fAlpha": (0.0, 90.0),      # degrees, angle of the major axis
    "fDist": (0.0, np.inf),     # mm, distance centre-to-ellipse
}


def load_magic(path: str | Path) -> pd.DataFrame:
    """Read the MAGIC file, with or without a header line.

    The UCI file ``magic04.data`` has no header; the Kaggle copy usually has
    one (and sometimes an extra index column). Both are accepted. The result
    holds exactly the 10 features and the ``class`` column.
    """
    path = Path(path)
    df = pd.read_csv(path)
    if not set(MAGIC_FEATURES).issubset(df.columns):
        df = pd.read_csv(path, header=None, names=MAGIC_FEATURES + [MAGIC_CLASS])
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    missing = [c for c in MAGIC_FEATURES + [MAGIC_CLASS] if c not in df.columns]
    if missing:
        raise ValueError(f"MAGIC file {path} lacks columns {missing}; found {list(df.columns)}")
    return df[MAGIC_FEATURES + [MAGIC_CLASS]].copy()


def clean_magic(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw MAGIC table and return ``(clean_df, report)``.

    Steps (the order matters):
    1. force the 10 features to float; text that is not a number becomes NaN
    2. turn +-inf into NaN
    3. normalise the class label (strip, lower case) and mark unknown labels
    4. drop rows with any NaN or unknown label
    5. drop fully duplicated rows
    The report counts what happened at every step, so the numbers in the
    Data section of the paper come from the code, not from memory.
    """
    feat = raw[MAGIC_FEATURES]
    numeric = feat.apply(pd.to_numeric, errors="coerce").astype("float64")

    n_nan_original = int(feat.isna().to_numpy().sum())
    n_coerced = int((numeric.isna() & feat.notna()).to_numpy().sum())
    n_inf = int(np.isinf(numeric.to_numpy()).sum())
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    cls = raw[MAGIC_CLASS].astype(str).str.strip().str.lower()
    bad_class = ~cls.isin(MAGIC_CLASSES)

    out = numeric.copy()
    out[MAGIC_CLASS] = cls.to_numpy()
    drop_mask = numeric.isna().any(axis=1).to_numpy() | bad_class.to_numpy()
    n_dropped_bad = int(drop_mask.sum())
    out = out.loc[~drop_mask]

    n_duplicates = int(out.duplicated().sum())
    out = out.drop_duplicates().reset_index(drop=True)
    out[MAGIC_CLASS] = pd.Categorical(out[MAGIC_CLASS], categories=list(MAGIC_CLASSES))
    out["is_gamma"] = (out[MAGIC_CLASS] == "g").astype("int8")

    n_gamma = int((out[MAGIC_CLASS] == "g").sum())
    n_hadron = int((out[MAGIC_CLASS] == "h").sum())
    report = {
        "n_raw_rows": int(len(raw)),
        "n_nan_cells_original": n_nan_original,
        "n_non_numeric_cells": n_coerced,
        "n_inf_cells": n_inf,
        "n_unknown_class_rows": int(bad_class.sum()),
        "n_rows_dropped_nan_inf_class": n_dropped_bad,
        "n_duplicate_rows_removed": n_duplicates,
        "n_clean_rows": int(len(out)),
        "n_gamma": n_gamma,
        "n_hadron": n_hadron,
        "gamma_fraction": round(n_gamma / max(len(out), 1), 4),
    }
    return out, report


def validate_magic(df: pd.DataFrame, strict: bool = True) -> dict:
    """Check that the cleaned table is complete and physically sensible.

    Returns ``{feature: number of values outside the physical range}``.
    With ``strict=True`` a ValueError is raised on any problem.
    """
    problems = []
    needed = MAGIC_FEATURES + [MAGIC_CLASS]
    absent = [c for c in needed if c not in df.columns]
    if absent:
        problems.append(f"missing columns {absent}")
    else:
        if df[MAGIC_FEATURES].isna().to_numpy().any():
            problems.append("NaN in features")
        if np.isinf(df[MAGIC_FEATURES].to_numpy(dtype=float)).any():
            problems.append("inf in features")
        if df[MAGIC_CLASS].isna().any():
            problems.append("NaN in class")

    violations = {}
    for feat, (lo, hi) in MAGIC_BOUNDS.items():
        if feat in df.columns:
            n_bad = int(((df[feat] < lo) | (df[feat] > hi)).sum())
            violations[feat] = n_bad
            if n_bad:
                problems.append(f"{feat}: {n_bad} values outside [{lo}, {hi}]")
    if strict and problems:
        raise ValueError("MAGIC validation failed: " + "; ".join(problems))
    return violations


# --------------------------------------------------------------------------
# GWTC-1
# --------------------------------------------------------------------------
# Quantities kept from the catalogue. For each one the clean table gets
# <q>, <q>_err_lo, <q>_err_hi (errors are positive numbers).
GWTC_QUANTITIES = [
    "mass_1_source", "mass_2_source", "luminosity_distance",
    "network_matched_filter_snr", "chi_eff", "chirp_mass_source",
]
GWTC_REQUIRED = GWTC_QUANTITIES[:4]
_NAME_ALIASES = ["commonName", "common_name", "name", "event", "id"]
_GPS_ALIASES = ["GPS", "gps", "gps_time"]


def load_gwtc1(path: str | Path) -> pd.DataFrame:
    """Read the GWTC-1 CSV as it is (no cleaning)."""
    return pd.read_csv(path)


def _col_map(columns) -> dict:
    return {str(c).lower(): c for c in columns}


def _find(cmap: dict, names: list[str]):
    for name in names:
        if name.lower() in cmap:
            return cmap[name.lower()]
    return None


def _detect_error_convention(raw: pd.DataFrame, cmap: dict) -> str:
    """Work out how ``<q>_lower`` / ``<q>_upper`` are stored.

    * ``offset_signed``: lower <= 0 and upper >= 0, both relative to the
      central value (GWOSC style: mass = 35.6, lower = -3.1, upper = +4.7)
    * ``bounds``: absolute lower and upper limits around the central value
    * ``offset_abs``: both errors stored as positive numbers
    The decision uses the first strictly positive quantity that has errors.
    """
    for q in ("mass_1_source", "luminosity_distance", "mass_2_source"):
        c = _find(cmap, [q])
        lo = _find(cmap, [q + "_lower"])
        hi = _find(cmap, [q + "_upper"])
        if c is None or lo is None or hi is None:
            continue
        cen = pd.to_numeric(raw[c], errors="coerce")
        lov = pd.to_numeric(raw[lo], errors="coerce")
        hiv = pd.to_numeric(raw[hi], errors="coerce")
        ok = cen.notna() & lov.notna() & hiv.notna()
        if not ok.any():
            continue
        if (lov[ok] <= 0).all():
            return "offset_signed"
        if (lov[ok] <= cen[ok]).all() and (hiv[ok] >= cen[ok]).all():
            return "bounds"
        return "offset_abs"
    return "offset_signed"


def _errors(central: np.ndarray, lo: np.ndarray, hi: np.ndarray, convention: str):
    """Convert catalogue limits to two positive errors (below, above)."""
    if convention == "bounds":
        err_lo = np.clip(central - lo, 0, None)
        err_hi = np.clip(hi - central, 0, None)
    else:  # offset_signed or offset_abs
        err_lo = np.abs(lo)
        err_hi = np.abs(hi)
    return err_lo, err_hi


def clean_gwtc1(raw: pd.DataFrame, expected_rows: int = 11) -> tuple[pd.DataFrame, dict]:
    """Select the physical columns of GWTC-1, validate them, return ``(clean, report)``.

    Rows are never dropped for missing *optional* values (with 11 events every
    row counts); only a missing required value removes a row, and the report
    says how many.
    """
    cmap = _col_map(raw.columns)
    cols = {q: _find(cmap, [q]) for q in GWTC_QUANTITIES}
    for q in GWTC_REQUIRED:
        if cols[q] is None:
            raise ValueError(
                f"Required GWTC-1 column '{q}' not found. Available columns: {list(raw.columns)}"
            )
    name_col = _find(cmap, _NAME_ALIASES)
    gps_col = _find(cmap, _GPS_ALIASES)
    convention = _detect_error_convention(raw, cmap)

    out = pd.DataFrame(index=raw.index)
    if name_col is not None:
        out["name"] = raw[name_col].astype(str).str.strip()
    else:
        out["name"] = [f"event_{i}" for i in range(len(raw))]
    if gps_col is not None:
        out["gps"] = pd.to_numeric(raw[gps_col], errors="coerce")

    n_missing_error_values = 0
    for q, c in cols.items():
        if c is None:
            continue
        central = pd.to_numeric(raw[c], errors="coerce").to_numpy(dtype=float)
        lo_c = _find(cmap, [q + "_lower"])
        hi_c = _find(cmap, [q + "_upper"])
        if lo_c is not None and hi_c is not None:
            lo = pd.to_numeric(raw[lo_c], errors="coerce").to_numpy(dtype=float)
            hi = pd.to_numeric(raw[hi_c], errors="coerce").to_numpy(dtype=float)
            err_lo, err_hi = _errors(central, lo, hi, convention)
        else:
            err_lo = np.full(len(raw), np.nan)
            err_hi = np.full(len(raw), np.nan)
        n_missing_error_values += int(np.isnan(err_lo).sum() + np.isnan(err_hi).sum())
        out[q] = central
        out[q + "_err_lo"] = err_lo
        out[q + "_err_hi"] = err_hi

    n_raw = len(out)
    missing_req = out[list(GWTC_REQUIRED)].isna().any(axis=1)
    out = out.loc[~missing_req].reset_index(drop=True)

    # --- range validation (strict) ---
    for q in GWTC_REQUIRED:
        if (out[q] <= 0).any():
            raise ValueError(f"GWTC-1: non-positive values in '{q}'")
    if "chi_eff" in out.columns and ((out["chi_eff"] < -1) | (out["chi_eff"] > 1)).any():
        raise ValueError("GWTC-1: chi_eff outside [-1, 1]")

    # --- convention: mass_1 >= mass_2 ---
    swap = (out["mass_1_source"] < out["mass_2_source"]).to_numpy()
    n_swapped = int(swap.sum())
    if n_swapped:
        for suffix in ("", "_err_lo", "_err_hi"):
            a, b = "mass_1_source" + suffix, "mass_2_source" + suffix
            out.loc[swap, [a, b]] = out.loc[swap, [b, a]].to_numpy()

    report = {
        "n_raw_rows": n_raw,
        "n_clean_rows": int(len(out)),
        "n_rows_dropped_missing_required": int(missing_req.sum()),
        "expected_rows": expected_rows,
        "matches_expected_rows": bool(len(out) == expected_rows),
        "error_convention_detected": convention,
        "n_mass_order_swapped": n_swapped,
        "n_missing_error_values": n_missing_error_values,
        "optional_columns_missing": ";".join(q for q, c in cols.items() if c is None) or "none",
    }
    return out, report


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def report_to_frame(report: dict) -> pd.DataFrame:
    """Turn a report dictionary into a two-column table (item, value)."""
    return pd.DataFrame({"item": list(report.keys()), "value": list(report.values())})


def save_table(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Save a DataFrame to CSV, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    return path
