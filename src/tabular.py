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


# ===== STATISTICS =====


SEED = 42
CLASS_NAMES = {"g": "gamma", "h": "hadron"}


# --------------------------------------------------------------------------
# MAGIC: descriptive statistics
# --------------------------------------------------------------------------
def _class_values(df: pd.DataFrame, feature: str, cls: str) -> np.ndarray:
    return df.loc[df[MAGIC_CLASS] == cls, feature].to_numpy(dtype=float)


def describe_by_class(df: pd.DataFrame, features: list[str] = MAGIC_FEATURES) -> pd.DataFrame:
    """Mean, std, median, quartiles, IQR, skewness and excess kurtosis per class.

    The Hillas parameters are strongly skewed with long tails, so the median
    and the IQR (Q3 - Q1) describe them better than the mean and the std:
    one extreme shower moves the mean, but not the median.
    """
    rows = []
    for feat in features:
        for cls in ("g", "h"):
            x = _class_values(df, feat, cls)
            q1, med, q3 = np.percentile(x, [25, 50, 75])
            rows.append({
                "feature": feat,
                "class": cls,
                "n": len(x),
                "mean": x.mean(),
                "std": x.std(ddof=1),
                "median": med,
                "q1": q1,
                "q3": q3,
                "iqr": q3 - q1,
                "skew": stats.skew(x),
                "excess_kurtosis": stats.kurtosis(x),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# MAGIC: normality
# --------------------------------------------------------------------------
def normality_table(
    df: pd.DataFrame,
    features: list[str] = MAGIC_FEATURES,
    seed: int = SEED,
    max_n: int = 5000,
) -> pd.DataFrame:
    """Numerical normality checks for every (feature, class).

    * Shapiro-Wilk on a random subsample of at most ``max_n`` values:
      scipy states that its p-value is not reliable above 5000 points.
    * D'Agostino-Pearson (``scipy.stats.normaltest``) on ALL values: it
      combines skewness and kurtosis and works for large n.
    * skewness and excess kurtosis (both 0 for a normal distribution).

    With n of the order of 10^4 any tiny deviation gives p < 0.05, so the
    verdict also uses |skew| > 1 and must be read together with the Q-Q plots.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for feat in features:
        for cls in ("g", "h"):
            x = _class_values(df, feat, cls)
            sample = x if len(x) <= max_n else rng.choice(x, size=max_n, replace=False)
            w, p_sw = stats.shapiro(sample)
            k2, p_k2 = stats.normaltest(x)
            skew = stats.skew(x)
            rows.append({
                "feature": feat,
                "class": cls,
                "n": len(x),
                "shapiro_n_used": len(sample),
                "shapiro_W": w,
                "shapiro_p": p_sw,
                "dagostino_k2": k2,
                "dagostino_p": p_k2,
                "skew": skew,
                "excess_kurtosis": stats.kurtosis(x),
                "verdict": "not normal" if (p_sw < 0.05 or p_k2 < 0.05) else "approx. normal",
                "strongly_skewed": bool(abs(skew) > 1),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# MAGIC: gamma vs hadron
# --------------------------------------------------------------------------
def holm_adjust(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate).

    Sort the m p-values ascending; the k-th smallest (k = 0, 1, ...) is
    multiplied by (m - k); then the running maximum keeps the order and the
    result is capped at 1.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def _effect_label(delta: float) -> str:
    """Conventional wording for |Cliff's delta| (Romano et al., 2006)."""
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def compare_classes(
    df: pd.DataFrame,
    features: list[str] = MAGIC_FEATURES,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Mann-Whitney U test gamma vs hadron for every feature, with effect size.

    Why this test: the features are not normal (see ``normality_table``), so
    the t-test is not appropriate; Mann-Whitney compares ranks and does not
    assume a distribution.

    Why an effect size: with ~19,000 rows the p-value is tiny for almost any
    difference, so p alone says little. From the U statistic of the first
    sample (gamma):

        AUC     = U / (n_g * n_h)   probability that a random gamma shower
                                    has a larger value than a random hadron
        delta   = 2 * AUC - 1       Cliff's delta (rank-biserial), in [-1, 1]

    delta > 0: gamma values tend to be larger; |delta| near 1: the feature
    alone separates the classes.
    The 10 p-values are corrected with Holm's method.
    """
    rows = []
    for feat in features:
        g = _class_values(df, feat, "g")
        h = _class_values(df, feat, "h")
        res = stats.mannwhitneyu(g, h, alternative="two-sided", method="asymptotic")
        u = float(res.statistic)
        auc = u / (len(g) * len(h))
        delta = 2.0 * auc - 1.0
        rows.append({
            "feature": feat,
            "n_gamma": len(g),
            "n_hadron": len(h),
            "median_gamma": float(np.median(g)),
            "median_hadron": float(np.median(h)),
            "U": u,
            "p_raw": float(res.pvalue),
            "auc": auc,
            "cliffs_delta": delta,
            "effect": _effect_label(delta),
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_raw"].to_numpy())
    out["significant_holm"] = out["p_holm"] < alpha
    return out.sort_values("cliffs_delta", key=np.abs, ascending=False).reset_index(drop=True)


def spearman_matrix(df: pd.DataFrame, features: list[str] = MAGIC_FEATURES) -> pd.DataFrame:
    """Spearman rank correlation between the MAGIC features.

    Spearman needs only monotonic relations and is robust to the long tails.
    It shows which features carry the same information (e.g. fConc and fConc1).
    """
    return df[features].corr(method="spearman")


# --------------------------------------------------------------------------
# GWTC-1: derived masses with uncertainties (Monte Carlo)
# --------------------------------------------------------------------------
def chirp_mass(m1, m2):
    """Chirp mass  M = (m1 m2)^(3/5) / (m1 + m2)^(1/5).

    It is the combination of the two masses that sets how fast the
    gravitational-wave frequency rises, so it is the best-measured mass.
    """
    m1 = np.asarray(m1, dtype=float)
    m2 = np.asarray(m2, dtype=float)
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def split_normal_samples(center, err_lo, err_hi, n, rng) -> np.ndarray:
    """Draw ``n`` values from an asymmetric ("split") normal distribution.

    A catalogue quotes x (+err_hi / -err_lo). Take z ~ N(0, 1): if z >= 0 the
    value is center + z * err_hi, otherwise center + z * err_lo. Then the
    16th and 84th percentiles of the samples fall at center - err_lo and
    center + err_hi (about).
    """
    z = rng.standard_normal(n)
    return center + np.where(z >= 0, z * err_hi, z * err_lo)


def propagate_masses(summary: pd.DataFrame, n_samples: int = 20000, seed: int = SEED) -> pd.DataFrame:
    """Monte Carlo propagation of the mass errors to q, chirp mass and total mass.

    For every event: sample m1 and m2 from split normals, compute the derived
    quantity for each sample, report the median and the 16th / 84th
    percentiles as (median, err_lo, err_hi).

    Limitation (state it in the Discussion): m1 and m2 are sampled
    independently, but in the real posterior they are strongly
    anti-correlated, so the chirp-mass error from this method is
    overestimated.  q is defined as min/max, so it is always <= 1.
    Missing errors are treated as 0.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _, r in summary.iterrows():
        e = lambda col: float(np.nan_to_num(r[col], nan=0.0))  # noqa: E731
        m1 = split_normal_samples(r["mass_1_source"], e("mass_1_source_err_lo"), e("mass_1_source_err_hi"), n_samples, rng)
        m2 = split_normal_samples(r["mass_2_source"], e("mass_2_source_err_lo"), e("mass_2_source_err_hi"), n_samples, rng)
        m1, m2 = np.clip(m1, 1e-6, None), np.clip(m2, 1e-6, None)
        big, small = np.maximum(m1, m2), np.minimum(m1, m2)
        derived = {
            "mass_ratio": small / big,
            "chirp_mass": chirp_mass(big, small),
            "total_mass": big + small,
        }
        row = {"name": r["name"]}
        for key, samples in derived.items():
            p16, p50, p84 = np.percentile(samples, [16, 50, 84])
            row[f"{key}_med"] = p50
            row[f"{key}_err_lo"] = p50 - p16
            row[f"{key}_err_hi"] = p84 - p50
        rows.append(row)
    return pd.DataFrame(rows)


def gwtc1_summary(clean: pd.DataFrame, n_samples: int = 20000, seed: int = SEED) -> pd.DataFrame:
    """One row per event: catalogue values, central derived values, MC medians.

    ``*_central`` uses the central masses directly; ``*_med`` is the Monte
    Carlo median. For skewed errors they differ slightly. If the catalogue has
    ``chirp_mass_source`` it is compared with the computed value, which is a
    check of the formula and of the column units.
    """
    mc = propagate_masses(clean, n_samples=n_samples, seed=seed)
    out = clean.copy()
    out["total_mass_central"] = out["mass_1_source"] + out["mass_2_source"]
    out["mass_ratio_central"] = out["mass_2_source"] / out["mass_1_source"]
    out["chirp_mass_central"] = chirp_mass(out["mass_1_source"], out["mass_2_source"])
    out = out.merge(mc, on="name", how="left")
    if "chirp_mass_source" in out.columns:
        out["chirp_mass_rel_diff_vs_catalogue"] = (
            out["chirp_mass_central"] - out["chirp_mass_source"]
        ) / out["chirp_mass_source"]
    return out


# --------------------------------------------------------------------------
# GWTC-1: correlation with small n (Monte Carlo methods)
# --------------------------------------------------------------------------
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_bootstrap(x, y, n_boot: int = 10000, seed: int = SEED) -> dict:
    """Spearman rho with a bootstrap 95 % interval and a permutation p-value.

    * bootstrap: resample the events with replacement n_boot times and
      recompute rho; the 2.5th and 97.5th percentiles give the interval.
      It shows how much rho depends on which few events are in the sample.
    * permutation test: shuffle y n_boot times (this destroys any link with
      x) and count how often |rho_shuffled| >= |rho_observed|;
      p = (1 + count) / (1 + n_boot).
    Both are Monte Carlo methods and need no normality assumption, which is
    useful with n = 11.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    rho = _spearman(x, y)

    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = _spearman(x[idx], y[idx])
    boot = boot[np.isfinite(boot)]

    perm = np.empty(n_boot)
    for i in range(n_boot):
        perm[i] = _spearman(x, rng.permutation(y))
    perm = perm[np.isfinite(perm)]
    p_perm = (1 + int((np.abs(perm) >= abs(rho) - 1e-12).sum())) / (1 + len(perm))

    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
    return {"rho": rho, "ci95_lo": float(ci_lo), "ci95_hi": float(ci_hi), "p_perm": float(p_perm)}


def gwtc1_correlations(summary: pd.DataFrame, n_boot: int = 10000, seed: int = SEED) -> pd.DataFrame:
    """Correlation of three quantities with the luminosity distance.

    Reported for each pair: Spearman rho (+ bootstrap interval, permutation
    p), Pearson r on the raw values and on log10 values, with n.

    Interpretation warning (PW3, correlation vs causation): a strong rho
    between mass and distance is a *selection effect*: heavier mergers are
    louder, so the detectors see them from farther away. It does not mean
    that distance changes the mass. With n = 11 one event (the nearby,
    light neutron-star merger) can drive the whole correlation.
    """
    pairs = [
        ("total_mass_central", "luminosity_distance"),
        ("chirp_mass_central", "luminosity_distance"),
        ("network_matched_filter_snr", "luminosity_distance"),
    ]
    rows = []
    for a, b in pairs:
        x = summary[a].to_numpy(dtype=float)
        y = summary[b].to_numpy(dtype=float)
        sp = spearman_bootstrap(x, y, n_boot=n_boot, seed=seed)
        r_raw, p_raw = stats.pearsonr(x, y)
        r_log, p_log = stats.pearsonr(np.log10(x), np.log10(y))
        rows.append({
            "x": a, "y": b, "n": len(x),
            "spearman_rho": sp["rho"],
            "spearman_ci95_lo": sp["ci95_lo"],
            "spearman_ci95_hi": sp["ci95_hi"],
            "spearman_p_permutation": sp["p_perm"],
            "pearson_r_raw": r_raw, "pearson_p_raw": p_raw,
            "pearson_r_log10": r_log, "pearson_p_log10": p_log,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Paper-ready tables
# --------------------------------------------------------------------------
def format_p(p: float) -> str:
    """Readable p-value; scipy can underflow to 0.0 for very small values."""
    if p == 0 or p < 1e-300:
        return "<1e-300"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"


def magic_paper_table(summary: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    """Compact Table 1: median [Q1, Q3] per class, Cliff's delta, Holm p."""
    rows = []
    for feat in comparison["feature"]:
        cells = {}
        for cls in ("g", "h"):
            s = summary[(summary["feature"] == feat) & (summary["class"] == cls)].iloc[0]
            cells[cls] = f"{s['median']:.3g} [{s['q1']:.3g}, {s['q3']:.3g}]"
        c = comparison[comparison["feature"] == feat].iloc[0]
        rows.append({
            "feature": feat,
            "gamma median [Q1, Q3]": cells["g"],
            "hadron median [Q1, Q3]": cells["h"],
            "Cliff delta": f"{c['cliffs_delta']:+.2f}",
            "p (Holm)": format_p(c["p_holm"]),
        })
    return pd.DataFrame(rows)


def gwtc1_paper_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Compact Table 2: m1, m2, chirp mass, distance, SNR for each event."""
    def pm(v, lo, hi, nd=1):
        return f"{v:.{nd}f} (+{hi:.{nd}f}/-{lo:.{nd}f})"

    rows = []
    for _, r in summary.iterrows():
        rows.append({
            "event": r["name"],
            "m1 [Msun]": pm(r["mass_1_source"], r["mass_1_source_err_lo"], r["mass_1_source_err_hi"]),
            "m2 [Msun]": pm(r["mass_2_source"], r["mass_2_source_err_lo"], r["mass_2_source_err_hi"]),
            "chirp mass [Msun]": pm(r["chirp_mass_med"], r["chirp_mass_err_lo"], r["chirp_mass_err_hi"]),
            "d_L [Mpc]": pm(r["luminosity_distance"], r["luminosity_distance_err_lo"], r["luminosity_distance_err_hi"], 0),
            "SNR": f"{r['network_matched_filter_snr']:.1f}",
        })
    return pd.DataFrame(rows)


def df_to_latex_tabular(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame as a booktabs ``tabular`` (paste inside table / table*).

    Needs ``\\usepackage{booktabs}`` in the paper. Underscores and other
    special characters are escaped. No jinja2 dependency.
    """
    def esc(s) -> str:
        s = str(s)
        for ch in ("&", "%", "$", "#", "_", "{", "}"):
            s = s.replace(ch, "\\" + ch)
        return s

    cols = list(df.columns)
    spec = "l" + "r" * (len(cols) - 1)
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
             " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(v) for v in row.tolist()) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ===== FIGURES =====


try:  # one shared style for the whole team, if the file exists
    from .plot_style import apply_style  # type: ignore
except ImportError:  # fallback so this module also works alone
    def apply_style() -> None:
        plt.rcParams.update({
            "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
            "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
            "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        })

# Okabe-Ito colours (readable for colour-blind readers) + line styles (readable in grey)
COLORS = {"g": "#0072B2", "h": "#D55E00"}
LINESTYLES = {"g": "-", "h": "--"}
LABELS = {"g": "gamma", "h": "hadron"}

AXIS_LABELS = {
    "fLength": "fLength [mm]",
    "fWidth": "fWidth [mm]",
    "fSize": r"fSize [$\log_{10}$ photoelectrons]",
    "fConc": "fConc [ratio]",
    "fConc1": "fConc1 [ratio]",
    "fAsym": "fAsym [mm]",
    "fM3Long": "fM3Long [mm]",
    "fM3Trans": "fM3Trans [mm]",
    "fAlpha": r"fAlpha [deg]",
    "fDist": "fDist [mm]",
}


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_magic_distributions(
    df: pd.DataFrame,
    path: str | Path,
    features: tuple[str, ...] = ("fAlpha", "fLength", "fWidth", "fSize"),
) -> Path:
    """Figure 1: normalised histograms gamma vs hadron (one column wide).

    Each panel uses the same bins for both classes; the range is the 1st to
    99th percentile of the data, so extreme tail values do not squeeze the
    picture (say this in the caption). Dotted vertical lines mark the class
    medians.
    """
    apply_style()
    ncols = 2
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.45, 1.55 * nrows), squeeze=False)
    for ax, feat in zip(axes.ravel(), features):
        lo, hi = np.percentile(df[feat], [1, 99])
        bins = np.linspace(lo, hi, 51)
        for cls in ("g", "h"):
            x = df.loc[df[MAGIC_CLASS] == cls, feat].to_numpy(dtype=float)
            ax.hist(x, bins=bins, density=True, histtype="stepfilled",
                    color=COLORS[cls], alpha=0.30, linewidth=0)
            ax.hist(x, bins=bins, density=True, histtype="step",
                    color=COLORS[cls], linestyle=LINESTYLES[cls], linewidth=1.0,
                    label=LABELS[cls])
            ax.axvline(np.median(x), color=COLORS[cls], linestyle=":", linewidth=0.9)
        ax.set_xlabel(AXIS_LABELS.get(feat, feat))
        ax.set_yticks([])
    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    axes.ravel()[0].legend(frameon=False, loc="best")
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_magic_qq(
    df: pd.DataFrame,
    path: str | Path,
    features: tuple[str, ...] = ("fAlpha", "fLength", "fWidth", "fSize"),
) -> Path:
    """Supplementary figure: normal Q-Q plots (rows: classes, columns: features).

    If the data were normal the points would lie on the straight line. A
    curved, S-shaped or tail-bending pattern means skewness or heavy tails.
    """
    apply_style()
    fig, axes = plt.subplots(2, len(features), figsize=(7.0, 3.0), squeeze=False)
    for i, cls in enumerate(("g", "h")):
        for j, feat in enumerate(features):
            ax = axes[i, j]
            x = df.loc[df[MAGIC_CLASS] == cls, feat].to_numpy(dtype=float)
            stats.probplot(x, dist="norm", plot=ax)
            ax.set_title(f"{feat} ({LABELS[cls]})")
            pts, line = ax.get_lines()[0], ax.get_lines()[1]
            pts.set_markersize(1.5)
            pts.set_color(COLORS[cls])
            line.set_color("0.3")
            line.set_linewidth(0.8)
            ax.set_xlabel("theoretical quantiles" if i == 1 else "")
            ax.set_ylabel("ordered values" if j == 0 else "")
    fig.tight_layout()
    return _save(fig, path)


def plot_magic_correlation(
    corr: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Supplementary figure: Spearman correlation matrix of the 10 features."""
    apply_style()
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.index)
    fig.colorbar(im, ax=ax, label=r"Spearman $\rho$", shrink=0.85)
    fig.tight_layout()
    return _save(fig, path)


def plot_gwtc1_masses(
    summary: pd.DataFrame,
    path: str | Path,
    rho_text: str | None = None,
    label_events: tuple[str, ...] = ("GW150914", "GW170817", "GW170729"),
) -> Path:
    """Figure 2 (full width): (a) m1 vs m2, (b) distance vs chirp mass.

    Error bars are the 68 % limits from the catalogue (a) and from the Monte
    Carlo propagation (b). Colour is the network SNR, the same scale in both
    panels. The dashed line in (a) is m1 = m2 (mass ratio q = 1).
    ``rho_text`` is printed in (b), e.g. the Spearman coefficient. Only the
    events in ``label_events`` are named; with 11 points close together,
    labelling all of them makes the plot unreadable.
    """
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    snr = summary["network_matched_filter_snr"].to_numpy(dtype=float)
    vmin, vmax = float(np.min(snr)), float(np.max(snr))

    # (a) component masses
    m1, m2 = summary["mass_1_source"].to_numpy(), summary["mass_2_source"].to_numpy()
    ax1.errorbar(
        m1, m2,
        xerr=[summary["mass_1_source_err_lo"].fillna(0), summary["mass_1_source_err_hi"].fillna(0)],
        yerr=[summary["mass_2_source_err_lo"].fillna(0), summary["mass_2_source_err_hi"].fillna(0)],
        fmt="none", ecolor="0.6", elinewidth=0.8, zorder=1,
    )
    lim = [min(m1.min(), m2.min()) * 0.8, m1.max() * 1.3]
    ax1.plot(lim, lim, color="0.5", linestyle="--", linewidth=0.8, zorder=0)
    sc = ax1.scatter(m1, m2, c=snr, cmap="viridis", vmin=vmin, vmax=vmax, s=26,
                     edgecolor="k", linewidth=0.4, zorder=3)
    for name, x, y in zip(summary["name"], m1, m2):
        if name in label_events:
            ax1.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$m_1$ (source frame) [$M_\odot$]")
    ax1.set_ylabel(r"$m_2$ (source frame) [$M_\odot$]")
    ax1.set_title("(a) component masses")

    # (b) distance vs chirp mass
    mc = summary["chirp_mass_med"].to_numpy()
    d = summary["luminosity_distance"].to_numpy()
    ax2.errorbar(
        mc, d,
        xerr=[summary["chirp_mass_err_lo"].fillna(0), summary["chirp_mass_err_hi"].fillna(0)],
        yerr=[summary["luminosity_distance_err_lo"].fillna(0), summary["luminosity_distance_err_hi"].fillna(0)],
        fmt="none", ecolor="0.6", elinewidth=0.8, zorder=1,
    )
    ax2.scatter(mc, d, c=snr, cmap="viridis", vmin=vmin, vmax=vmax, s=26,
                edgecolor="k", linewidth=0.4, zorder=3)
    for name, x, y in zip(summary["name"], mc, d):
        if name in label_events:
            ax2.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"chirp mass (source frame) [$M_\odot$]")
    ax2.set_ylabel("luminosity distance [Mpc]")
    ax2.set_title("(b) distance vs chirp mass")
    if rho_text:
        ax2.text(0.04, 0.95, rho_text, transform=ax2.transAxes, va="top", fontsize=7)

    fig.colorbar(sc, ax=[ax1, ax2], label="network SNR", pad=0.02, shrink=0.9)
    return _save(fig, path)


# ===== CLASSIFICATION =====


SEED = 42


def _split(df: pd.DataFrame):
    X = df[MAGIC_FEATURES]
    y = (df[MAGIC_CLASS] == "g").astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def knn_depth_sweep(df: pd.DataFrame) -> pd.DataFrame:
    Xtr, Xte, ytr, yte = _split(df)
    rows = []
    for k in [1, 3, 5, 7, 15, 25, 51, 101]:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(Xtr, ytr)
        rows.append({"model": "knn", "param": k,
                     "train_acc": m.score(Xtr, ytr), "test_acc": m.score(Xte, yte)})
    for d in [1, 2, 3, 4, 5, 6, 8, None]:
        t = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=0).fit(Xtr, ytr)
        rows.append({"model": "tree", "param": -1 if d is None else d,
                     "train_acc": t.score(Xtr, ytr), "test_acc": t.score(Xte, yte)})
    return pd.DataFrame(rows)


def final_models(df: pd.DataFrame, k: int = 5, depth: int = 4):
    Xtr, Xte, ytr, yte = _split(df)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(Xtr, ytr)
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=0).fit(Xtr, ytr)
    metrics, thresholds, importances = [], [], []
    for name, m in (("knn", knn), ("tree", tree)):
        pred = m.predict(Xte)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        metrics.append({"model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                        "accuracy": accuracy_score(yte, pred),
                        "precision": precision_score(yte, pred),
                        "recall": recall_score(yte, pred),
                        "f1": f1_score(yte, pred)})
        proba = m.predict_proba(Xte)[:, 1]
        for t in (0.3, 0.5, 0.7, 0.9):
            p = (proba >= t).astype(int)
            thresholds.append({"model": name, "threshold": t,
                               "precision": precision_score(yte, p, zero_division=0),
                               "recall": recall_score(yte, p, zero_division=0)})
        perm = permutation_importance(m, Xte, yte, scoring="f1", n_repeats=20, random_state=0)
        for f, mean, std in zip(MAGIC_FEATURES, perm.importances_mean, perm.importances_std):
            importances.append({"model": name, "feature": f,
                                "importance_mean": mean, "importance_std": std})
    return pd.DataFrame(metrics), pd.DataFrame(thresholds), pd.DataFrame(importances)


# ===== PIPELINE =====

from . import plots_tabular as plots
from . import stats_models as sm
from . import ml_classification as ml


def run(
    magic_path: str | Path,
    gwtc1_path: str | Path,
    processed_dir: str | Path = "data/processed",
    results_dir: str | Path = "results",
    seed: int = sm.SEED,
    n_mc: int = 20000,
    n_boot: int = 10000,
) -> dict[str, Path]:
    """Execute every step and return a dictionary ``{name: output path}``."""
    processed = Path(processed_dir)
    tables = Path(results_dir) / "tables"
    figures = Path(results_dir) / "figures"
    out: dict[str, Path] = {}

    # ---------------- MAGIC ----------------
    print("[1/4] MAGIC: load, clean, validate")
    raw = io.load_magic(magic_path)
    magic, magic_report = io.clean_magic(raw)
    io.validate_magic(magic, strict=True)
    out["magic_clean"] = io.save_table(magic, processed / "magic_clean.csv")
    out["magic_quality"] = io.save_table(io.report_to_frame(magic_report), tables / "data_quality_magic.csv")
    print("      ", magic_report)

    print("[2/4] MAGIC: statistics")
    summary = sm.describe_by_class(magic)
    comparison = sm.compare_classes(magic)
    normality = sm.normality_table(magic, seed=seed)
    corr = sm.spearman_matrix(magic)
    paper = sm.magic_paper_table(summary, comparison)
    out["table1"] = io.save_table(summary, tables / "table1_magic_summary.csv")
    out["magic_mannwhitney"] = io.save_table(comparison, tables / "table_magic_mannwhitney.csv")
    out["magic_normality"] = io.save_table(normality, tables / "table_magic_normality.csv")
    out["magic_corr"] = io.save_table(corr, tables / "table_magic_spearman.csv", index=True)
    out["table1_paper"] = io.save_table(paper, tables / "table1_magic_paper.csv")
    out["table1_tex"] = sm.df_to_latex_tabular(paper, tables / "table1_magic_paper.tex")

    print("[3/4] GWTC-1: load, clean, derived masses, correlations")
    gw_raw = io.load_gwtc1(gwtc1_path)
    gw_clean, gw_report = io.clean_gwtc1(gw_raw)
    out["gwtc1_clean"] = io.save_table(gw_clean, processed / "gwtc1_clean.csv")
    out["gwtc1_quality"] = io.save_table(io.report_to_frame(gw_report), tables / "data_quality_gwtc1.csv")
    print("      ", gw_report)
    gw_summary = sm.gwtc1_summary(gw_clean, n_samples=n_mc, seed=seed)
    gw_corr = sm.gwtc1_correlations(gw_summary, n_boot=n_boot, seed=seed)
    gw_paper = sm.gwtc1_paper_table(gw_summary)
    out["table2"] = io.save_table(gw_summary, tables / "table2_gwtc1_summary.csv")
    out["gwtc1_corr"] = io.save_table(gw_corr, tables / "table_gwtc1_correlations.csv")
    out["table2_paper"] = io.save_table(gw_paper, tables / "table2_gwtc1_paper.csv")
    out["table2_tex"] = sm.df_to_latex_tabular(gw_paper, tables / "table2_gwtc1_paper.tex")

    print("[4/4] Figures")
    out["fig1"] = plots.plot_magic_distributions(magic, figures / "fig1_magic_distributions.pdf")
    out["figS1"] = plots.plot_magic_qq(magic, figures / "figS1_magic_qq.pdf")
    out["figS2"] = plots.plot_magic_correlation(corr, figures / "figS2_magic_spearman.pdf")
    first = gw_corr.iloc[1]  # chirp mass vs distance
    rho_text = rf"Spearman $\rho$ = {first['spearman_rho']:.2f}, n = {int(first['n'])}"
    out["fig2"] = plots.plot_gwtc1_masses(gw_summary, figures / "fig2_gwtc1_masses_snr.pdf", rho_text)

    print('[5/5] MAGIC: classification (KNN, tree)')
    met, thr, imp = ml.final_models(magic)
    out['classifier_metrics'] = io.save_table(met, tables / 'table_magic_classifier_metrics.csv')
    out['threshold_sweep'] = io.save_table(thr, tables / 'table_magic_threshold_sweep.csv')
    out['feature_importance'] = io.save_table(imp, tables / 'table_magic_feature_importance.csv')

    print("Done. Files written:")
    for name, path in out.items():
        print(f"   {name:18s} {path}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--magic", default="data/telescope_data.csv", help="MAGIC csv (with or without header)")
    ap.add_argument("--gwtc1", default="data/GWTC-1-confident.csv", help="GWTC-1 confident-events csv")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=sm.SEED)
    args = ap.parse_args(argv)
    for label, p in (("MAGIC", args.magic), ("GWTC-1", args.gwtc1)):
        if not Path(p).exists():
            raise SystemExit(f"{label} file not found: {p}. Put the data into data/ or pass the path.")
    run(args.magic, args.gwtc1, args.processed_dir, args.results_dir, args.seed)


if __name__ == "__main__":
    main()
