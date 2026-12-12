"""Statistics and modelling for the tabular data (Participant 1).

Course links
------------
* PW3 task 3: check normality with a graphical check (Q-Q plot) AND a
  numerical check (Shapiro-Wilk), then choose the test from the verdict.
* PW3 tasks 4-5: compare two groups, quantify a relationship (correlation).
* PW3 tasks 6-7: correlation is not causation (selection effect, confounder).
* Rubric "course methods": distribution fitting, Q-Q, Shapiro-Wilk, p-value
  test, correlation, Monte Carlo.
* PW4 A3, A6, A7: stratified split with ``random_state``, a scaler inside a
  pipeline, accuracy / precision / recall / F1 / confusion matrix.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .io_tabular import MAGIC_CLASS, MAGIC_FEATURES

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
# MAGIC: optional baseline classifiers (the team has not decided on ML yet)
# --------------------------------------------------------------------------
def train_baseline_classifiers(
    df: pd.DataFrame,
    features: list[str] = MAGIC_FEATURES,
    seed: int = SEED,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """Two simple, readable baselines: scaled logistic regression and a tree.

    Workflow as in PW4: stratified split with a fixed ``random_state``; the
    scaler lives inside the pipeline so it learns its mean/std on the
    training rows only; hyperparameters are fixed in advance and the test
    set is used once, for scoring. Gamma is the positive class.
    ``strength``-like leakage is avoided: the label never enters the inputs,
    and duplicates were removed before the split.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    X = df[features]
    y = (df[MAGIC_CLASS] == "g").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "decision_tree": DecisionTreeClassifier(
            criterion="entropy", max_depth=6, min_samples_leaf=20, random_state=seed
        ),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        rows.append({
            "model": name,
            "n_train": len(X_tr), "n_test": len(X_te),
            "train_accuracy": accuracy_score(y_tr, model.predict(X_tr)),
            "test_accuracy": accuracy_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        })
    return pd.DataFrame(rows)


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
