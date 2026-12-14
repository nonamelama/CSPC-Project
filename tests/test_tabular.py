"""Tests for the tabular analysis (Participant 1).

All data is synthetic and generated here, so the tests run without the real
files and in a few seconds. Style follows PW1 Lab A: small, one idea per test,
compare floats with a tolerance (``pytest.approx``) and check errors with
``pytest.raises``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from src import tabular as io
from src import tabular as pt
from src import tabular as sm
from src import tabular as tp


# --------------------------------------------------------------------------
# synthetic data
# --------------------------------------------------------------------------
def make_magic_df(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Fake MAGIC table: gamma showers have small fAlpha and narrow ellipses."""
    rng = np.random.default_rng(seed)
    is_g = rng.random(n) < 0.65
    df = pd.DataFrame({
        "fLength": np.where(is_g, rng.lognormal(3.4, 0.3, n), rng.lognormal(3.9, 0.5, n)),
        "fWidth": np.where(is_g, rng.lognormal(2.5, 0.3, n), rng.lognormal(3.0, 0.5, n)),
        "fSize": np.abs(rng.normal(2.9, 0.4, n)) + 0.1,
        "fConc": rng.beta(2, 5, n),
        "fConc1": rng.beta(2, 12, n),
        "fAsym": rng.normal(0, 30, n),
        "fM3Long": rng.normal(0, 30, n),
        "fM3Trans": rng.normal(0, 10, n),
        "fAlpha": np.where(is_g, rng.uniform(0, 25, n), rng.uniform(0, 90, n)),
        "fDist": rng.lognormal(5.2, 0.4, n),
    })
    df["class"] = np.where(is_g, "g", "h")
    return df


def write_magic_csv(path, header: bool, n: int = 600, seed: int = 0):
    make_magic_df(n, seed).to_csv(path, index=False, header=header)


GW_EVENTS = [
    # name, m1, m2, distance [Mpc], snr
    ("GW150914", 35.6, 30.6, 440, 24.4), ("GW151012", 23.3, 13.6, 1080, 10.0),
    ("GW151226", 13.7, 7.7, 450, 13.1), ("GW170104", 31.0, 20.1, 990, 13.0),
    ("GW170608", 10.9, 7.6, 320, 14.9), ("GW170729", 50.6, 34.3, 2840, 10.2),
    ("GW170809", 35.2, 23.8, 990, 12.4), ("GW170814", 30.7, 25.3, 540, 15.9),
    ("GW170817", 1.46, 1.27, 40, 32.4), ("GW170818", 35.5, 26.8, 1060, 11.3),
    ("GW170823", 39.6, 29.4, 1850, 11.5),
]


def make_gwtc_raw(convention: str = "offset_signed") -> pd.DataFrame:
    rows = []
    for name, m1, m2, d, snr in GW_EVENTS:
        r = {"commonName": name, "GPS": 1.1e9, "mass_1_source": m1, "mass_2_source": m2,
             "luminosity_distance": d, "network_matched_filter_snr": snr, "chi_eff": 0.05}
        for q, c, e_lo, e_hi in (("mass_1_source", m1, 0.1 * m1, 0.15 * m1),
                                 ("mass_2_source", m2, 0.12 * m2, 0.1 * m2),
                                 ("luminosity_distance", d, 0.3 * d, 0.4 * d),
                                 ("network_matched_filter_snr", snr, 0.2, 0.2),
                                 ("chi_eff", 0.05, 0.1, 0.1)):
            if convention == "offset_signed":
                r[q + "_lower"], r[q + "_upper"] = -e_lo, e_hi
            else:  # bounds
                r[q + "_lower"], r[q + "_upper"] = c - e_lo, c + e_hi
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# io_tabular: MAGIC
# --------------------------------------------------------------------------
@pytest.mark.parametrize("header", [False, True])
def test_load_magic_with_and_without_header(tmp_path, header):
    p = tmp_path / "magic.csv"
    write_magic_csv(p, header=header, n=50)
    df = io.load_magic(p)
    assert list(df.columns) == io.MAGIC_FEATURES + [io.MAGIC_CLASS]
    assert len(df) == 50


def test_clean_magic_removes_dirty_rows():
    base = make_magic_df(20, seed=1).astype({"fLength": object})
    base.loc[1, "fSize"] = np.nan          # missing value
    base.loc[2, "fWidth"] = np.inf         # infinity
    base.loc[3, "fLength"] = "abc"         # text instead of a number
    base.loc[4, "class"] = "x"             # unknown class
    dirty = pd.concat([base, base.iloc[[0]]], ignore_index=True)  # one exact duplicate

    clean, rep = io.clean_magic(dirty)

    assert rep["n_raw_rows"] == 21
    assert rep["n_nan_cells_original"] == 1
    assert rep["n_non_numeric_cells"] == 1
    assert rep["n_inf_cells"] == 1
    assert rep["n_unknown_class_rows"] == 1
    assert rep["n_rows_dropped_nan_inf_class"] == 4
    assert rep["n_duplicate_rows_removed"] == 1
    assert rep["n_clean_rows"] == len(clean) == 16
    assert not clean[io.MAGIC_FEATURES].isna().any().any()
    assert clean[io.MAGIC_FEATURES].dtypes.eq("float64").all()
    assert set(clean["class"].astype(str)) <= {"g", "h"}
    assert rep["n_gamma"] + rep["n_hadron"] == len(clean)


def test_validate_magic_accepts_clean_and_rejects_bad_alpha():
    clean, _ = io.clean_magic(make_magic_df(100, seed=2))
    assert io.validate_magic(clean)["fAlpha"] == 0
    bad = clean.copy()
    bad.loc[0, "fAlpha"] = 120.0  # an angle above 90 degrees is not physical here
    with pytest.raises(ValueError, match="fAlpha"):
        io.validate_magic(bad)
    assert io.validate_magic(bad, strict=False)["fAlpha"] == 1


# --------------------------------------------------------------------------
# io_tabular: GWTC-1
# --------------------------------------------------------------------------
def test_clean_gwtc1_signed_offsets():
    clean, rep = io.clean_gwtc1(make_gwtc_raw("offset_signed"))
    assert rep["error_convention_detected"] == "offset_signed"
    assert rep["matches_expected_rows"] and len(clean) == 11
    first = clean.iloc[0]
    assert first["mass_1_source_err_lo"] == pytest.approx(0.1 * 35.6)
    assert first["mass_1_source_err_hi"] == pytest.approx(0.15 * 35.6)
    assert (clean["mass_1_source_err_lo"] >= 0).all()


def test_clean_gwtc1_absolute_bounds_become_offsets():
    clean, rep = io.clean_gwtc1(make_gwtc_raw("bounds"))
    assert rep["error_convention_detected"] == "bounds"
    first = clean.iloc[0]
    assert first["luminosity_distance_err_lo"] == pytest.approx(0.3 * 440)
    assert first["luminosity_distance_err_hi"] == pytest.approx(0.4 * 440)
    # chi_eff has a negative-capable range; the global convention must still be "bounds"
    assert first["chi_eff_err_lo"] == pytest.approx(0.1)


def test_clean_gwtc1_validation_errors():
    raw = make_gwtc_raw()
    raw.loc[0, "mass_1_source"] = -5.0
    with pytest.raises(ValueError, match="non-positive"):
        io.clean_gwtc1(raw)
    with pytest.raises(ValueError, match="Available columns"):
        io.clean_gwtc1(make_gwtc_raw().drop(columns=["luminosity_distance"]))


def test_clean_gwtc1_swaps_masses_when_order_is_wrong():
    raw = make_gwtc_raw()
    raw.loc[0, ["mass_1_source", "mass_2_source"]] = [30.6, 35.6]
    clean, rep = io.clean_gwtc1(raw)
    assert rep["n_mass_order_swapped"] == 1
    assert (clean["mass_1_source"] >= clean["mass_2_source"]).all()


# --------------------------------------------------------------------------
# stats_models
# --------------------------------------------------------------------------
def test_describe_by_class_known_numbers():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 10, 20, 30, 40, 50], "class": ["g"] * 5 + ["h"] * 5})
    out = sm.describe_by_class(df, features=["x"]).set_index("class")
    assert out.loc["g", "median"] == pytest.approx(3.0)
    assert out.loc["g", "q1"] == pytest.approx(2.0)
    assert out.loc["g", "q3"] == pytest.approx(4.0)
    assert out.loc["g", "iqr"] == pytest.approx(2.0)
    assert out.loc["h", "median"] == pytest.approx(30.0)
    assert out.loc["g", "n"] == 5


def test_holm_adjust_known_example():
    assert sm.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # 0.5 -> 2 * 0.5 = 1.0 (cap); 0.9 -> 1 * 0.9 = 0.9, but the running maximum lifts it to 1.0
    assert sm.holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_compare_classes_fully_separated_gives_delta_one():
    df = pd.DataFrame({"x": [4, 5, 6, 1, 2, 3], "class": ["g"] * 3 + ["h"] * 3})
    row = sm.compare_classes(df, features=["x"]).iloc[0]
    assert row["auc"] == pytest.approx(1.0)
    assert row["cliffs_delta"] == pytest.approx(1.0)
    assert row["effect"] == "large"


def test_compare_classes_same_distribution_gives_delta_near_zero():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.normal(size=4000), "class": ["g"] * 2000 + ["h"] * 2000})
    row = sm.compare_classes(df, features=["x"]).iloc[0]
    assert abs(row["cliffs_delta"]) < 0.06
    assert row["p_holm"] > 0.01


def test_compare_classes_on_synthetic_magic_finds_fAlpha():
    clean, _ = io.clean_magic(make_magic_df(1500, seed=4))
    out = sm.compare_classes(clean)
    assert out.iloc[0]["feature"] in {"fAlpha", "fLength", "fWidth"}
    assert out.set_index("feature").loc["fAlpha", "significant_holm"]
    # gamma showers point at the source, so their fAlpha is SMALL -> delta < 0
    assert out.set_index("feature").loc["fAlpha", "cliffs_delta"] < -0.3


def test_normality_table_detects_skewed_and_accepts_normal():
    rng = np.random.default_rng(5)
    n = 3000
    df = pd.DataFrame({
        "normal": rng.normal(size=2 * n),
        "skewed": rng.lognormal(0, 1, size=2 * n),
        "class": ["g"] * n + ["h"] * n,
    })
    t = sm.normality_table(df, features=["normal", "skewed"]).set_index(["feature", "class"])
    assert t.loc[("skewed", "g"), "verdict"] == "not normal"
    assert bool(t.loc[("skewed", "g"), "strongly_skewed"])
    assert t.loc[("normal", "g"), "verdict"] == "approx. normal"
    assert t.loc[("normal", "g"), "shapiro_n_used"] == 3000


def test_chirp_mass_equal_masses_and_symmetry():
    m = 10.0
    assert sm.chirp_mass(m, m) == pytest.approx(m / 2 ** 0.2)  # analytic: m / 2^(1/5)
    assert sm.chirp_mass(30.0, 20.0) == pytest.approx(sm.chirp_mass(20.0, 30.0))


def test_chirp_mass_matches_symmetric_mass_ratio_formula():
    rng = np.random.default_rng(6)
    m1 = rng.uniform(5, 50, 20)
    m2 = rng.uniform(5, 50, 20)
    total = m1 + m2
    eta = m1 * m2 / total ** 2  # an independent route: Mc = eta^(3/5) * M
    assert sm.chirp_mass(m1, m2) == pytest.approx(eta ** 0.6 * total)


def test_split_normal_percentiles_follow_the_asymmetric_errors():
    rng = np.random.default_rng(7)
    s = sm.split_normal_samples(10.0, 1.0, 2.0, 200_000, rng)
    p16, p50, p84 = np.percentile(s, [16, 50, 84])
    assert p50 == pytest.approx(10.0, abs=0.05)
    assert p50 - p16 == pytest.approx(1.0, abs=0.06)
    assert p84 - p50 == pytest.approx(2.0, abs=0.12)


def test_gwtc1_summary_is_consistent_with_central_values():
    clean, _ = io.clean_gwtc1(make_gwtc_raw())
    s = sm.gwtc1_summary(clean, n_samples=4000, seed=1)
    assert len(s) == 11
    assert (s["mass_ratio_med"] <= 1.0 + 1e-12).all()            # q = min/max
    assert (s["mass_ratio_central"] <= 1.0).all()
    assert s["total_mass_central"].iloc[0] == pytest.approx(35.6 + 30.6)
    rel = (s["chirp_mass_med"] - s["chirp_mass_central"]).abs() / s["chirp_mass_central"]
    assert (rel < 0.05).all()                                      # MC median close to the central value
    assert not s[["chirp_mass_med", "chirp_mass_err_lo", "chirp_mass_err_hi"]].isna().any().any()


def test_spearman_bootstrap_monotone_data():
    x = np.arange(1, 12, dtype=float)
    res = sm.spearman_bootstrap(x, x ** 2, n_boot=2000, seed=0)
    assert res["rho"] == pytest.approx(1.0)
    assert res["ci95_lo"] == pytest.approx(1.0)
    assert res["ci95_hi"] == pytest.approx(1.0)
    assert res["p_perm"] < 0.01


def test_spearman_bootstrap_independent_data_has_large_p():
    rng = np.random.default_rng(8)
    res = sm.spearman_bootstrap(rng.normal(size=30), rng.normal(size=30), n_boot=2000, seed=0)
    assert abs(res["rho"]) < 0.5
    assert res["ci95_lo"] < 0.0 < res["ci95_hi"] + 0.5
    assert res["p_perm"] > 0.01


def test_latex_table_escapes_underscores(tmp_path):
    df = pd.DataFrame({"a_b": ["x_y", "z"], "c": [1, 2]})
    path = sm.df_to_latex_tabular(df, tmp_path / "t.tex")
    text = path.read_text()
    assert "\\begin{tabular}{lr}" in text
    assert "a\\_b" in text and "x\\_y" in text
    assert text.count("\\\\") == 3  # header + 2 rows


def test_format_p_handles_underflow():
    assert sm.format_p(0.0) == "<1e-300"
    assert sm.format_p(0.5) == "0.500"
    assert "e-" in sm.format_p(2e-7)


# --------------------------------------------------------------------------
# plots + whole pipeline
# --------------------------------------------------------------------------
def test_plots_write_non_empty_pdf_files(tmp_path):
    clean, _ = io.clean_magic(make_magic_df(400, seed=10))
    gw, _ = io.clean_gwtc1(make_gwtc_raw())
    summary = sm.gwtc1_summary(gw, n_samples=2000, seed=0)
    files = [
        pt.plot_magic_distributions(clean, tmp_path / "f1.pdf"),
        pt.plot_magic_qq(clean, tmp_path / "fs1.pdf"),
        pt.plot_magic_correlation(sm.spearman_matrix(clean), tmp_path / "fs2.pdf"),
        pt.plot_gwtc1_masses(summary, tmp_path / "f2.pdf", rho_text="test"),
    ]
    for f in files:
        assert f.exists() and f.stat().st_size > 1000


def test_pipeline_end_to_end_creates_all_outputs(tmp_path):
    magic_csv = tmp_path / "magic04.data"
    gw_csv = tmp_path / "gwtc1.csv"
    write_magic_csv(magic_csv, header=False, n=700, seed=11)
    make_gwtc_raw().to_csv(gw_csv, index=False)

    out = tp.run(magic_csv, gw_csv, processed_dir=tmp_path / "processed",
                 results_dir=tmp_path / "results", n_mc=2000, n_boot=500)

    for key in ("magic_clean", "gwtc1_clean", "table1", "table2", "magic_mannwhitney",
                "magic_normality", "gwtc1_corr", "table1_tex",
                "table2_tex", "fig1", "fig2", "figS1", "figS2"):
        assert out[key].exists() and out[key].stat().st_size > 0, key

    magic = pd.read_csv(out["magic_clean"])
    gw = pd.read_csv(out["gwtc1_clean"])
    for df, needed in ((magic, io.MAGIC_FEATURES + ["class"]),
                       (gw, ["name", "mass_1_source", "mass_2_source", "luminosity_distance",
                             "network_matched_filter_snr"])):
        assert not df[needed].isna().any().any()
        assert set(needed) <= set(df.columns)
    assert len(gw) == 11


def test_pipeline_is_reproducible(tmp_path):
    magic_csv = tmp_path / "m.csv"
    gw_csv = tmp_path / "g.csv"
    write_magic_csv(magic_csv, header=True, n=500, seed=12)
    make_gwtc_raw().to_csv(gw_csv, index=False)
    kw = dict(n_mc=1000, n_boot=300)
    a = tp.run(magic_csv, gw_csv, tmp_path / "p1", tmp_path / "r1", **kw)
    b = tp.run(magic_csv, gw_csv, tmp_path / "p2", tmp_path / "r2", **kw)
    for key in ("table1", "table2", "gwtc1_corr", "magic_normality"):
        pd.testing.assert_frame_equal(pd.read_csv(a[key]), pd.read_csv(b[key]))


def _separable(n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, (n, len(io.MAGIC_FEATURES)))
    h = rng.normal(5, 1, (n, len(io.MAGIC_FEATURES)))
    df = pd.DataFrame(np.vstack([g, h]), columns=io.MAGIC_FEATURES)
    df[io.MAGIC_CLASS] = ["g"] * n + ["h"] * n
    return df


def test_confusion_matrix_known_values():
    tn, fp, fn, tp = confusion_matrix([1, 1, 0, 0, 1], [1, 0, 0, 1, 1], labels=[0, 1]).ravel()
    assert (tp, fp, fn, tn) == (2, 1, 1, 1)


def test_knn_sweep_separable_data_is_accurate():
    out = tp.knn_depth_sweep(_separable())
    assert out[out["model"] == "knn"]["test_acc"].max() > 0.95


def test_tree_depth_one_has_two_leaves():
    Xtr, Xte, ytr, yte = tp._split(_separable())
    t = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xtr, ytr)
    assert t.get_n_leaves() == 2


def test_final_models_shapes():
    metrics, thr, imp = tp.final_models(_separable())
    assert set(metrics["model"]) == {"knn", "tree"}
    assert len(thr) == 8
    assert len(imp) == 2 * len(io.MAGIC_FEATURES)
    assert metrics["f1"].between(0, 1).all()
