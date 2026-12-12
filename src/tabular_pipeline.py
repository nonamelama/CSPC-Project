"""Run the whole tabular analysis (Participant 1) with one command.

    python -m src.tabular_pipeline \
        --magic data/raw/telescope_data.csv \
        --gwtc1 data/raw/GWTC-1-confident.csv

Outputs (paths relative to the repository root):
    data/processed/magic_clean.csv, gwtc1_clean.csv
    results/tables/  table1_magic_summary.csv, table2_gwtc1_summary.csv, ...
    results/figures/ fig1_magic_distributions.pdf, fig2_gwtc1_masses_snr.pdf, ...

The same call is used by the Snakemake rule in ``rules/tabular.smk``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import io_tabular as io
from . import plots_tabular as plots
from . import stats_models as sm


def run(
    magic_path: str | Path,
    gwtc1_path: str | Path,
    processed_dir: str | Path = "data/processed",
    results_dir: str | Path = "results",
    with_ml: bool = False,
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
    if with_ml:
        out["magic_classifier"] = io.save_table(
            sm.train_baseline_classifiers(magic, seed=seed), tables / "table_magic_classifier.csv"
        )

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

    print("Done. Files written:")
    for name, path in out.items():
        print(f"   {name:18s} {path}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--magic", default="data/raw/telescope_data.csv", help="MAGIC csv (with or without header)")
    ap.add_argument("--gwtc1", default="data/raw/GWTC-1-confident.csv", help="GWTC-1 confident-events csv")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--with-ml", action="store_true", help="also train the two baseline classifiers")
    ap.add_argument("--seed", type=int, default=sm.SEED)
    args = ap.parse_args(argv)
    for label, p in (("MAGIC", args.magic), ("GWTC-1", args.gwtc1)):
        if not Path(p).exists():
            raise SystemExit(f"{label} file not found: {p}. Put the data into data/raw/ or pass the path.")
    run(args.magic, args.gwtc1, args.processed_dir, args.results_dir, args.with_ml, args.seed)


if __name__ == "__main__":
    main()
