# Combined Snakemake pipeline (Participant 1 + Participant 2)
# Run everything with: snakemake --cores 1

MAGIC_RAW = "data/telescope_data.csv"
GWTC1_RAW = "data/GWTC-1-confident.csv"
H1_RAW = "data/H-H1_LOSC_4_V2-1126259446-32.hdf5"
L1_RAW = "data/L-L1_LOSC_4_V2-1126259446-32.hdf5"

TABULAR_OUT = [
    "data/processed/magic_clean.csv",
    "data/processed/gwtc1_clean.csv",
    "results/tables/data_quality_magic.csv",
    "results/tables/data_quality_gwtc1.csv",
    "results/tables/table1_magic_summary.csv",
    "results/tables/table1_magic_paper.csv",
    "results/tables/table1_magic_paper.tex",
    "results/tables/table2_gwtc1_summary.csv",
    "results/tables/table2_gwtc1_paper.csv",
    "results/tables/table2_gwtc1_paper.tex",
    "results/tables/table_magic_normality.csv",
    "results/tables/table_magic_mannwhitney.csv",
    "results/tables/table_magic_spearman.csv",
    "results/tables/table_gwtc1_correlations.csv",
    "results/tables/table_magic_classifier_metrics.csv",
    "results/tables/table_magic_threshold_sweep.csv",
    "results/tables/table_magic_feature_importance.csv",
    "results/figures/fig1_magic_distributions.pdf",
    "results/figures/figS1_magic_qq.pdf",
    "results/figures/figS2_magic_spearman.pdf",
    "results/figures/fig2_gwtc1_masses_snr.pdf",
]

GW_OUT = [
    "results/tables/metrics.csv",
    "results/chirp.wav",
    "results/figures/waveforms.png",
    "results/figures/spectrogram.png",
]

rule all:
    input:
        TABULAR_OUT,
        GW_OUT,

rule tabular:
    input:
        magic=MAGIC_RAW,
        gwtc1=GWTC1_RAW,
        code="src/tabular.py",
    output:
        TABULAR_OUT,
    shell:
        "python -m src.tabular --magic {input.magic} --gwtc1 {input.gwtc1}"

rule gw_signal:
    input:
        h1=H1_RAW,
        l1=L1_RAW,
        code="src/gw_signal.py",
    output:
        GW_OUT,
    shell:
        "python -m src.gw_signal"

rule clean:
    shell:
        """python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('data/processed', 'results', 'src/__pycache__', 'tests/__pycache__', '.pytest_cache')]" """
