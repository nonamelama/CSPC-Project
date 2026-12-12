# Snakemake rules of Participant 1 (tabular data).
# Included from the main Snakefile with one line:   include: "rules/tabular.smk"
#
# Course link: PW1 Lab B and PW4 B7. A rule runs again when an output is
# missing or when an input is NEWER than the output. The code files are
# listed as inputs, so editing a script reruns the step, while editing only
# the signal-processing code of Participant 2 does not touch this rule.

MAGIC_RAW = "data/raw/telescope_data.csv"      # change if your file has another name
GWTC1_RAW = "data/raw/GWTC-1-confident.csv"

rule tabular:
    input:
        magic=MAGIC_RAW,
        gwtc1=GWTC1_RAW,
        code=["src/io_tabular.py", "src/stats_models.py",
              "src/plots_tabular.py", "src/tabular_pipeline.py"],
    output:
        "data/processed/magic_clean.csv",
        "data/processed/gwtc1_clean.csv",
        "results/tables/table1_magic_summary.csv",
        "results/tables/table1_magic_paper.csv",
        "results/tables/table2_gwtc1_summary.csv",
        "results/tables/table2_gwtc1_paper.csv",
        "results/tables/table_magic_normality.csv",
        "results/tables/table_magic_mannwhitney.csv",
        "results/tables/table_gwtc1_correlations.csv",
        "results/figures/fig1_magic_distributions.pdf",
        "results/figures/fig2_gwtc1_masses_snr.pdf",
    shell:
        "python -m src.tabular_pipeline --magic {input.magic} --gwtc1 {input.gwtc1}"
