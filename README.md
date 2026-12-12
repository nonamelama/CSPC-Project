# CSPC-Project: Tabular data analysis (Participant 1)

Course project for Computer Science for Physics and Chemistry (UFAZ).
This part analyses two catalogues: MAGIC Gamma Telescope (gamma vs hadron showers) and GWTC-1 (gravitational-wave events).

## Data

- MAGIC Gamma Telescope: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
  (file in this repo: `data/raw/telescope_data.csv`, 19,020 rows, 10 features + class g/h)
- GWTC-1 confident events: GWOSC, https://www.gwosc.org/eventapi/html/GWTC-1-confident/
  (file in this repo: `data/raw/GWTC-1-confident.csv`, 11 events)

## Setup

    conda env create -f environment.yml
    conda activate cspc

## Run

Full pipeline (cleaning, statistics, figures):

    snakemake --cores 1

Tests:

    pytest -v

Outputs go to `data/processed/` and `results/` (created automatically, not tracked by git).

## Repository layout

- `src/` analysis code (`io_tabular.py` loading and cleaning, `stats_models.py` statistics, `plots_tabular.py` figures, `tabular_pipeline.py` the whole run)
- `tests/` pytest tests on synthetic data
- `Snakefile` automation
- `environment.yml` pinned environment

## Author

Participant 1 (tabular data). Teammate: Participant 2 (signals, GW150914).
