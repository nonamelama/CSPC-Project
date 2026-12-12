# CSPC-Project: Tabular data analysis (Participant 1)

Course project for Computer Science for Physics and Chemistry (UFAZ).
This part analyses two catalogues: MAGIC Gamma Telescope (gamma vs hadron showers) and GWTC-1 (gravitational-wave events).

## Data

- MAGIC Gamma Telescope (UCI): https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
  File in this repo: `data/telescope_data.csv` (19,020 rows, 10 features + class g/h)
- GWTC-1 confident events (GWOSC): https://www.gwosc.org/eventapi/html/GWTC-1-confident/
  File in this repo: `data/GWTC-1-confident.csv` (11 events)

Other datasets used in the course (not part of this analysis):
- Heart Disease (UCI): https://archive.ics.uci.edu/dataset/45/heart+disease
- Concrete Compressive Strength (UCI): https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

## Setup

    conda env create -f environment.yml
    conda activate cspc

## Run

Full pipeline (cleaning, statistics, figures):

    snakemake --cores 1

Tests:

    pytest -v

Outputs go to `results/` and `data/processed/` (created automatically, not tracked by git).

## Repository layout

- `src/` analysis code: `io_tabular.py` (loading and cleaning), `stats_models.py` (statistics), `plots_tabular.py` (figures), `tabular_pipeline.py` (whole run)
- `tests/` pytest tests on synthetic data
- `data/` input data
- `Snakefile` automation
- `environment.yml` environment

## Author

Participant 1 (tabular data). Teammate: Participant 2 (signals, GW150914).
