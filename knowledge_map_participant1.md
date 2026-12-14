# Knowledge map — Participant 1 (tabular data: MAGIC and GWTC-1)

Each row says: what the code does, which function does it, **where it comes from in the course**, and where it goes in the paper. Use the "Course source" column for the Methods section ("which course method, which function") and for the AI/sources disclosure.

Sources I have read: PW1 A/B, PW2 A/B, PW3, PW4, PW5, Lecture 5. **Lectures 1–3 were not readable**, so nothing here is cited to them; add `L1/L2/L3, slide N` yourself where the slides cover the same step.

| Step | Function (file) | Course source | Paper section |
|---|---|---|---|
| Read CSV with pandas, `shape`, `head`, `describe` | `load_magic`, `load_gwtc1` (`io_tabular.py`) | PW3 §1; PW4 A1 | Data |
| Count NaN / inf / duplicates, remove duplicates **before** any split | `clean_magic`, `validate_magic` | PW4 A2 (why a repeated row is a problem) | Data |
| Save cleaned data once, later steps do not touch the raw file | `save_table` | PW4 A1 (fetch → `data/`), PW4 B7 | Reproducibility |
| Look at the shape of each variable (histograms) | `plot_magic_distributions` → Fig. 1 | PW3 §2 | Results |
| Normality: graphical (Q–Q) **and** numerical (Shapiro–Wilk, D'Agostino) | `plot_magic_qq`, `normality_table` | PW3 §3; template Methods guidance (Q–Q, Shapiro–Wilk) | Methods, Results |
| Median and IQR for skewed variables | `describe_by_class` → Table 1 | PW3 §2–3 (shape decides the method) | Results |
| Do two groups differ? Test chosen from the normality verdict (not normal → Mann–Whitney) | `compare_classes` | PW3 §4; template "p-value test" | Methods, Results |
| Effect size (Cliff's delta, AUC) and Holm correction | `compare_classes`, `holm_adjust` | *not in the uploaded materials* — explain in 2 sentences in Methods | Methods |
| Correlation between variables | `spearman_matrix`, `gwtc1_correlations` | PW3 §5; template "correlation" | Results |
| Correlation is not causation: selection effect (heavier mergers are seen farther) | discussed in `gwtc1_correlations` docstring | PW3 §6–7 (confounder) | Discussion |
| Show uncertainty on a plot (error bars) | `plot_gwtc1_masses` → Fig. 2 | PW3 §4 (mean with uncertainty plot) | Results |
| Monte Carlo error propagation, bootstrap interval, permutation p-value | `propagate_masses`, `spearman_bootstrap` | template lists "Monte Carlo" as a course method | Methods |
| Stratified split, scaler inside a pipeline, accuracy / precision / recall / F1 / confusion matrix (PW4 A6–A8, `ml_classification.py`) | `final_models` (`ml_classification.py`) | PW4 A3, A6, A7 | Methods, Results |
| Tests: `pytest`, `pytest.approx`, `pytest.raises` | `tests/test_tabular.py` | PW1 Lab A §6.1 | Reproducibility |
| Automation: rule with input / output / shell, code files as inputs | `Snakefile` | PW1 Lab B §3; PW4 B7 | Reproducibility |
| Pinned environment | `environment.yml` | PW1 Lab A §2 | Reproducibility |

## What the code gives you for each section

**Data** — `results/tables/data_quality_magic.csv` and `data_quality_gwtc1.csv`: rows before and after cleaning, NaN / inf / duplicates removed, class counts and fraction. The current draft says "no missing values or duplicate rows were found in MAGIC": **check it against `n_duplicate_rows_removed`** and write the real number.

**Methods** — say which test and why: Q–Q + Shapiro (`scipy.stats.probplot`, `scipy.stats.shapiro`, `scipy.stats.normaltest`) → not normal → `scipy.stats.mannwhitneyu` with Cliff's delta and Holm correction; Spearman rank correlation (`scipy.stats.rankdata` + `numpy.corrcoef`, the same value as `scipy.stats.spearmanr`) with a bootstrap interval and a permutation p-value (`numpy.random.default_rng`, seed 42), and Pearson r with `scipy.stats.pearsonr`.

**Results** — `table1_magic_paper.csv/.tex`, `table2_gwtc1_paper.csv/.tex`, `table_gwtc1_correlations.csv`, Fig. 1, Fig. 2 (and supplementary Q–Q and correlation figures). Introduce every figure and table in the text and give each a caption (rubric).

**Discussion** — points the numbers support (check each against your real output):
- Shapiro with n ≈ 19,000 rejects almost anything; that is why the Q–Q plots and skewness are shown too.
- p-values are ~0 for most features; the effect size says which ones really separate gamma from hadron.
- GWTC-1 has only 11 events: the bootstrap interval of rho is wide; one event (the nearby, light neutron-star merger) may drive the correlation. Compare Pearson on raw and on log10 values.
- Mass–distance correlation = selection effect, not causation.
- Chirp-mass error from independent m1, m2 is overestimated (they are anti-correlated in the real posterior).
- Next steps: use the full posterior samples; a classifier on MAGIC; more events (GWTC-2/3).

## When the real files arrive — 5 things to check
1. File names → `MAGIC_RAW`, `GWTC1_RAW` in `Snakefile` and the defaults in `tabular_pipeline.py`.
2. GWTC-1 column names: if `clean_gwtc1` raises "Required column … not found", it prints the available columns; send them to me.
3. `error_convention_detected` in `data_quality_gwtc1.csv`: for GWOSC files it should be `offset_signed` (lower is negative). If it says something else, look at two rows by eye.
4. `matches_expected_rows` should be `True` (11 events).
5. `chirp_mass_rel_diff_vs_catalogue` in `table2_gwtc1_summary.csv` (if the catalogue has `chirp_mass_source`) should be small (a few percent); if it is large, a column has other units.


## Classification (PW4 A6–A8)

- KNN sweep over K and decision-tree sweep over depth: `knn_depth_sweep`
- Metrics TP/FP/FN/TN, accuracy, precision, recall, F1: `final_models`
- Threshold sweep 0.3/0.5/0.7/0.9 and permutation importance: `final_models`
