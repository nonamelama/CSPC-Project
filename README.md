# CSPC-Project: Tabular data analysis (Participant 1)

Course project for Computer Science for Physics and Chemistry (UFAZ).
This part analyses two catalogues: MAGIC Gamma Telescope (gamma vs hadron showers) and GWTC-1 (gravitational-wave events).
The pipeline in `src/tabular.py` (with 29 unit tests in `tests/test_tabular.py`) covers the core practices from **PW1–PW5**: reproducible environments, automated pipelines, statistical testing, Monte Carlo error propagation, and supervised classification.

## Data
- MAGIC Gamma Telescope (UCI): https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
  File: `data/telescope_data.csv` (19,020 rows, 10 features + class g/h)
- GWTC-1 confident events (GWOSC): https://www.gwosc.org/eventapi/html/GWTC-1-confident/
  File: `data/GWTC-1-confident.csv` (11 events)

## Setup
    conda env create -f environment.yml
    conda activate cspc

The single-channel `conda-forge` environment and Python-based `Snakefile` work out of the box on **Windows, macOS, and Linux**.

## Run
    snakemake --cores 1                               # full pipeline
    snakemake clean --cores 1 && snakemake --cores 1  # wipe results/ and rebuild from scratch
    pytest -v                                         # unit tests

## Customization & Notes
- **Custom datasets / seeds:** run `python -m src.tabular --magic <path> --gwtc1 <path> --seed 123` to test other files or check split stability.
- **Model & plot parameters:** edit `k`/`depth` in `final_models()`, `n_mc`/`n_boot` in `run()`, or features in `plot_magic_distributions()` inside `src/tabular.py` — Snakemake automatically detects changes and rebuilds affected outputs.
- **Development:** built on the methods studied in PW1–PW5, with Claude and Gemini used as coding assistants for refactoring, edge-case testing, and Snakemake integration.

## Author
Participant 1 - Narmin Khalilova (tabular data, statistics, ML models, and tests)

---

## Part 2: Gravitational-Wave Signal Processing & Sonification (GW150914)

This module analyses raw strain recordings of the binary black hole merger **GW150914** from the LIGO Hanford (`H1`) and Livingston (`L1`) detectors, extracts physical arrival-time and SNR metrics, generates diagnostic plots, and sonifies the merger chirp into stereo audio.

### Data
- **GWOSC GW150914 Strain Data:** https://gwosc.org/events/GW150914/
  - `data/H-H1_LOSC_4_V2-1126259446-32.hdf5` (32 s, `4096 Hz`, 131,072 samples)
  - `data/L-L1_LOSC_4_V2-1126259446-32.hdf5` (32 s, `4096 Hz`, 131,072 samples)

### Pipeline Structure
- `src/gw_signal.py` — loads HDF5 strain arrays, applies a Tukey window ($\alpha = 0.1$) and a 4th-order zero-phase Butterworth bandpass filter (`35–350 Hz`), computes moving-average envelopes (`0.02 s` window), estimates the `H1`–`L1` time lag via cross-correlation with inverted `L1`, and saves metrics to `results/tables/metrics.csv`.
- `src/gw_signal.py` — extracts a `2.0 s` window (`15.4–17.4 s`) around the merger, normalizes amplitude to `0.9` of full scale, and exports a 16-bit stereo WAV file slowed down by 2× (`2048 Hz` sample rate, `4.0 s` duration; left channel = `H1`, right channel = `L1`) to `results/chirp.wav`.
- `src/gw_signal.py` — generates `results/figures/waveforms.png` and `results/figures/spectrogram.png`.
- `tests/test_gw_signal.py` — unit tests (`pytest`) checking bandpass filtering on synthetic signals, invalid frequency bounds (`ValueError`), and audio output validity.

### Results (`GW150914`)

| Metric | Value | Description |
| :--- | :---: | :--- |
| **`dt_ms`** | `5.37 ms` | Arrival-time delay between `H1` and `L1` (22 samples at `4096 Hz`) |
| **`h_snr`** | `1.92` | Peak-to-median envelope SNR in `H1` (`16.2–16.5 s` window) |
| **`l_snr`** | `1.37` | Peak-to-median envelope SNR in `L1` (`16.2–16.5 s` window) |

- **Filtered Waveforms:** `results/figures/waveforms.png`
- **Amplitude Spectrum & Spectrogram:** `results/figures/spectrogram.png`
- **Sonified Audio (2× slowed):** `results/chirp.wav`

![H1 and L1 Filtered Waveforms](results/figures/waveforms.png)
![H1 Amplitude Spectrum and Spectrogram](results/figures/spectrogram.png)

### Physical Interpretation
1. **Why `35–350 Hz` bandpass limits?**  
   As shown in the log-log amplitude spectrum (`spectrogram.png`, left), detector noise rises sharply below `35 Hz` due to seismic and suspension vibrations, while above `350 Hz` laser shot noise and narrow instrumental lines (such as mirror suspension resonances near `330 Hz`, `500 Hz`, and `1000 Hz`) dominate. Filtering to `35–350 Hz` isolates LIGO's most sensitive band where the GW150914 inspiral-merger signal sweeps.
2. **What does the spectrogram reveal that a single FFT spectrum cannot?**  
   A standard FFT averages frequency power over the full time window, showing *which* frequencies are elevated during the event (`35–250 Hz`) but discarding *when* they occur. The time-frequency spectrogram (`spectrogram.png`, right) captures the temporal evolution around `16.38–16.44 s`—clearly showing the upward-sweeping "chirp" where frequency and amplitude rise together as the two black holes spiral inward and merge.
3. **Why does the `5.37 ms` delay between `H1` and `L1` confirm an astrophysical signal?**  
   The Hanford and Livingston observatories are separated by ~3,002 km, which corresponds to a maximum gravitational-wave travel time of ~10 ms at the speed of light. Observing a phase-consistent waveform at both detectors (inverted due to detector arm orientation) with a delay of `5.37 ms` (< `10 ms`) rules out local instrumental glitches and confirms a cosmic wave propagating across Earth.

### Author
Participant 2 — Anisa Jalilova (gravitational-wave DSP, visualizations, and sonification).
