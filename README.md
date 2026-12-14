# CSPC Project: Tabular Data Analysis and GW150914 Signal Processing

Course project for Computer Science for Physics and Chemistry (UFAZ).

The project has two parts:
- **Part 1:** tabular analysis of two catalogues, MAGIC Gamma Telescope (gamma vs hadron showers) and GWTC-1 (gravitational-wave events).
- **Part 2:** signal processing and sonification of the binary black hole merger GW150914 from the LIGO Hanford (H1) and Livingston (L1) detectors.

---

## Setup

    conda env create -f environment.yml
    conda activate cspc

## Run

    snakemake --cores 1      # full pipeline
    pytest -v                # tests

Outputs go to `results/` and `data/processed/`. These are generated and not tracked by git.

---

## Part 1: Tabular Data Analysis

**Author:** Narmin Khalilova

### Data

- **MAGIC Gamma Telescope (UCI):** https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
  - `data/telescope_data.csv`: 19,020 rows, 10 features, class `g`/`h`
- **GWTC-1 confident events (GWOSC):** https://www.gwosc.org/eventapi/html/GWTC-1-confident/
  - `data/GWTC-1-confident.csv`: 11 events

---

## Part 2: Gravitational-Wave Signal Processing and Sonification (GW150914)

**Author:** Anisa Jalilova

This module analyses raw strain recordings of GW150914, extracts physical arrival-time and SNR metrics, generates diagnostic plots, and sonifies the merger chirp into stereo audio.

### Data

- **GWOSC GW150914 strain data:** https://gwosc.org/events/GW150914/
  - `data/H-H1_LOSC_4_V2-1126259446-32.hdf5`: 32 s, 4096 Hz, 131,072 samples
  - `data/L-L1_LOSC_4_V2-1126259446-32.hdf5`: 32 s, 4096 Hz, 131,072 samples

### Pipeline Structure

- `src/dsp.py`: loads HDF5 strain arrays, applies a Tukey window (α = 0.1) and a 4th-order zero-phase Butterworth bandpass filter (35–350 Hz), computes moving-average envelopes (0.02 s window), estimates the H1–L1 time lag via cross-correlation with inverted L1, and saves metrics to `results/tables/metrics.csv`.
- `src/sonify.py`: extracts a 2.0 s window (15.4–17.4 s) around the merger, normalizes amplitude to 0.9 of full scale, and exports a 16-bit stereo WAV file slowed down 2× (2048 Hz sample rate, 4.0 s duration; left channel = H1, right channel = L1) to `results/chirp.wav`.
- `src/plot.py`: generates `results/figures/waveforms.png` and `results/figures/spectrogram.png`.
- `tests/test_dsp_sonify.py`: unit tests (`pytest`) checking bandpass filtering on synthetic signals, invalid frequency bounds (`ValueError`), and audio output validity.

### Results

| Metric | Value | Description |
| :--- | :---: | :--- |
| **`dt_ms`** | 5.37 ms | Arrival-time delay between H1 and L1 (22 samples at 4096 Hz) |
| **`h_snr`** | 1.92 | Peak-to-median envelope SNR in H1 (16.2–16.5 s window) |
| **`l_snr`** | 1.37 | Peak-to-median envelope SNR in L1 (16.2–16.5 s window) |

- Filtered waveforms: `results/figures/waveforms.png`
- Amplitude spectrum and spectrogram: `results/figures/spectrogram.png`
- Sonified audio (2× slowed): `results/chirp.wav`

![H1 and L1 Filtered Waveforms](results/figures/waveforms.png)
![H1 Amplitude Spectrum and Spectrogram](results/figures/spectrogram.png)

### Physical Interpretation

**1. Why the 35–350 Hz bandpass limits?**
In the log-log amplitude spectrum (`spectrogram.png`, left), detector noise rises sharply below 35 Hz due to seismic and suspension vibrations. Above 350 Hz, laser shot noise and narrow instrumental lines (such as mirror suspension resonances near 330 Hz, 500 Hz, and 1000 Hz) dominate. The 35–350 Hz band isolates LIGO's most sensitive region, where the GW150914 inspiral-merger signal sweeps.

**2. What does the spectrogram reveal that a single FFT spectrum cannot?**
A standard FFT averages power over the full time window. It shows *which* frequencies are elevated during the event (35–250 Hz) but discards *when* they occur. The spectrogram (`spectrogram.png`, right) captures the temporal evolution around 16.38–16.44 s, showing the upward-sweeping chirp
