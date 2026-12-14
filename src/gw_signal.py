"""Gravitational-wave signal processing, plots and sonification (Participant 2: GW150914)."""
from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, spectrogram
from scipy.signal.windows import tukey


def load(path: str | Path) -> tuple[np.ndarray, float]:
    with h5py.File(path, "r") as file:
        strain = file.get("strain/Strain")
        if strain is None:
            raise ValueError("Strain dataset not found")
        dt = float(strain.attrs["Xspacing"])
        data = np.array(strain)
        if data.size == 0 or not np.all(np.isfinite(data)) or dt <= 0:
            raise ValueError("Invalid strain data")
        return data, 1.0 / dt


def flt(x: np.ndarray, fs: float, w: int, low: float = 35.0, high: float = 350.0) -> tuple[np.ndarray, np.ndarray]:
    if low <= 0 or low >= high or high >= fs / 2:
        raise ValueError("Invalid filter frequencies")
    b, a = butter(4, [low, high], btype="band", fs=fs)
    windowed = (x - np.mean(x)) * tukey(len(x), alpha=0.1)
    clean = filtfilt(b, a, windowed)
    env = np.convolve(np.abs(clean), np.ones(w) / w, mode="same")
    return clean, env


def cross_correlate(h_signal: np.ndarray, l_signal: np.ndarray, fs: float, max_lag_ms: float = 20.0) -> dict:
    h0 = h_signal - np.mean(h_signal)
    l0 = l_signal - np.mean(l_signal)
    max_lag = int(round(max_lag_ms * fs / 1000.0))
    norm = np.linalg.norm(h0) * np.linalg.norm(l0)
    if norm == 0:
        raise ValueError("Cannot correlate zero-energy signals")

    results = {}
    lags = np.arange(-len(l0) + 1, len(h0))
    valid = np.abs(lags) <= max_lag
    valid_lags = lags[valid]

    for polarity, label in [(1, "normal"), (-1, "inverted")]:
        corr = np.correlate(h0, polarity * l0, mode="full")[valid] / norm
        peak = int(np.argmax(corr))
        results[label] = {
            "delay_ms": float(valid_lags[peak] / fs * 1000.0),
            "correlation": float(corr[peak]),
        }
    return results


def make_wav(h_sig: np.ndarray, l_sig: np.ndarray, fs: float, out: str | Path = "results/chirp.wav") -> np.ndarray:
    s1, s2 = int(15.4 * fs), int(17.4 * fs)
    win = tukey(s2 - s1, alpha=0.1)
    wav = np.column_stack([h_sig[s1:s2] * win, l_sig[s1:s2] * win])
    peak = np.max(np.abs(wav))
    if peak == 0 or not np.all(np.isfinite(wav)):
        raise ValueError("Invalid audio signal")
    wav = (wav / peak) * 0.9
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_path), int(fs // 2), (wav * 32767).astype(np.int16))
    return wav


def make_plots(h1_raw: np.ndarray, h_signal: np.ndarray, l_signal: np.ndarray,
               fs: float, dt_ms: float, figures_dir: str | Path = "results/figures") -> None:
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(len(h1_raw)) / fs
    lag = int(round((dt_ms / 1000.0) * fs))
    l_shift = -np.roll(l_signal, lag)
    start, end = int(16.25 * fs), int(16.55 * fs)

    # 1. Filtered & aligned waveforms
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    ax1.plot(t[start:end], h_signal[start:end], label="H1")
    ax1.set_ylabel("Strain")
    ax1.set_title("H1 and L1 Filtered Waveforms")
    ax1.legend()

    ax2.plot(t[start:end], l_signal[start:end], alpha=0.5, label="L1")
    ax2.plot(t[start:end], l_shift[start:end], "--", label=f"-L1 shifted ({abs(dt_ms):.2f} ms)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Strain")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "waveforms.png", dpi=150)
    plt.close(fig)

    # 2. Amplitude spectrum & time-frequency spectrogram
    quiet = h1_raw[:int(5 * fs)]
    burst = h1_raw[int(15.9 * fs):int(16.9 * fs)]
    fq = np.fft.rfftfreq(len(quiet), 1.0 / fs)
    aq = np.abs(np.fft.rfft(quiet - np.mean(quiet))) / len(quiet) * 2
    fb = np.fft.rfftfreq(len(burst), 1.0 / fs)
    ab = np.abs(np.fft.rfft(burst - np.mean(burst))) / len(burst) * 2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.loglog(fq[1:], aq[1:], label="Quiet (0-5 s)")
    ax1.loglog(fb[1:], ab[1:], alpha=0.8, label="Merger (~16.4 s)")
    ax1.axvline(35, color="r", linestyle="--", label="35-350 Hz")
    ax1.axvline(350, color="r", linestyle="--")
    ax1.set_xlim(10, fs / 2)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("H1 Amplitude Spectrum")
    ax1.legend()

    sf, st, S = spectrogram(h_signal, fs=fs, nperseg=256, noverlap=240)
    t_mask = (st >= 15.8) & (st <= 16.8)
    f_mask = (sf >= 20) & (sf <= 400)
    ax2.pcolormesh(st[t_mask], sf[f_mask], 10 * np.log10(S[np.ix_(f_mask, t_mask)] + 1e-60), shading="auto")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (Hz)")
    ax2.set_title("H1 Spectrogram")
    plt.tight_layout()
    plt.savefig(fig_dir / "spectrogram.png", dpi=150)
    plt.close(fig)


def run(h1_path: str | Path = "data/H-H1_LOSC_4_V2-1126259446-32.hdf5",
        l1_path: str | Path = "data/L-L1_LOSC_4_V2-1126259446-32.hdf5") -> None:
    h1, h_fs = load(h1_path)
    l1, l_fs = load(l1_path)
    if not (len(h1) == len(l1) and np.isclose(h_fs, l_fs)):
        raise ValueError("H1 and L1 data are incompatible")

    w = int(round(0.02 * h_fs))
    h_signal, h_env = flt(h1, h_fs, w)
    l_signal, l_env = flt(l1, l_fs, w)

    start, end = int(16.2 * h_fs), int(16.5 * h_fs)
    corr_res = cross_correlate(h_signal[start:end], l_signal[start:end], h_fs)
    dt_ms = corr_res["inverted"]["delay_ms"]
    h_snr = float(np.max(h_env[start:end]) / np.median(h_env))
    l_snr = float(np.max(l_env[start:end]) / np.median(l_env))

    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "dt_ms": abs(dt_ms),
        "normal_delay_ms": corr_res["normal"]["delay_ms"],
        "normal_correlation": corr_res["normal"]["correlation"],
        "inverted_delay_ms": dt_ms,
        "inverted_correlation": corr_res["inverted"]["correlation"],
        "h_snr": h_snr,
        "l_snr": l_snr,
    }]).to_csv(tables_dir / "metrics.csv", index=False)

    make_wav(h_signal, l_signal, h_fs, "results/chirp.wav")
    make_plots(h1, h_signal, l_signal, h_fs, dt_ms, "results/figures")


if __name__ == "__main__":
    run()
