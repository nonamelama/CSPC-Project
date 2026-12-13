import numpy as np
import h5py
from scipy.signal import butter, filtfilt
from scipy.signal.windows import tukey
import pandas as pd


def load(path):
    with h5py.File(path, 'r') as file:
        strain = file.get('strain/Strain')

        if strain is None:
            raise ValueError("Strain dataset not found")

        dt = float(strain.attrs['Xspacing'])
        strain = np.array(strain)

        if strain.size == 0 or not np.all(np.isfinite(strain)) or dt <= 0:
            raise ValueError("Invalid strain data")

        fs = 1 / dt
        return strain, fs


def flt(x, fs, w, low=35.0, high=350.0):
    if low <= 0 or low >= high or high >= fs / 2:
        raise ValueError("Invalid filter frequencies")

    b, a = butter(4, [low, high], btype="band", fs=fs)

    x = (x - np.mean(x)) * tukey(len(x), alpha=0.1)

    clean = filtfilt(b, a, x)

    env = np.convolve(
        np.abs(clean),
        np.ones(w) / w,
        mode="same"
    )

    return clean, env


def cross_correlate(h_signal, l_signal, fs, max_lag_ms=20):
    h_signal = h_signal - np.mean(h_signal)
    l_signal = l_signal - np.mean(l_signal)

    max_lag = int(round(max_lag_ms * fs / 1000))

    results = {}

    for polarity, label in [(1, "normal"), (-1, "inverted")]:
        corr = np.correlate(
            h_signal,
            polarity * l_signal,
            mode="full"
        )

        lags = np.arange(-len(l_signal) + 1, len(h_signal))

        valid = np.abs(lags) <= max_lag

        corr = corr[valid]
        valid_lags = lags[valid]

        norm = np.linalg.norm(h_signal) * np.linalg.norm(l_signal)

        if norm == 0:
            raise ValueError("Cannot correlate zero-energy signals")

        corr = corr / norm

        peak = np.argmax(corr)
        lag = valid_lags[peak]

        delay_ms = lag / fs * 1000

        results[label] = {
            "delay_ms": delay_ms,
            "correlation": corr[peak]
        }

    return results


if __name__ == "__main__":

    h1, h_fs = load("../data/H-H1_LOSC_4_V2-1126259446-32.hdf5")
    l1, l_fs = load("../data/L-L1_LOSC_4_V2-1126259446-32.hdf5")

    if not (len(h1) == len(l1) and np.isclose(h_fs, l_fs)):
        raise ValueError("H1 and L1 data are incompatible")

    w = int(round(0.02 * h_fs))

    h_signal, h_env = flt(h1, h_fs, w)
    l_signal, l_env = flt(l1, l_fs, w)

    start = int(16.2 * h_fs)
    end = int(16.5 * h_fs)

    h_win = h_signal[start:end]
    l_win = l_signal[start:end]

    results = cross_correlate(h_win, l_win, h_fs)

    h_snr = np.max(h_env[start:end]) / np.median(h_env)
    l_snr = np.max(l_env[start:end]) / np.median(l_env)

    print("\n--- Refined Cross-Correlation ---")

    for label, result in results.items():
        print(
            f"{label.capitalize()} L1: "
            f"delay = {result['delay_ms']:.2f} ms, "
            f"correlation = {result['correlation']:.4f}"
        )

    pd.DataFrame([{
        "normal_delay_ms": results["normal"]["delay_ms"],
        "normal_correlation": results["normal"]["correlation"],
        "inverted_delay_ms": results["inverted"]["delay_ms"],
        "inverted_correlation": results["inverted"]["correlation"],
        "h_peak_envelope_ratio": h_snr,
        "l_peak_envelope_ratio": l_snr
    }]).to_csv(
        "../results/tables/refined_metrics.csv",
        index=False
    )