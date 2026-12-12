import numpy as np
import h5py
from scipy.signal import butter, filtfilt
from scipy.signal.windows import tukey
import pandas as pd

def load(path):
    with h5py.File(path, 'r') as file:
        strain = file.get('strain/Strain')
        if strain is None: raise ValueError
        dt = float(strain.attrs['Xspacing'])
        strain = np.array(strain)
        if strain.size == 0 or not np.all(np.isfinite(strain)) or dt<=0:
            raise ValueError        
        fs = 1/dt
        return strain, fs

def flt(x, fs, w):
    b, a = butter(4, [35.0, 350.0], btype="band", fs=fs)
    x = (x - np.mean(x)) * tukey(len(x), alpha = 0.1)
    clean = filtfilt(b, a, x)
    env = np.convolve(np.abs(clean), np.ones(w) / w, mode="same")

    return clean, env        

if __name__ == "__main__":    
    path = "data/H-H1_LOSC_4_V2-1126259446-32.hdf5"
    h1,h_fs = load(path)
    path = "data/L-L1_LOSC_4_V2-1126259446-32.hdf5"
    l1, l_fs = load(path)
    w = int(round(0.02 * h_fs))

    if not (len(h1)==len(l1) and np.isclose(h_fs, l_fs)):
        raise ValueError 

    h_signal, h_env = flt(h1, h_fs, w)
    l_signal, l_env = flt(l1, l_fs, w)

    #window around 16th second:
    start = int(16.2 * h_fs) 
    end = int(16.5 * h_fs)
    h_win = h_signal[start:end]
    l_win = l_signal[start:end]
    corr = np.correlate(h_win, -l_win, mode="full")
    zero = len(l_win) - 1
    corr = corr[zero - w : zero + w + 1]
    lag = np.argmax(corr) - w
    dt = (lag / l_fs) * 1000

    h_snr = np.max(h_env[start:end]) / np.median(h_env)
    l_snr = np.max(l_env[start:end]) / np.median(l_env)

    pd.DataFrame([{"dt_ms": dt, "h_snr": h_snr, "l_snr": l_snr}]).to_csv("results/metrics.csv", index = False)


