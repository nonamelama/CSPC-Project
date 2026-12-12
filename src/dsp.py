import numpy as np
import h5py
from scipy.signal import butter, filtfilt, find_peaks, spectrogram
import matplotlib as plt

def load(path):
    with h5py.File(path, 'r') as file:
        strain = file.get('strain/Strain')
        dt = float(strain.attrs['Xspacing'])
        strain = np.array(strain)
        if strain.size == 0 or not np.all(np.isfinite(strain)) or dt<=0:
            raise ValueError        
        fs = 1/dt
    return(strain,fs)

path = "data/H-H1_LOSC_4_V2-1126259446-32.hdf5"
h1,h_fs = load(path)
path = "data/L-L1_LOSC_4_V2-1126259446-32.hdf5"
l1, l_fs = load(path)

if not (len(h1)==len(l1) and np.isclose(h_fs, l_fs)):
    raise ValueError 

def flt(x, fs):
    b, a = butter(4, [35.0, 350.0], btype="band", fs=fs)
    clean = filtfilt(b, a, x)
    w = int(0.02 * fs)
    env = np.convolve(np.abs(clean), np.ones(w) / w, mode="same")

    t = np.arange(len(x)) / fs
    peaks, _ = find_peaks(env, prominence=0.15, distance=int(2 * fs))
    t_x = t[peaks]

    f, tt, S = spectrogram(clean, fs, nperseg=256)
    plt.pcolormesh(tt, f, S)

    return clean, env, t_x

h_signal, h_env, t_l = flt(h1, h_fs)
l_signal, l_env, t_l = flt(l1, l_fs)
h_max = np.argmax(h_env)
l_max = np.argmax(l_env)

print(h_max, l_max)
