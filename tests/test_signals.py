import sys
import os
sys.path.insert(0, "src")

import numpy as np
import pytest
from dsp import flt
from sonify import make_wav

def test_bandpass():
    fs = 4096.0
    t = np.arange(int(4 * fs)) / fs
    sig = np.sin(2 * np.pi * 100 * t)
    noise = 2.0 * np.sin(2 * np.pi * 5 * t) + 2.0 * np.sin(2 * np.pi * 1000 * t)
    w = int(round(0.02 * fs))

    clean, _ = flt(sig + noise, fs, w, 35.0, 350.0)
    mid = slice(int(1.0 * fs), int(3.0 * fs))
    assert np.allclose(clean[mid], sig[mid], atol=0.05)

def test_invalid_band():
    fs = 4096.0
    x = np.ones(1024)
    with pytest.raises(ValueError):
        flt(x, fs, 10, 350.0, 35.0)
    with pytest.raises(ValueError):
        flt(x, fs, 10, -10.0, 350.0)

def test_sonify(tmp_path):
    fs = 4096.0
    t = np.arange(int(20 * fs)) / fs
    h = np.sin(2 * np.pi * 120 * t)
    l = -np.sin(2 * np.pi * 120 * t)
    out = tmp_path / "test.wav"

    wav = make_wav(h, l, fs, str(out))
    assert np.all(np.isfinite(wav))
    assert np.max(np.abs(wav)) <= 1.0
    assert os.path.exists(out) and os.path.getsize(out) > 0
