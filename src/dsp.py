import numpy as np
import h5py

def load(path):
    with h5py.File(path, 'r') as file:
        data_strain = file.get('strain')
        strain = data_strain.get('Strain')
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
    
print("H1:", h1.shape, "fs:", h_fs)
print("L1:", l1.shape, "fs:", l_fs)
          