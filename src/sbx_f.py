#%%
# Data exploration for a single drilled column
import os
import re

import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt

# %%
# ==== Load data ====
ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<test>\d+)_P\d+_C(?P<col>\d+)')

folder = os.path.join('data')
def get_files(sensor:str, tool:int, col:int = None):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == sensor]
    file = [f for f in file if ptrn.match(f).group('test') == str(tool)]
    if col is not None:
        file = [f for f in file if ptrn.match(f).group('col') == str(col)]
    else:
        file = sorted(file, key = lambda f: int(ptrn.match(f).group('col')))
    return file

df_k = pd.read_csv(
    os.path.join(folder, get_files('Kistler', 2)[0]))
df_a = pd.read_csv(
    os.path.join(folder, get_files('Acc', 2)[0]))

col_ptrn = r'[A|a]rchivo'
# Remove columns with col_ptrn and 'Clasificacion'
cols_to_drop = [col for col in df_k.columns if re.match(col_ptrn, col)]
cols_to_drop.append('Clasificacion')
df_k.drop(
    columns=cols_to_drop, inplace=True)

cols_to_drop = [col for col in df_a.columns if re.match(col_ptrn, col)]
cols_to_drop.append('Clasificacion')
df_a.drop(
    columns=cols_to_drop, inplace=True)

# %%
plt.plot(df_k['t'], df_k['Fz'])
plt.show()

# %%
# ==== Analysis of Force ====
dt = df_k.loc[1, 't'] - df_k.loc[0, 't']
data = df_k.loc[(df_k['t']>42) & (df_k['t']<48)]
data = data[['Fx', 'Fy', 'Fz']].values

# %%
# ==== Analysis of Acceleration ====
dt = df_a.loc[1, 't'] - df_a.loc[0, 't']
data = df_a.loc[(df_a['t']>42) & (df_a['t']<48)]
data = data[['Aceleracion_x', 'Aceleracion_y', 'Aceleracion_z']].values

# %%
# === Plots ====
# Time series
plt.plot(
    data,
    label=['x', 'y', 'z'],
)
plt.legend()
plt.show()

# Frequency spectrum
freqs = np.fft.rfftfreq(data.shape[0], dt)
plt.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, :], axis=0)),
    label=['x', 'y', 'z']
)
plt.xlabel('Frequency (kHz)')
plt.legend()
plt.show()

# Spectrogram
nperseg = 256
noverlap = nperseg//2 + nperseg//4 + nperseg//8
f, t, Sxx = scipy.signal.spectrogram(
    data,
    fs=1/dt,
    window=('tukey', 0.25),
    nperseg=nperseg,
    noverlap=noverlap,
    axis=0,
    mode='psd',
)
plt.pcolormesh(
    t, f/1000, np.log2(Sxx[:, 2, :]), shading='gouraud')
plt.ylabel('Frequency [kHz]')
plt.xlabel('Time [s]')
plt.show()



# %%
# ==== Plot windows ====
win = scipy.signal.get_window(('tukey', 0.25), Nx=1024)
plt.plot(win)
plt.show()

# %%
# ==== Frequency filter (design) ====
cutoff = 20
numtaps = 2**9
b = scipy.signal.firwin(
    numtaps=numtaps,
    # width=0.2*cutoff,
    cutoff=cutoff,
    window=('kaiser', 1.),
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()

# %%
k = 2
data_filt = scipy.signal.lfilter(
    b, [1], data, axis=0)
plt.plot(
    np.diff(data_filt[numtaps//2:, k], n=1)/(dt),
    label='Filtered')
plt.plot(data[:, k], label='Original')
plt.legend()
plt.show()

# %%