# Data exploration for a single drilled column
# %%
# ==== Import packages ====
import os
import re
import json

import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt

# %%
ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<tool>\d+)_P\d+_C(?P<col>\d+)')

folder = os.path.join('data', 'raw')
def get_files(sensor:str, tool:int, col:int = None):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == sensor]
    file = [f for f in file if ptrn.match(f).group('tool') == str(tool)]
    if col is not None:
        file = [f for f in file if ptrn.match(f).group('col') == str(col)]
    else:
        file = sorted(file, key = lambda f: int(ptrn.match(f).group('col')))
    return file


# This function assumes that the files come sorted. <- solved
# TODO: make this function more robust.
def clean_data(files : str|list[str], features: list[str]):
    if isinstance(files, str):
        files = [files]
        files = sorted(files, key = lambda f: int(ptrn.match(f).group('col')))

    # Get metadata in data/preprocessed/segmentation.json
    segs_dir = os.path.join('data', 'preprocessed')
    with open(os.path.join(segs_dir, 'segmentation.json'), 'r') as sf:
        segs = json.load(sf)

    f = files[0]
    df = pd.read_csv(os.path.join(folder, f))
    df = df[['t', features[0]]]
    dt = df.loc[1, 't'] - df.loc[0, 't']
    segs_f = segs[f]
    Ii = segs_f['init_times'][0], segs_f['end_times'][0]
    ns = df.loc[(df['t']>Ii[0]) & (df['t']<Ii[1])].shape[0]

    data = []
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        segs_f = segs[f]

        holes = []
        for ti in segs_f['init_times']:
            seg = df.loc[df['t']>ti, features].values[:ns]
            holes.append(seg)
        holes = np.array(holes)
        data.append(holes)
    data = np.concatenate(data, axis=0)

    data = np.transpose(data, (0, 2, 1))

    # TODO: shape of data (n_holes, sensor, n_time_samples)
    return data, dt

# %%
# ==== Load data ====
data_file = get_files('Kistler', 2)
data, dt = clean_data(data_file, ['Fz'])
id_holes = np.arange(0, 152, 50)
data = data[id_holes, 0, :]

# %%
# === Plot in time =====
fig, axs = plt.subplots()
axs.plot(np.arange(data.shape[1])*dt, data.T)
plt.show()

# %%
# Frequency spectrum
id_holes = np.arange(0, 152, 50)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = int(25e3), int(29e3)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=id_holes,
)

axs[1].set_title('CFRP')
ni, nf = int(36e3), int(40e3)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=id_holes,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 8)
plt.show()

# %%
# ==== Frequency filter (design) ====
cutoff = np.array([590, 610])
numtaps_h = 2**10
b_h = scipy.signal.firwin(
    numtaps=numtaps_h,
    # width=0.1*cutoff,
    cutoff=cutoff,
    window=('kaiser', 5.),
    pass_zero=False,
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b_h, 1, worN=np.linspace(550, 650, 500), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()

# %%
cutoff = 60
numtaps_l = 2**8
b_l = scipy.signal.firwin(
    numtaps=numtaps_l,
    # width=0.1*cutoff,
    cutoff=cutoff,
    window=('kaiser', 4.),
    pass_zero=True,
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b_l, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()


# %%
hole = np.array([0, 3])
data_filt = scipy.signal.lfilter(
    b_h, [1], data, axis=1)
delay = int(1/(dt*600*4))
x1 = data_filt[:, numtaps_h//2:] + data_filt[:, numtaps_h//2-delay:-delay]*1j
x1 = scipy.signal.lfilter(
    b_l, [1], np.abs(x1), axis=1)
x1 = x1[:, numtaps_l//2:]

fig, axs = plt.subplots()
axst = axs.twinx()

axs.plot(
    data[hole].T,
    label=id_holes[hole],
    alpha=0.3)
axst.plot(
    x1[hole].T,
    label=id_holes[hole],
)

axst.legend()
plt.show()


# %%
# ==== Frequency filter (design) ====
cutoff = np.array([290, 310])
numtaps_h = 2**10
b_h = scipy.signal.firwin(
    numtaps=numtaps_h,
    # width=0.1*cutoff,
    cutoff=cutoff,
    window=('kaiser', 5.),
    pass_zero=False,
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b_h, 1, worN=np.linspace(250, 350, 500), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()

# %%
cutoff = 60
numtaps_l = 2**8
b_l = scipy.signal.firwin(
    numtaps=numtaps_l,
    # width=0.1*cutoff,
    cutoff=cutoff,
    window=('kaiser', 4.),
    pass_zero=True,
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b_l, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()


# %%
hole = np.array([0, 3])
data_filt = scipy.signal.lfilter(
    b_h, [1], data, axis=1)
delay = int(1/(dt*300*4))
x2 = data_filt[:, numtaps_h//2:] + data_filt[:, numtaps_h//2-delay:-delay]*1j
x2 = scipy.signal.lfilter(
    b_l, [1], np.abs(x2), axis=1)
x2 = x2[:, numtaps_l//2:]

fig, axs = plt.subplots()
axst = axs.twinx()

axs.plot(
    data[hole].T,
    label=id_holes[hole],
    alpha=0.3)
axst.plot(
    x2[hole].T,
    label=id_holes[hole],
)

axst.legend()
plt.show()



# %%
hole = 0
ns = data.shape[1]
ints = [1.8e4, 2e4, 3e4, 3.4e4, 4.4e4, 5e4]
ints = np.array(ints, dtype=int)
slices = [slice(ints[i], ints[i+1]) for i in range(len(ints)-1)]
colors = ['blue', 'orange', 'green', 'red', 'purple']
for sl, color in zip(slices, colors):
    plt.plot(
        x1[hole, sl], x2[hole, sl],
        color=color
    )

plt.show()






# %%
# ==== Import packages ====
import os
import re
import json

import pandas as pd
import numpy as np
import scipy
import pywt
import matplotlib.pyplot as plt


# %%
ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<tool>\d+)_P\d+_C(?P<col>\d+)')

folder = os.path.join('data', 'raw')
def get_files(sensor:str, tool:int, col:int = None):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == sensor]
    file = [f for f in file if ptrn.match(f).group('tool') == str(tool)]
    if col is not None:
        file = [f for f in file if ptrn.match(f).group('col') == str(col)]
    else:
        file = sorted(file, key = lambda f: int(ptrn.match(f).group('col')))
    return file


# This function assumes that the files come sorted. <- solved
# TODO: make this function more robust.
def clean_data(files : str|list[str], features: list[str]):
    if isinstance(files, str):
        files = [files]
        files = sorted(files, key = lambda f: int(ptrn.match(f).group('col')))

    # Get metadata in data/preprocessed/segmentation.json
    segs_dir = os.path.join('data', 'preprocessed')
    with open(os.path.join(segs_dir, 'segmentation.json'), 'r') as sf:
        segs = json.load(sf)

    f = files[0]
    df = pd.read_csv(os.path.join(folder, f))
    df = df[['t', features[0]]]
    dt = df.loc[1, 't'] - df.loc[0, 't']
    segs_f = segs[f]
    Ii = segs_f['init_times'][0], segs_f['end_times'][0]
    ns = df.loc[(df['t']>Ii[0]) & (df['t']<Ii[1])].shape[0]

    data = []
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        segs_f = segs[f]

        holes = []
        for ti in segs_f['init_times']:
            seg = df.loc[df['t']>ti, features].values[:ns]
            holes.append(seg)
        holes = np.array(holes)
        data.append(holes)
    data = np.concatenate(data, axis=0)

    data = np.transpose(data, (0, 2, 1))

  
    return data, dt

# %%
# ==== Test segmentation ====
data_file = get_files('Kistler', 3)
features = ['Fx', 'Fy', 'Fz', 'Potencia blanco']
data, dt = clean_data(data_file, features)

t = np.arange(data.shape[2]) * dt
for h in range(data.shape[0]):
    plt.plot(t, data[h, 3, :], alpha=0.2)

plt.show()

# %%

# 1. Choose a built-in discrete wavelet
wavelet = pywt.Wavelet('db3')

# 2. Compute the scaling function (phi) and mother wavelet (psi) at refinement level 5
phi, psi, x = wavelet.wavefun(level=5)

# 3. Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(x, phi, 'b')
ax1.set_title('Scaling Function (phi)')

ax2.plot(x, psi, 'r')
ax2.set_title('Wavelet Function (psi)')

plt.show()

# %%
w = pywt.Wavelet('db2')
level = 9
coeffs = pywt.wavedec(data, w, level=level, axis=0)

# %%
fig, axs = plt.subplots()
k = 0
axs.set_title(f'Level {k}/{level}')
axs.plot(
    coeffs[k][:, 2:],
    # label=['x', 'y'],
)
axs.legend()
plt.show()

# %%
# === Plots ====
# Time series
plt.plot(
    data[0],
    # label=['x', 'y', 'z'],
)
plt.legend()
plt.show()

# TODO: check FFT of more holes to see if pattern is preserved.
# TODO: explore FFT of other sensores, Fy, ... , acc.

# Frequency spectrum
id_holes = np.arange(0, 150, 15)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)
# ni, nf = int(24e3), int(30e3)
ni, nf = int(18e3), int(26e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
# ni, nf = int(34e3), int(42e3)
ni, nf = int(31e3), int(37e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')
# Log scale in y
# axs.set_yscale('log')
axs[0].legend()
axs[1].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, None)
plt.show()

# Spectrogram
nperseg = 512
noverlap = nperseg//2 + nperseg//4 + nperseg//8
f, t, Sxx = scipy.signal.spectrogram(
    data[3],
    fs=1/dt,
    window=('tukey', 0.25),
    nperseg=nperseg,
    noverlap=noverlap,
    axis=0,
    mode='psd',
)
plt.pcolormesh(
    t, f/1000, np.log2(Sxx), shading='gouraud')
plt.ylabel('Frequency [kHz]')
plt.xlabel('Time [s]')
plt.show()



# %%
# ==== Plot windows ====
win = scipy.signal.get_window(('tukey', 0.25), Nx=1024)
plt.plot(win)
plt.show()

# %%
numtaps = 2**10+1
cutoff = 20
b = scipy.signal.firls(
    numtaps=numtaps,
    bands=[0, 0.6*cutoff, 1.4*cutoff, 0.5/dt],
    desired=[1, 1, 0, 0],
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()

# %%
# ==== Frequency filter (design) ====
cutoff = np.array([590, 610])
numtaps = 2**9
b = scipy.signal.firwin(
    numtaps=numtaps,
    # width=0.1*cutoff,
    cutoff=cutoff,
    window=('kaiser', 5.),
    pass_zero=False,
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()


# %%
hole = 2
data_filt = scipy.signal.lfilter(
    b, [1], data, axis=1)
plt.plot(data[hole], label='Original', alpha=0.5)
# plt.plot(
#     (np.diff(data_filt[hole, numtaps//2:], n=1))**2/dt,
#     label='diff. Filtered')
plt.plot(
    (data_filt[hole, numtaps//2:])**2,
    label='Filtered')
plt.legend()
plt.show()

# TODO: Add a filter over the filter to remove oscillations.

# %%



# %%
# === Old stuff ====
# # %%
# fig, axs = plt.subplots()

# nrm = np.linalg.norm(np.diff(coeffs, n=1), ord=3)
# axs.plot(
#     (np.diff(coeffs, n=1)/nrm)**3,
# )
# axs.scatter(peaks, x[peaks], color='red')
# # axs.legend()
# plt.show()

# # %%
# fig, axs = plt.subplots()

# axs.plot(
#     np.arange(df['Fz'].shape[0])*dt,
#     df['Fz'],
# )
# axs.scatter(peaks*rat_dt*dt, np.zeros_like(peaks), color='red')
# # axs.legend()
# plt.show()

# # %%
# fig, axs = plt.subplots()

# axs.plot(
#     np.arange(df['Fz'].shape[0])*dt,
#     df['Fz'],
#     alpha=0.5,
# )
# axs.scatter(init_times, np.zeros_like(init_times), color='red')
# axs.scatter(last_times, np.zeros_like(last_times), color='green')
# # axs.legend()
# plt.show()
