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
    
    key_ = f.replace('Acc', 'Kistler')

    segs_f = segs[key_]


    Ii = segs_f['init_times'][0], segs_f['end_times'][0]
    ns = df.loc[(df['t']>Ii[0]) & (df['t']<Ii[1])].shape[0]

    data = []
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        key_ = f.replace('Acc', 'Kistler')
        segs_f = segs[key_]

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
# ==== Load data ====
tool = 2
data_file = get_files('Kistler', tool)
data, dt = clean_data(data_file, ['Fz'])
id_holes = np.arange(0, 152, 50)
data = data[id_holes, 0, :]

# %%
# === Plot in time =====
fig, axs = plt.subplots()
fig.suptitle(f'Tool {tool}')

axs.plot(
    np.arange(data.shape[1])*dt,
    data.T,
    label=[f'Hole {h}' for h in id_holes])

axs.legend()
axs.set_xlabel('Time (s)')
axs.set_ylabel('Fz')

dir = os.path.join('images', '2026-05-27_Report')
os.makedirs(dir, exist_ok=True)

plt.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_Time.png'), dpi=300)
plt.show()

# %%
# Frequency spectrum
id_holes = np.arange(0, 152, 50)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3), int(29e3)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)

axs[1].set_title('CFRP')
ni, nf = int(36e3), int(40e3)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 8)

plt.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_FFT.png'), dpi=300)
plt.show()

# %%
# ==== Feature x1 (600 Hz peak) ====
# Bandpass filter around 600 Hz
f_peak = 600
cutoff = f_peak + np.array([-10, 10])
numtaps_h = 2**10
b_h = scipy.signal.firwin(
    numtaps=numtaps_h,
    cutoff=cutoff,
    window=('kaiser', 5.),
    pass_zero=False,
    fs=1/dt,
)

# Lowpass filter to smoothen the envelope
cutoff = 60
numtaps_l = 2**8
b_l = scipy.signal.firwin(
    numtaps=numtaps_l,
    cutoff=cutoff,
    window=('kaiser', 4.),
    pass_zero=True,
    fs=1/dt,
)

# Compute feature x1
data_filt = scipy.signal.lfilter(
    b_h, [1], data, axis=1)
delay = int(1/(dt*f_peak*4))
x1 = data_filt[:, numtaps_h//2:] + data_filt[:, numtaps_h//2-delay:-delay]*1j
x1 = scipy.signal.lfilter(
    b_l, [1], np.abs(x1), axis=1)
x1 = x1[:, numtaps_l//2:]

hole = np.array([0, 3])
fig, axs = plt.subplots()
axst = axs.twinx()

axs.plot(
    np.arange(data.shape[1])*dt,
    data[hole].T,
    alpha=0.3)
axst.plot(
    np.arange(x1.shape[1])*dt,
    x1[hole].T,
    label=[f'Hole {h}' for h in id_holes[hole]],
)

axst.legend()
plt.show()

# %%
# ======================= Import Force data ==========================
tool = 5
data_file = get_files('Kistler', tool) # Tool 2
features = ['Fx', 'Fy', 'Fz', 'Potencia blanco']
data, dt = clean_data(data_file, features)


#%%
# Visual exploration

# All features
id_holes = np.arange(0, 150, 15)
t = np.arange(data.shape[2]) * dt
fig, axs = plt.subplots(len(features), 1, figsize=(10, 8), sharex=True)

for i, feat in enumerate(features):
    for h in id_holes:
        axs[i].plot(t, data[h, i, :], alpha=0.4)
    axs[i].set_title(feat)

plt.tight_layout()
fig.legend(
    [f'Hole {h}' for h in id_holes],
    loc = 'lower center',
    ncol = len(id_holes)
)

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.show()


# Per feature, plot all holes together.
plt.figure()
id_holes = np.arange(0, 150, 15)
id_feat = 2
t = np.arange(data.shape[2]) * dt

for h in id_holes:
    plt.plot(t, data[h, id_feat, :], alpha=0.7)
plt.title(f'Tool {tool} - {features[id_feat]}')
plt.legend(id_holes)
plt.show()

#%%
# Fx - FFT 
id_holes = np.arange(0, 150, 15)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = int(24.5e3), int(30e3)

freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes,0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)

ni, nf = int(35e3), int(41e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')

#%%
# Fy
id_holes = np.arange(0, 150, 15)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = int(24.5e3), int(30e3)

freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes,0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
ni, nf = int(35e3), int(41e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')


# %%
# Fz
id_holes = np.arange(0, 150, 15)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = int(24.5e3), int(30e3)

freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes,2, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
ni, nf = int(35e3), int(41e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 2, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')

# %%
# Potencia
id_holes = np.arange(0, 150, 15)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = int(24.5e3), int(30e3)

freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes,3, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
# ni, nf = int(34e3), int(42e3)
ni, nf = int(35e3), int(41e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 3, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')

# %%
# ================ Import Acc data ===============================
tool = 5
features = ['Aceleracion_x', 'Aceleracion_y', 'Aceleracion_z']

data_file = get_files('Acc', tool) # Tool 5
data, dt = clean_data(data_file, features)


#%%
# All features
id_holes = np.arange(0, 150, 15)
id_feat = 0
t = np.arange(data.shape[2]) * dt
fig, axs = plt.subplots(len(features), 1, figsize=(10, 8), sharex=True)

for i, feat in enumerate(features):
    for h in id_holes:
        axs[i].plot(t, data[h, i, :], alpha=0.4)
    axs[i].set_title(feat)

plt.tight_layout()
plt.legend(id_holes)
plt.show()



# Per feature, plot all holes together.

plt.figure()
id_holes = np.arange(0, 150, 15)
id_feat = 2
t = np.arange(data.shape[2]) * dt

for h in id_holes:
    plt.plot(t, data[h, id_feat, :], alpha=0.7)
plt.title(f'Tool {tool} - {features[id_feat]}')
plt.legend(id_holes)
plt.show()

# %%
