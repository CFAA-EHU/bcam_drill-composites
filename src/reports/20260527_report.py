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
