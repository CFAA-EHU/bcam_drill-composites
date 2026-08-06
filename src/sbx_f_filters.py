# Data exploration for a single drilled column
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
features = ['Fz']
data, dt = clean_data(data_file, features)

# t = np.arange(data.shape[2]) * dt
# for h in range(data.shape[0]):
#     plt.plot(t, data[h, 3, :], alpha=0.2)

# plt.show()

# %%
# ==== Design filter: part I ====
wp = [155, 165]
ws = [151, 175]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='ba',
    fs=1/dt,
)

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

w, h = scipy.signal.freqz(*system, worN=2**12, fs=1/dt)
axs.plot(w, np.abs(h))
axs.set_ylabel('Magnitude', color='b')

w, gd = scipy.signal.group_delay(system, w=2**11, fs=1/dt)
axst.plot(w, gd, 'r')
axst.set_ylabel('Group delay (samples)', color='r')

axs.set_xlim(30, 50)

plt.show()

# %%
# ==== Design filter: part II ====
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

x = np.zeros(2**13)
L = 1
x[:L] = 1/(L*dt)
fx = scipy.signal.sosfilt(system, x)

fig, axs = plt.subplots(ncols=1)

# ax.plot(x, label='Original')
axs.plot(fx[1:], label='Filtered')
axs.legend()
axs.set_xlim(0, None)

plt.show()


# %%
# ==== Filter data ====
wp = 10
ws = 40
gpass = 1
gstop = 30
ftype = 'cheby1'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

axs.plot(data[0, 0, :], label='Original')
axs.plot(fdata[0, 0, :], label='Filtered')
axs.legend()

axst.plot(np.diff(fdata[0, 0, :], n=1)**2, 'r', label='d Filtered')
axst.legend()

plt.show()

# %%
# ===== Frequency: 145 Hz =====
wp = [136, 145]
ws = [125, 149]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)
delay = 344 // (5*4)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 150
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%
# ===== Frequency: 155 Hz =====
wp = [155, 165]
ws = [151, 175]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)
delay = 327 // (5*4)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 150
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%
# ===== Frequency: 40 Hz =====
wp = [35, 45]
ws = [30, 50]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)
delay = 1310//(4*5)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 150
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%
