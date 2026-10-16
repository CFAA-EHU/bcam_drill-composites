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
# ==== Helper functions ====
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
data_, dt = clean_data(data_file, ['Fx', 'Fy', 'Fz', 'Potencia blanco'])
id_holes = np.arange(0, 152, 50)
data = data_[id_holes, 3, :] # Change the index for feature to analyze
dt_f = dt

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
axs.set_xlim(1.5, 6.)

dir = os.path.join('images', '2026-05-27_Report')
os.makedirs(dir, exist_ok=True)

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_Time.png'), dpi=300)
plt.show()

#%%
# Frequency spectrum - Fx
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3), int(29e3)
id_holes = np.arange(0, 152, 50)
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

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fx_FFT.png'), dpi=300)
plt.show()


# Plot Aluminum peak at 750 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(25e3), int(29e3)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.74, 0.76)
axs.set_ylim(0, 3)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.74, 0.76, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fx_FFT_750Hz.png'), dpi=300)
plt.show()


# Plot Aluminum peak at 600 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(25e3), int(29e3)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.59, 0.61)
axs.set_ylim(0, 1.5)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.59, 0.61, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fx_FFT_600Hz.png'), dpi=300)
plt.show()


#%%

# Frequency spectrum - Fy
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3), int(29e3)
id_holes = np.arange(0, 152, 50)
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

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fy_FFT.png'), dpi=300)
plt.show()


# Plot Aluminum peak at 450 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(25e3), int(29e3)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.44, 0.46)
axs.set_ylim(0, 2.5)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.44, 0.46, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fy_FFT_450Hz.png'), dpi=300)
plt.show()


# Plot Aluminum peak at 600 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(25e3), int(29e3)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.59, 0.61)
axs.set_ylim(0, 3.2)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.59, 0.61, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fy_FFT_600Hz.png'), dpi=300)
plt.show()



# %%
# Frequency spectrum - Fz
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3), int(29e3)
id_holes = np.arange(0, 152, 50)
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

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_FFT.png'), dpi=300)
plt.show()


# Plot Aluminum peak at 600 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(25e3), int(29e3)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.59, 0.61)
axs.set_ylim(0, 2)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.59, 0.61, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_FFT_600Hz.png'), dpi=300)
plt.show()


# Plot CRFP peak at 300 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(36e3), int(40e3)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.29, 0.31)
axs.set_ylim(0, 2)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.29, 0.31, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_FFT_300Hz.png'), dpi=300)
plt.show()


#%%
# Frequency spectrum - Potencia
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3), int(29e3)
id_holes = np.arange(0, 152, 50)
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
axs[1].set_ylim(0, 0.01)

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Potencia_FFT.png'), dpi=300)
plt.show()




# %%
# ===== Change of state =====
cutoff = 20
numtaps = 2**9
b = scipy.signal.firwin(
    numtaps=numtaps,
    cutoff=cutoff,
    window=('kaiser', 2.),
    pass_zero=True,
    fs=1/dt,
)

data_filt = scipy.signal.lfilter(
    b, [1], data, axis=1)
hole = 2
fig, axs = plt.subplots(figsize=(8, 6))
axst = axs.twinx()

axs.set_title(f'Tool {tool} - Hole {id_holes[hole]}')
axs.plot(
    np.arange(data.shape[1])*dt,
    data[hole, :],
    alpha=0.4,
    label='Original'
)
axs.plot(
    np.arange(data.shape[1]-numtaps//2)*dt,
    data_filt[hole, numtaps//2:],
    label='Filtered',
    color='red',
)
n = 1
axst.plot(
    np.arange(data.shape[1]-numtaps//2-n)*dt,
    (np.diff(data_filt[hole, numtaps//2:], n=n))**2,
    label=r'$(d\,\text{Filtered})^2$',
    color='green',
)

axs.set_xlim(1.5, 6.)
axs.set_xlabel('Time (s)')
axs.set_ylabel('Fz')
axst.set_ylabel(r'$(d\,\text{Filtered})^2$')

# Put all legend in the same frame.
axs.legend(loc='upper left')
axst.legend(loc='upper right')

#fig.savefig(
#    os.path.join(dir, f'Tool_{tool}_Fz_Change.png'), dpi=300)
plt.show()

# Plot zoom at the middle change
fig, axs = plt.subplots(figsize=(5, 6))
axst = axs.twinx()

axs.plot(
    np.arange(data.shape[1])*dt,
    data[hole, :],
    alpha=0.4,
    label='Original'
)
axs.plot(
    np.arange(data.shape[1]-numtaps//2)*dt,
    data_filt[hole, numtaps//2:],
    label='Filtered',
    color='red',
)
n = 1
axst.plot(
    np.arange(data.shape[1]-numtaps//2-n)*dt,
    (np.diff(data_filt[hole, numtaps//2:], n=n))**2,
    label=r'$(d\,\text{Filtered})^2$',
    color='green',
)

axs.set_xlim(3., 3.5)

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_Change_Zoom.png'), dpi=300)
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
fig.suptitle(f'Tool {tool}')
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

axs.set_xlabel('Time (s)')
axs.set_ylabel('Fz')
axst.set_ylabel('Feature x1')
axs.set_xlim(1.5, 6.)
axst.legend()

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_x1.png'), dpi=300)
plt.show()

# %%
# ==== Feature x1 (300 Hz peak) ====
# Bandpass filter around 300 Hz
f_peak = 300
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

# Compute feature x2
data_filt = scipy.signal.lfilter(
    b_h, [1], data, axis=1)
delay = int(1/(dt*f_peak*4))
x2 = data_filt[:, numtaps_h//2:] + data_filt[:, numtaps_h//2-delay:-delay]*1j
x2 = scipy.signal.lfilter(
    b_l, [1], np.abs(x2), axis=1)
x2 = x2[:, numtaps_l//2:]

hole = np.array([0, 3])
fig, axs = plt.subplots()
fig.suptitle(f'Tool {tool}')
axst = axs.twinx()

axs.plot(
    np.arange(data.shape[1])*dt,
    data[hole].T,
    alpha=0.3)
axst.plot(
    np.arange(x2.shape[1])*dt,
    x2[hole].T,
    label=[f'Hole {h}' for h in id_holes[hole]],
)

axs.set_xlabel('Time (s)')
axs.set_ylabel('Fz')
axst.set_ylabel('Feature x2')
axs.set_xlim(1.5, 6.)
axst.legend()

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Fz_x2.png'), dpi=300)
plt.show()

# %%
# ==== Feature space =====
# Increase font size
plt.rcParams.update({'font.size': 13})

# Plot evolution of features.
fig, axs = plt.subplots(ncols=2, nrows=2, sharex=True, sharey=True, figsize=(10, 10))
fig.suptitle(f'Tool {tool} - Feature space')

ints = [1.8e4, 2.4e4, 3e4, 3.4e4, 4.4e4, 5e4]
ints = np.array(ints, dtype=int)
slices = [slice(ints[i], ints[i+1]) for i in range(len(ints)-1)]
colors = ['black', 'green', 'orange', 'red', 'purple']
labels = ['->Alu', 'Alu', 'Alu->CFRP', 'CFRP', 'CFRP->']
alphas = [0.5, 1., 0.5, 1., 0.5]
for i, ax in enumerate(axs.flatten()):
    ax.set_title(f'Hole {id_holes[i]}')
    for sl, color, label, alpha in zip(slices, colors, labels, alphas):
        ax.plot(
            x1[i, sl], x2[i, sl],
            color=color,
            label=label,
            alpha=alpha
        )

axs[0, 0].set_xlim(0, 13)
axs[0, 0].set_ylim(0, 13)
axs[1, 0].set_xlabel('Feature x1 (600 Hz)')
axs[1, 1].set_xlabel('Feature x1 (600 Hz)')
axs[0, 0].set_ylabel('Feature x2 (300 Hz)')
axs[1, 0].set_ylabel('Feature x2 (300 Hz)')
axs[0, 0].legend()

# tight layout with space for legend
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Feature_Space.png'), dpi=300)
plt.show()


# Plot stable region features
fig, axs = plt.subplots(figsize=(5, 5))
fig.suptitle(f'Tool {tool} - Clusters in feature space')

slices = [slice(int(2.4e4), int(3e4)), slice(int(3.4e4), int(4.4e4))]
colors = ['green', 'red']
labels = ['Alu', 'CFRP']

alphas = np.linspace(1, 0.4, 4)
for i in range(len(id_holes)):
    for sl, color, label in zip(slices, colors, labels):
        if i != 0:
            label = None
        axs.plot(
            x1[i, sl], x2[i, sl],
            color=color,
            label=label,
            alpha=alphas[i]
        )

axs.set_xlim(0, 14)
axs.set_ylim(0, 12)
axs.set_xlabel('Feature x1 (600 Hz)')
axs.set_ylabel('Feature x2 (300 Hz)')
axs.legend(loc='upper right')

# tight layout with space for legend
fig.tight_layout()
fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Feature_Clusters.png'), dpi=300)
plt.show()


#%%
# === Import Acc data ====
tool = 2
data_file = get_files('Acc', tool)
data_, dt = clean_data(data_file, ['Aceleracion_x', 'Aceleracion_y', 'Aceleracion_z'])
id_holes = np.arange(0, 152, 50)
data = data_[id_holes, 1, :] # Change the index for feature to analyze
dt_a = dt

# %%
factor = dt_f/dt_a

# Frequency spectrum - Acc X
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3 * factor), int(29e3 * factor)
id_holes = np.arange(0, 152, 50)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
    label=[f'Hole {h}' for h in id_holes],
)

axs[1].set_title('CFRP')
ni, nf = int(36e3 * factor), int(40e3 * factor)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 0.03)

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Acc_x_FFT.png'), dpi=300)
plt.show()



#%%
factor = dt_f/dt_a

# Frequency spectrum - Acc Y
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3 * factor), int(29e3 * factor)
id_holes = np.arange(0, 152, 50)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
    label=[f'Hole {h}' for h in id_holes],
)

axs[1].set_title('CFRP')
ni, nf = int(36e3 * factor), int(40e3 * factor)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 0.03)

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Acc_y_FFT.png'), dpi=300)
plt.show()



# Plot Aluminum peak at 750 Hz
fig, axs = plt.subplots(figsize=(5, 8))
ni, nf = int(25e3 * factor), int(29e3 * factor)
axs.plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
    label=[f'Hole {h}' for h in id_holes],
)
axs.set_xlim(0.74, 0.76)
axs.set_ylim(0, 0.011)
# Put only 4 ticks in x axis
axs.set_xticks(np.linspace(0.74, 0.76, 5))

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Acc_y_FFT_750Hz.png'), dpi=300)
plt.show()



#%%
factor = dt_f/dt_a

# Frequency spectrum - Acc Z
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3 * factor), int(29e3 * factor)
id_holes = np.arange(0, 152, 50)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
    label=[f'Hole {h}' for h in id_holes],
)

axs[1].set_title('CFRP')
ni, nf = int(36e3 * factor), int(40e3 * factor)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[:, ni:nf], axis=1)).T*dt_a,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 0.03)

fig.savefig(
    os.path.join(dir, f'Tool_{tool}_Acc_z_FFT.png'), dpi=300)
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



