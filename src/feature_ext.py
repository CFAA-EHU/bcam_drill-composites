# %%
# ==== Import packages ====
import numpy as np
import scipy
import matplotlib.pyplot as plt

import helper as helper

# %%
# ==== Load data ====
data_file = helper.get_files('Kistler', 3)
features = ['Fz']
data, dt = helper.clean_data(data_file, features)
data = data[:, 0]

# %%
filt_pmts = [
    {'wp': 10, 'ws': 40, 'ftype': 'cheby1'},
    {'wp': [35, 45], 'ws': [30, 50], 'ftype': 'ellip'},
    {'wp': [136, 145], 'ws': [125, 149], 'ftype': 'ellip'},
    {'wp': [155, 165], 'ws': [151, 175], 'ftype': 'ellip'},
    {'wp': [290, 310], 'ws': [280, 320], 'ftype': 'ellip'},
    {'wp': [590, 610], 'ws': [580, 620], 'ftype': 'ellip'},
]
delays = [
    0,
    1310//(4*5), # 40 Hz
    344 // (5*4), # 145 Hz
    327 // (5*4), # 155 Hz
    168 // (5*4), # 300 Hz
    84 // (5*4), # 600 Hz
]
max_delay = max(delays)
n_h, n_ts = data.shape
ft_data = np.zeros((n_h, len(filt_pmts), n_ts - max_delay), dtype=float)
for i, pmt in enumerate(filt_pmts):
    system = scipy.signal.iirdesign(
        gpass=1,
        gstop=30,
        analog=False,
        output='sos',
        fs=1/dt,
        **pmt,
    )
    fdata = scipy.signal.sosfilt(system, data, axis=-1)
    if i > 0:
        fdata = fdata[..., max_delay:] + 1j*fdata[..., max_delay-delays[i]:-delays[i]]
    else:
        fdata = fdata[..., max_delay:]
    fdata = np.abs(fdata)
    ft_data[:, i, :] = fdata

# %%
fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

h = 100
axs.plot(ft_data[h, 0], label='0 Hz', color='b')
axst.plot(ft_data[h, 5], label=' Hz', color='r')
axs.set_ylabel('0 Hz', color='b')
axst.set_ylabel('40 Hz', color='r')
axs.legend()
axs.set_xlim(0, None)
plt.show()

# %%
# ==== Design filter: part I ====
wp = [218, 228]
ws = [206, 240]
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

axs.set_xlim(208, 238)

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
# === Plots ====
# Time series
plt.plot(
    data[0, 0],
    # label=['x', 'y', 'z'],
)
plt.legend()
plt.show()

# TODO: check FFT of more holes to see if pattern is preserved.
# TODO: explore FFT of other sensores, Fy, ... , acc.

# Frequency spectrum
id_holes = np.arange(2, 151, 30)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)
# ni, nf = int(24e3), int(30e3)
ni, nf = int(19e3), int(23e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
# ni, nf = int(34e3), int(42e3)
ni, nf = int(32e3), int(36e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')
# Log scale in y
# axs.set_yscale('log')
axs[0].legend()
axs[1].legend()
axs[1].set_xlim(0, None)
axs[1].set_ylim(0, None)
plt.show()

# %%