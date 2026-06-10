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
# ===== Frequency: 600 Hz =====
wp = [590, 610]
ws = [580, 620]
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
delay = 84 // (5*4)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 120
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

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

hole = 10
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

hole = 10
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

hole = 100
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%
# ===== Frequency: 300 Hz =====
wp = [290, 310]
ws = [280, 320]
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
delay = 168 // (5*4)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 2
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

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