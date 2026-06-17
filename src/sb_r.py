#%%
import os

import scipy
import pywt

import helper as helpers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#%%
# Load data & current segmentation
files = []

for i in range(2,6):
    file = helpers.get_files(sensor= 'Kistler', tool = i)
    files.append(file)

data_, dt = helpers.clean_data(files[2], features= ['Fz'])


# %%

# Single hole:
t = np.arange(data_.shape[2]) * dt
plt.figure() 
plt.plot(t, data_[0, 0, :])
plt.show()

#%%
# Multihole
h = np.arange(1, 170, 25) - 1
t = np.arange(data_.shape[2]) * dt

plt.figure()
for i in h:
    plt.plot(t, data_[i, 0, :])

plt.show()


#%%
w = pywt.Wavelet('db2')
hole = 0

fz = data_[hole, 0 , : ]
t = np.arange(data_.shape[2]) * dt

x = pywt.downcoef('a', fz, w, level = 9)
t_x = np.linspace(t[0], t[-1], len(x))

dx = np.diff(x)
t_dx = t_x[1:]

dx_norm = dx / (np.std(dx))

fig, axs = plt.subplots(2, 1, sharex = False)

axs[0].plot(t, fz, linewidth = 0.8)
axs[1].plot(t_dx, dx_norm, linewidth = 0.8)
axs[1].axhline(0, color = 'k', linewidth = 0.8)
plt.show()





# %%
# Wavelenght Function

def find_edges(data, hole, level, distance, dt, w):

    fz = data[hole, 0]

    # Wavelet smoothing
    x = pywt.downcoef('a', fz, w, level=level)

    rat_dt = len(fz) / len(x)

    dx = np.diff(x)
    dx = dx / np.std(dx)

    # Edges - Ascending

    height = 1

    peaks_pos, _ = scipy.signal.find_peaks(
        dx,
        height = height,
        distance = distance
    )

    # Edges - Descending
    peaks_neg, _ = scipy.signal.find_peaks(
        -dx,
        height = height,
        distance = distance
    )

    # Get time stamps
    edges = np.sort(np.concatenate([peaks_pos, peaks_neg]))

    edge_times = edges * rat_dt * dt

    centers = []
    if len(edge_times) == 3:
        centers.append((edge_times[0] + edge_times[1]) * 0.5)
        centers.append((edge_times[1] + edge_times[2]) * 0.5)
    elif len(edge_times) == 4:
        centers.append((edge_times[0] + edge_times[1]) * 0.5)
        centers.append((edge_times[2] + edge_times[3]) * 0.5)

    return centers


# %%
# Get Plateaus midpoints

w = pywt.Wavelet('db2')
level = 9
fz = data_[1]
hole = 144

edge_times = find_edges(
    data_,
    w = w,
    hole=hole,
    level=9,
    distance=20,
    dt=dt
)

delta = 0.3
 

plt.figure()
plt.plot(t, data_[hole, 0])

for c in edge_times:
    plt.axvline(c, color='red', ls='--')          
    plt.axvline(c - delta, color='orange', ls=':') 
    plt.axvline(c + delta, color='orange', ls=':')  

plt.show()

# %%

#Get al centers for all tools and holes

centers = []
files = []

for t in np.arange(2,6):
    file_ = helpers.get_files('Kistler', t )
    files.append(file_)


    df = []
    for i in np.arange(0, len(files)):
        df_, dt = helpers.clean_data(files[i], features= ['Fz'])
        df.append(df_)
    

data_all = np.concatenate(df, axis= 0)