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
# ==== Extract features ====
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
    1310 // (5*4), # 40 Hz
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
# === Classify using SVN ===
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

nh, _, nt =ft_data.shape

n_ai, n_af = int(19e3), int(25e3)
n_ci, n_cf = int(30e3), int(36e3)

rng = np.random.default_rng(1234)
children = rng.spawn(3)
idx_t = children[0].choice(nh, size=30, replace=False)
# Pick 200 distinct time samples per selected tool in [n_ai, n_af).
idx_m = np.vstack([
    children[1].choice(np.arange(n_ai, n_af), size=200, replace=False)
    for _ in idx_t
])
xa = np.take_along_axis(ft_data[idx_t], idx_m[:, None, :], axis=2)

# Pick 200 distinct time samples per selected tool in [n_ci, n_cf).
idx_m = np.vstack([
    children[1].choice(np.arange(n_ci, n_cf), size=200, replace=False)
    for _ in idx_t
])
xc = np.take_along_axis(ft_data[idx_t], idx_m[:, None, :], axis=2)
del idx_m

# Reshape xa and xc to (n_samples, n_features)
n_samples = xa.shape[0] * xa.shape[2]
n_features = xa.shape[1]
xa = xa.transpose(0, 2, 1).reshape(n_samples, n_features)
xc = xc.transpose(0, 2, 1).reshape(n_samples, n_features)

# Merge xa and xc into a single dataset, and create labels
X = np.vstack([xa, xc])
y = np.hstack([np.zeros(xa.shape[0]), np.ones(xc.shape[0])])

sc = StandardScaler()
X = sc.fit_transform(X)

model = SVC(
    C=1.,
    kernel='linear'
)
model.fit(X, y)

# %%
# === 1d Plot of data ====
X_proj = X @ model.coef_.T
# Create an histogram of the projected data
plt.hist(X_proj[:xa.shape[0], 0], bins=30, alpha=0.5, label='Aluminum')
plt.hist(X_proj[xa.shape[0]:, 0], bins=30, alpha=0.5, label='CPRF')
plt.xlabel('SVM component')
plt.legend()
plt.show()

# %%
# === 2d Plot of data ====
coefs = model.coef_
basis = scipy.linalg.qr(coefs.T, mode='full')[0]
coefs = coefs[0]

# Project the data onto the space spanned by basis[:, 1:]
X_proj = X @ basis[:, 1:]

# Make a PCA of the projected data
from sklearn.decomposition import PCA
pca = PCA()
pca.fit(X_proj)

# Project data to main component and coefs
comp0 = pca.components_[0]
comp0 = basis[:, 1:] @ comp0
basis = np.concatenate(
    [coefs[:, None], comp0[:, None]], axis=1)
X_proj = X @ basis

fig, axs = plt.subplots(ncols=1)

axs.scatter(X_proj[:xa.shape[0], 0], X_proj[:xa.shape[0], 1], label='Aluminum', alpha=0.5)
axs.scatter(X_proj[xa.shape[0]:, 0], X_proj[xa.shape[0]:, 1], label='CPRF', alpha=0.5)
axs.set_xlabel('SVM component')
axs.set_ylabel('PCA component')
axs.legend()
plt.show()


# %%
# === Plot features ===
fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

h = 123
axs.plot(ft_data[h, 0], label='A Hz', color='b')
axst.plot(ft_data[h, 1], label='B Hz', color='r')
axs.set_ylabel('A Hz', color='b')
axst.set_ylabel('B Hz', color='r')
axs.legend()
axs.set_xlim(0, None)
plt.show()




# %%
# === Plots ====
# Time series
plt.plot(
    data[100],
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