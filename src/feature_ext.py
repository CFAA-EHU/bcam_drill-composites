# %%
# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
import scipy
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import cmdstanpy
import arviz as az
import matplotlib
import matplotlib.pyplot as plt

import helper as helper


matplotlib.use("TkAgg")
def _configure_cmdstan_from_env() -> None:
    """Ensure cmdstanpy can find CmdStan installed inside the active env."""
    if os.environ.get('CMDSTAN'):
        return

    cmdstan_candidate = Path(sys.executable).resolve().parent / 'cmdstan'
    if cmdstan_candidate.exists():
        cmdstanpy.set_cmdstan_path(str(cmdstan_candidate))


_configure_cmdstan_from_env()

# %%
# ==== Load data ====
data_file = helper.get_files('Kistler', 4)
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
    fdata = scipy.signal.sosfilt(
        system, data, axis=-1)
    if i > 0:
        fdata = fdata[..., max_delay:] + 1j*fdata[..., max_delay-delays[i]:-delays[i]]
    else:
        fdata = fdata[..., max_delay:]
    fdata = np.abs(fdata)
    ft_data[:, i, :] = fdata

# %%
# Limit times for free drilling
ni, nf = int(5e3), int(10e3)

# Compute mean and covariance matrix of fdata, using all holes during free drilling
X = ft_data[..., ni:nf]
pca_free = PCA().fit(X.transpose(0, 2, 1).reshape(-1, X.shape[1]))

# %%
# === Classify using SVN ===
from sklearn.svm import LinearSVC

nh, _, nt =ft_data.shape

n_ai, n_af = int(19e3), int(25e3)
n_ci, n_cf = int(31e3), int(37e3)

rng = np.random.default_rng(1234)
children = rng.spawn(3)
idx_t = children[0].choice(nh, size=50, replace=False)
# Pick distinct time samples per selected tool in [n_ai, n_af).
ts_train = 500
idx_m = np.vstack([
    children[1].choice(np.arange(n_ai, n_af), size=ts_train, replace=False)
    for _ in idx_t
])
xa = np.take_along_axis(ft_data[idx_t], idx_m[:, None, :], axis=2)

# Pick distinct time samples per selected tool in [n_ci, n_cf).
idx_m = np.vstack([
    children[1].choice(np.arange(n_ci, n_cf), size=ts_train, replace=False)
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
# Labels: 0 is aluminum, 1 is CPRF
y = np.hstack(
    [np.zeros(xa.shape[0], dtype=int), np.ones(xc.shape[0], dtype=int)])

sc = StandardScaler()
X = sc.fit_transform(X)

# %%
data = {
    'N': X.shape[0],
    'K': X.shape[1],
    'X': X,
    'y': y,
}

fmodel = os.path.join('src', 'logit.stan')
model = cmdstanpy.CmdStanModel(stan_file=fmodel)
model.sample(
    data=data,
    iter_warmup=1000,
    iter_sampling=1000,
    output_dir=os.path.join('src', 'stan_output')
)

# %%
# Get list of samples in the output directory
output_dir = os.path.join('src', 'stan_output')
model = cmdstanpy.from_csv(output_dir)

# Load the samples into an ArviZ DataTree
idata = az.from_cmdstanpy(model)

# %%
beta = az.extract(idata, var_names=['beta', 'bias'], num_samples=100)
beta_ = beta['beta'].to_numpy()
bias_ = beta['bias'].to_numpy()
del beta

X_proj = np.mean(X@beta_ + bias_, axis=1)
sigmoid = scipy.special.expit
fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

# Plot histogram of projections for each class
axs.hist(X_proj[y == 0], bins=30, label='Aluminum')
axs.hist(X_proj[y == 1], bins=30, label='CPRF')

axs.legend()
axs.set_xlabel('Projection onto SVM coefficients')
plt.show()

# %%
az.plot_pair(
    idata,
    var_names=['theta_', 'r'],
    coords={'theta__dim_0': [0, 1, 2]},
    visuals={'divergence': True},
)
plt.show()

# %%
model = LinearSVC(
    C=1.,
    fit_intercept=True,
)
model.fit(X, y)

# %%
coefs = model.coef_[0]
# Project X to coefs
X_proj = X @ coefs

# Plot histogram of projections for each class
plt.hist(X_proj[y == 0], bins=30, label='Aluminum')
plt.hist(X_proj[y == 1], bins=30, label='CPRF')
plt.legend()
plt.xlabel('Projection onto SVM coefficients')
plt.show()

# %%
# === Plot projection in time ===
# Project ft_data to coefs
nh, nf, nt = ft_data.shape
ft_data_ = sc.transform(ft_data.transpose(0, 2, 1).reshape(-1, nf))
ft_data_ = ft_data_.reshape(nh, nt, nf).transpose(0, 2, 1)
ft_data_proj = np.einsum('ijk,j->ik', ft_data_, coefs)

h = 114
plt.plot(ft_data_proj[h].T, label='svc')
plt.plot((3e1)*np.diff(ft_data[h, 0], n=1)**2+0.12, label='mean')
plt.xlabel('Time samples')
plt.ylabel('Projection onto SVM coefficients')
plt.legend()
plt.show()

# %%
# === Plot features ===
fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

h = 54
axs.plot(ft_data[0, 0], label='A Hz', color='b')
axst.plot(ft_data[40, 0], label='B Hz', color='r')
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
# Plot inverse gamma distribution
x = np.linspace(0, 2, 500)
y = scipy.stats.invgamma.pdf(x, a=1.5, scale=0.5)
plt.plot(x, y)
plt.show()

# %%