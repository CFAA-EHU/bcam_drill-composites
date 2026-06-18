# %%
# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
import scipy
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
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
tools = [4, 5]
data_tools = {}
for tool in tools:
    data_file = helper.get_files('Kistler', tool)[:]
    features = ['Fz']
    data, dt = helper.clean_data(data_file, features)
    data_tools[tool] = data[:, 0]
del data

# %%
# ==== Extract features ====
filt_pmts = [
    {'wp': 10, 'ws': 40, 'ftype': 'cheby1'},
    {'wp': [35, 45], 'ws': [30, 50], 'ftype': 'ellip'},
    {'wp': [136, 145], 'ws': [125, 149], 'ftype': 'ellip'},
    {'wp': [155, 165], 'ws': [151, 175], 'ftype': 'ellip'},
    {'wp': [282, 302], 'ws': [272, 312], 'ftype': 'ellip'},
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

ft_data_tools = {}
for tool in tools:
    data = data_tools[tool]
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
    ft_data_tools[tool] = ft_data
del data, fdata, ft_data

# %%
# # Limit times for free drilling
# ni, nf = int(5e3), int(10e3)

# # Compute mean and covariance matrix of fdata, using all holes during free drilling
# X = ft_data[..., ni:nf]
# pca_free = PCA().fit(X.transpose(0, 2, 1).reshape(-1, X.shape[1]))

# %%
# === Prepare data ===
cuts_a = {
    4: (int(19e3), int(25e3)),
    5: (int(36e3), int(42e3)),
}
cuts_c = {
    4: (int(31e3), int(37e3)),
    5: (int(24e3), int(30e3)),
}
rng = np.random.default_rng(1234)
children = rng.spawn(2)

X_tools = {}
for i, tool in enumerate(tools):
    ft_data = ft_data_tools[tool]
    nh, _, nt = ft_data.shape
    idx_t = children[i].choice(nh, size=50, replace=False)
    # Pick distinct time samples per selected tool in [n_ai, n_af).
    ts_train = 500
    cut = cuts_a[tool]
    idx_m = np.vstack([
        children[i].choice(np.arange(cut[0], cut[1]), size=ts_train, replace=False)
        for _ in idx_t
    ])
    xa = np.take_along_axis(ft_data[idx_t], idx_m[:, None, :], axis=2)

    # Pick distinct time samples per selected tool in [n_ci, n_cf).
    cut = cuts_c[tool]
    idx_m = np.vstack([
        children[i].choice(np.arange(cut[0], cut[1]), size=ts_train, replace=False)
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
    X_tools[tool] = np.vstack([xa, xc])
    # Labels: 0 is aluminum, 1 is CPRF
    y = np.hstack(
        [np.zeros(xa.shape[0], dtype=int), np.ones(xc.shape[0], dtype=int)])

sc = StandardScaler()
X = np.vstack([X_tools[tool] for tool in tools])
sc.fit(X)
X_tools = {tool: sc.transform(X_tools[tool]) for tool in tools}
del X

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
    output_dir=os.path.join('src', 'stan_output'),
    chains=2,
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
    var_names=['theta', 'trans'],
    coords={'theta_dim_0': [0, 1, 2]},
    visuals={'divergence': True},
)
plt.show()

# %%
model = LinearSVC(
    C=1.,
    fit_intercept=True,
)
model.fit(X_tools[5], y)

# %%
coefs = model.coef_[0]
# Project X to coefs
X_proj = X_tools[5] @ coefs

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

tool = 5
h = np.array([1])
axs.plot(ft_data_tools[tool][h, 0].T, label='ft 0', color='b')
axst.plot(ft_data_tools[tool][h, 3].T, label='ft 1', color='r')
axs.set_ylabel('ft 0', color='b')
axst.set_ylabel('ft 1', color='r')
# axs.legend()
axs.set_xlim(0, None)
plt.show()

# %%
# === Plots ====
tool = 5
h = np.array([10])
# Time series
plt.plot(
    data_tools[tool][h].T,
    # label=['x', 'y', 'z'],
)
plt.legend()
plt.show()

# %%
# Frequency spectrum
tool = 5
id_holes = np.array([1])
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = cuts_a[tool]
axs[0].set_title('Aluminum')
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][id_holes, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)

axs[1].set_title('CPRF')
ni, nf = cuts_c[tool]
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][id_holes, ni:nf], axis=1)).T,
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