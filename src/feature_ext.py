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

import helper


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
entry_material = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
tools = np.array([2, 3, 4, 5])
data_tools = {}
for tool in tools:
    data_file = helper.get_files('Kistler', tool)[0]
    features = ['Fz']
    data, dt = helper.clean_data(data_file, features)
    data = data[:, 0]
    data = data - np.mean(data[..., :5000], axis=-1, keepdims=True)
    data_tools[tool] = data
# del data

# %%
# ==== Extract features ====
features_tools = helper.get_features(
    {k: data_tools[k] for k in tools},
    dt
)
X_tools, y_tools = helper.get_stable_features(
    features_tools,
    frac_holes=1.,
    frac_times=0.2,
    seed=1234,
)

# %%
# === Detect change ====
tool = 5
fdata = features_tools[tool][:, 0, :]

fig, axs = plt.subplots()
axst = axs.twinx()

h = np.array([132])
axs.plot(fdata[h].T, label='smooth', color='b')
axst.plot((np.diff(fdata[h], n=1, axis=-1).T/dt)**2, label='diff', color='r')
axs.set_ylabel('smooth', color='b')
axst.set_ylabel('diff', color='r')

# Draw a horizontal line at twin y-axis at 0.5e6.
axst.axhline(2e5, color='m', linestyle='--')

plt.show()

# %%
# # Limit times for free drilling
# ni, nf = int(5e3), int(10e3)

# # Compute mean and covariance matrix of fdata, using all holes during free drilling
# X = ft_data[..., ni:nf]
# pca_free = PCA().fit(X.transpose(0, 2, 1).reshape(-1, X.shape[1]))

# %%
tools_train = [2, 3, 5]
X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
sc = StandardScaler()
X = sc.fit_transform(X)

data = {
    'N': X.shape[0],
    'K': X.shape[1],
    'X': X,
    'y': y,
}

fmodel = os.path.join('src', 'logit.stan')
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

mode_fit = stan_model.optimize(
    data=data,
    jacobian=True,
)
fit_model = stan_model.laplace_sample(
    data=data,
    mode=mode_fit,
    draws=100,
    jacobian=True,
)

# %%
# === Plot mode model ===
beta = mode_fit.stan_variable('beta')
bias = mode_fit.stan_variable('bias')

X_proj = beta@X.T + bias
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
# === Plot draws model ===
draws = fit_model.draws_xr().drop_vars('trans')
beta = draws['beta'].to_numpy()
bias = draws['bias'].to_numpy()
del draws

test_tool = np.setdiff1d(tools, tools_train)[0]
X_test = sc.transform(X_tools[test_tool])
sigmoid = scipy.special.expit
X_proj = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1,
)

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

# Plot histogram of projections for each class
axs.hist(X_proj, bins=30, label='Aluminum')

axs.legend()
axs.set_xlabel('Projection onto SVM coefficients')
plt.show()

# %%
# === Detect material online ===
draws = fit_model.draws_xr().drop_vars('trans')
beta = draws['beta'].to_numpy()
bias = draws['bias'].to_numpy()
del draws

test_tool = np.setdiff1d(tools, tools_train)[0]
fdata = features_tools[test_tool]

fc = (np.diff(fdata[:, 0, :], n=1, axis=-1)/dt)**2
delta = 1e5

# Find first index where fc > delta
id_change = np.argmax(fc > delta, axis=-1)
delay = 1100
X_test = np.take_along_axis(fdata, id_change[:, None, None] + delay, axis=-1)[..., 0]
X_test = sc.transform(X_test)
y_pred = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1
)

fig, axs = plt.subplots(ncols=1)
axs.hist(y_pred, bins=30, label=entry_material[test_tool])
axs.legend()

plt.show()



# ==== OTHER STUFF ====
# %%
stan_model.sample(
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
    var_names=['beta', 'trans'],
    coords={'beta_dim_0': [3, 4, 5]},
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
plt.hist(
    X_proj[y == 0], bins=30,
    label='Aluminum', alpha=0.5)
plt.hist(
    X_proj[y == 1], bins=30,
    label='CPRF', alpha=0.5)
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
h = np.array([103])
axs.plot(ft_data_tools[tool][h, 0].T, label='ft 0', color='b')
axst.plot(ft_data_tools[tool][h, 2].T, label='ft 1', color='r')
axs.set_ylabel('ft 0', color='b')
axst.set_ylabel('ft 1', color='r')
# axs.legend()
axs.set_xlim(0, None)
plt.show()

# %%
# === Plots ====
tool = 2
h = np.arange(0, 150, 30)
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

ni, nf = helper.cuts_[(tool, 'a')]
axs[0].set_title('Aluminum')
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][id_holes, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)

axs[1].set_title('CPRF')
ni, nf = helper.cuts_[(tool, 'c')]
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