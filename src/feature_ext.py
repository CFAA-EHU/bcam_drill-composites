# %%
# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
import scipy
from sklearn.preprocessing import StandardScaler
import cmdstanpy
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

# %%
