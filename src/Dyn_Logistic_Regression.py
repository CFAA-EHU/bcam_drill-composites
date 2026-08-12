#%%
# ==== Import packages ====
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
    import os
    if os.environ.get('CMDSTAN'):
        return

    cmdstan_candidate = Path(sys.executable).resolve().parent / 'cmdstan'
    if cmdstan_candidate.exists():
        cmdstanpy.set_cmdstan_path(str(cmdstan_candidate))


_configure_cmdstan_from_env()

#%%
# ==== Load data ====
entry_material = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
tools = np.array([2, 3, 4, 5])
data_tools = {}
for tool in tools:
    data_file = helper.get_files('Kistler', tool)
    features = ['Fz']
    data, dt = helper.clean_data(data_file, features)
    data = data[:, 0]
    data = data - np.mean(data[..., :5000], axis=-1, keepdims=True)
    data_tools[tool] = data
del data

# ==== Extract features ====
features_tools = helper.get_features(
    {k: data_tools[k] for k in tools},
    dt
)

#%%
# ==== Select time windows ====
tool = 5
fdata = features_tools[tool][:, 0, :]
h = np.array([14])

time = np.arange(fdata.shape[-1]) * dt * 1000  # ms
diff = (np.diff(fdata[h], axis=-1) / dt)**2
time_diff = time[:-1]

fig, axs = plt.subplots(figsize=(12, 5))
axst = axs.twinx()

# Feature
axs.plot(
    time,
    fdata[h].T,
    label="smooth",
    color="b"
)

# Derivative
axst.plot(
    time_diff,
    diff.T,
    label="diff",
    color="r"
)

axs.set_xlabel("Time [ms]")
axs.set_ylabel("Smooth", color="b")
axst.set_ylabel(r"$(dX/dt)^2$", color="r")
axs.set_xlim(2000, 2450)

# Umbral
threshold = 1e5

# Índices donde supera el umbral
idx = np.flatnonzero(diff[0] > threshold)

if len(idx) > 0:
    cut_idx = idx[0]
    cut_time = time_diff[cut_idx]

    axst.axvline(
        cut_time,
        color="m",
        linestyle="--",
        label=f"Threshold crossing = {cut_time:.1f} ms"
    )

axs.grid(alpha=0.2)
plt.tight_layout()
plt.show()

#%% 

# === Plot windows for different holes ===
tool = 5
holes = [0, 40, 80, 100, 140, 151]

windows_ms = [(0, 20), (20, 60), (60, 130), (130, 240)]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]
threshold = 1e5

fig, axs = plt.subplots(6, 1, figsize=(13, 15))

for ax, hole in zip(axs, holes):

    signal = features_tools[tool][hole, 0, :]
    time = np.arange(len(signal)) * dt * 1000

    deriv = (np.diff(signal) / dt) ** 2
    t_deriv = time[:-1]

    # Primer cruce del umbral
    idx = np.flatnonzero(deriv > threshold)
    if len(idx) == 0:
        continue

    cut = t_deriv[idx[0]]

    ax2 = ax.twinx()

    ax.plot(time, signal, color="b")
    ax2.plot(t_deriv, deriv, color="r", alpha=.6)

    # Inicio del cambio
    ax.axvline(cut, color="k", ls="--", lw=1.5)

    # Ventanas
    for i, (start, end) in enumerate(windows_ms):

        x0 = cut + start
        x1 = cut + end

        # Área sombreada
        ax.axvspan(
            x0, x1,
            color=colors[i],
            alpha=0.15
        )

        # Límites
        ax.axvline(x0, color=colors[i], ls=":", lw=1)
        ax.axvline(x1, color=colors[i], ls=":", lw=1)

        # Etiqueta
        ax.text(
            (x0 + x1) / 2,
            .93,
            f"W{i}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            color=colors[i]
        )

    ax.set_xlim(cut - 30, cut + 320)
    ax.set_ylabel(f"Hole {hole}")
    ax.grid(alpha=.2)

axs[-1].set_xlabel("Time [ms]")
plt.tight_layout()
plt.show()

#%%
# == Get data per window ====
threshold = 1.

windows_ms = [
    (0, 20),
    (20, 60),
    (60, 130),
    (130, 240)
]

X_tools, y_tools = {}, {}

for tool, features in features_tools.items():

    # Detect start drilling
    cut = np.diff(features[:, 0, :], n=1, axis=-1)**2 / dt
    cut = np.argmax(cut > threshold, axis=-1)

    n_holes = features.shape[0]
    n_features = features.shape[1]

    X_windows = {}

    for start_ms, end_ms in windows_ms:

        start_samples = int(start_ms / (1000 * dt))
        end_samples   = int(end_ms   / (1000 * dt))

        sample_idx = (
            cut[:, None]
            + np.arange(start_samples, end_samples)[None, :]
        )

        n_window_samples = end_samples - start_samples

        sample_idx = np.broadcast_to(
            sample_idx[:, None, :],
            (n_holes, n_features, n_window_samples)
        )

        x = np.take_along_axis(
            features,
            sample_idx,
            axis=-1
        )

        # (holes, features, time) -> (holes, time, features)
        x = np.transpose(x, (0, 2, 1))

        # (holes*time, features)
        x = x.reshape(-1, n_features)

        X_windows[(start_ms, end_ms)] = x

    if entry_material[tool] == 'a':
        y = 0
    else:
        y = 1

    X_tools[tool] = X_windows
    y_tools[tool] = y

# %%
# ==== Bayesian Logistic Model with recursive priors====

tools_train = [2, 3, 5]
threshold = 1.


# Data per window
X_windows = []
y_windows = []

for window in windows_ms:

    X_window = np.vstack([
        X_tools[tool][window]
        for tool in tools_train
    ])

    y_window = np.concatenate([
        np.full(
            X_tools[tool][window].shape[0],
            y_tools[tool],
            dtype=int
        )
        for tool in tools_train
    ])

    X_windows.append(X_window)
    y_windows.append(y_window)


# Scaling

scaler = StandardScaler()

X_all = np.vstack(X_windows)

scaler.fit(X_all)

X_windows = [
    scaler.transform(X_window)
    for X_window in X_windows
]

K = X_windows[0].shape[1]

beta_mu = np.full(K, 0)
beta_sigma = np.full(K, 50)


#%%
# === Stratified Sampling ====
def stratified_sample_windows(
    X_windows,
    y_windows,
    percentage,
    random_state=123,
):

    if not 0 < percentage <= 1:
        raise ValueError(
            "percentage debe estar entre 0 y 1"
        )

    rng = np.random.default_rng(random_state)

    X_sampled = []
    y_sampled = []

    for X, y in zip(X_windows, y_windows):

        indices_selected = []

        # Muestrear cada clase por separado
        for cls in np.unique(y):

            indices_cls = np.flatnonzero(y == cls)

            n_cls = len(indices_cls)

            n_sample = max(
                1,
                int(np.round(n_cls * percentage))
            )

            selected = rng.choice(
                indices_cls,
                size=n_sample,
                replace=False
            )

            indices_selected.extend(selected)

        # Mezclar las clases
        indices_selected = np.array(
            indices_selected,
            dtype=int
        )

        rng.shuffle(indices_selected)

        X_sampled.append(
            X[indices_selected]
        )

        y_sampled.append(
            y[indices_selected]
        )

    return X_sampled, y_sampled


# Sample 10%

sample_percentage = 0.1

X_windows_sampled, y_windows_sampled = (
    stratified_sample_windows(
        X_windows,
        y_windows,
        percentage=sample_percentage,
        random_state=123
    )
)

X_windows = X_windows_sampled
y_windows = y_windows_sampled

# %%

fmodel = Path("src/logit_dyn.stan")
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

models = {}

inflation = 1

for w_idx, (X_window, y_window) in enumerate(
    zip(X_windows, y_windows)
):

    data = {
        "N": X_window.shape[0],
        "K": X_window.shape[1],
        "X": X_window,
        "y": y_window,
        "beta_mu": beta_mu,
        "beta_sigma": beta_sigma,
    }

    print(f"Fitting window {w_idx + 1}/{len(X_windows)}")

    #mode_fit = stan_model.optimize(
    #data=data,
    #jacobian=True)
#
    #fit_model = stan_model.laplace_sample(
    #    data=data,
    #    mode=mode_fit,
    #    draws=500,
    #    jacobian=True,
    #)

    fit_model = stan_model.sample(
        data=data,
        chains=2,
        iter_warmup=200,
        iter_sampling=500,
    )

    models[w_idx] = fit_model

 
    # Posterior -> prior next window
  

    beta_draws = fit_model.stan_variable("beta")
    beta_mu = beta_draws.mean(axis=0)
    beta_sd = beta_draws.std(
        axis=0,
        ddof=1
    )

    beta_sigma = inflation * beta_sd

#%%
# Histogram plots per window
tool = np.setdiff1d(tools, tools_train)[0]

fig, axs = plt.subplots(
    2,
    2,
    figsize=(10, 8),
    sharex=True,
    sharey=True
)

axs = axs.ravel()

for r, (ax, window) in enumerate(zip(axs, windows_ms)):

    # Posterior draws for this window

    fit = models[r]

    beta_draws = fit.stan_variable("beta")
    bias_draws = fit.stan_variable("bias")

    # Posterior mean
    beta = beta_draws.mean(axis=0)
    bias = bias_draws.mean()

  
    # Training data for this window
    X = np.vstack([
        X_tools[tool][window]
        for tool in tools_train
    ])

    y = np.concatenate([
        np.full(
            X_tools[tool][window].shape[0],
            y_tools[tool],
            dtype=int
        )
        for tool in tools_train
    ])

    # Same scaler used during model fitting
    X = scaler.transform(X)

    # Projection
   

    X_proj = X @ beta + bias

    # Histograms
    ax.hist(
        X_proj[y == 0],
        bins=40,
        density=True,
        alpha=0.7,
        label="Aluminium"
    )

    ax.hist(
        X_proj[y == 1],
        bins=40,
        density=True,
        alpha=0.7,
        label="CFRP"
    )

    ax.set_title(
        f"{window[0]}-{window[1]} ms"
    )

# Legend
axs[0].legend()

fig.supxlabel("Projection")
fig.supylabel("Density")

plt.tight_layout()
plt.show()

# %%
# Probability for test tool and hole on time
from scipy.special import expit

# Test tool and hole
test_tool = np.setdiff1d(tools, tools_train)[0]
hole = 140
features = features_tools[test_tool][hole]
n_samples = features.shape[1]

# Detect start of cutting/change
cut_signal = np.diff(features[0])**2 / dt
cut = np.argmax(cut_signal > threshold)

# Define temporal segments
segments = []

# First window
first_window = windows_ms[0]

segments.append(
    (
        0,
        cut + int(first_window[1] / (1000 * dt)),
        0,
        first_window
    )
)

# Intermediate windows
for i in range(1, len(windows_ms)):

    prev_window = windows_ms[i - 1]
    current_window = windows_ms[i]

    start = cut + int(
        prev_window[1] / (1000 * dt)
    )

    end = cut + int(
        current_window[1] / (1000 * dt)
    )

    segments.append(
        (
            start,
            end,
            i,
            current_window
        )
    )

# Extend last window to end of signal
segments[-1] = (
    segments[-1][0],
    n_samples,
    segments[-1][2],
    segments[-1][3]
)

# Probability array
prob = np.full(n_samples, np.nan)

# Apply corresponding posterior to each window
for start, end, window_idx, window in segments:

    start = max(0, start)
    end = min(n_samples, end)

    if end <= start:
        continue

    X = features[:, start:end].T
    X = scaler.transform(X)

    fit = models[window_idx]

    beta_draws = fit.stan_variable("beta")
    bias_draws = fit.stan_variable("bias")

    beta = beta_draws.mean(axis=0)
    bias = bias_draws.mean()

    # Logistic probability

    eta = X @ beta + bias
    prob[start:end] = expit(eta)

# Time
time = np.arange(n_samples) * dt * 1000

# Plot
fig, ax1 = plt.subplots(figsize=(14, 5))

# Predicted probability
ax1.plot(
    time,
    prob,
    color="red",
    lw=2,
    label="Predicted probability"
)

ax1.set_ylabel("Probability")
ax1.set_xlabel("Time [ms]")
ax1.set_ylim(0, 1.05)

# Feature

ax2 = ax1.twinx()

ax2.plot(
    time,
    features[0],
    color="steelblue",
    alpha=0.5,
    label="Feature 0"
)

ax2.set_ylabel("Feature 0")

# Change detection

cut_time = cut * dt * 1000

ax1.axvline(
    cut_time,
    ls="--",
    c="black",
    lw=1.5,
    label="Cut start"
)

# Window boundaries
for start_ms, _ in windows_ms[1:]:

    xpos = cut + int(
        start_ms / (1000 * dt)
    )

    ax1.axvline(
        xpos * dt * 1000,
        ls=":",
        c="gray"
    )
# Title
ax1.set_title(
    f"Tool {test_tool} - Hole {hole}"
)

plt.tight_layout()
plt.show()
# %%
