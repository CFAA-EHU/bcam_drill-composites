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

# %%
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
# Get data for different time sections
threshold = 1.

windows_ms = [
    (0, 50),
    (50, 120),
    (120, 160),
    (160, 220)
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
# Train models for each time segment with same non-informative prior
tools_train = [2, 3, 5]

fmodel = Path("src/logit.stan")
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

models = {}
scalers = {}

for window in windows_ms:

    X = np.vstack([X_tools[tool][window] for tool in tools_train])
    y = np.concatenate([np.full(X_tools[tool][window].shape[0], y_tools[tool], dtype=int) for tool in tools_train])

    sc = StandardScaler()
    X = sc.fit_transform(X)

    data = {
        "N": X.shape[0],
        "K": X.shape[1],
        "X": X,
        "y": y,
    }

    mode_fit = stan_model.optimize(
        data=data,
        jacobian=True,
        algorithm="bfgs",
    )

    fit_model = stan_model.laplace_sample(
        data=data,
        mode=mode_fit,
        draws=200,
        jacobian=True,
    )

    models[window] = fit_model
    scalers[window] = sc

    print(
        f"Window {window}: "
        f"N={X.shape[0]}, "
        f"K={X.shape[1]}"
    )

#%%
n_windows = len(windows_ms)
n_features = models[windows_ms[0]].stan_variable("beta").shape[1]

fig, axs = plt.subplots(
    n_windows,
    n_features,
    figsize=(3*n_features, 2.8*n_windows),
    squeeze=False
)

for r, window in enumerate(windows_ms):

    beta = models[window].stan_variable("beta")

    for c in range(n_features):

        ax = axs[r, c]

        ax.hist(beta[:, c], bins=30, density=True, alpha=0.7)
        ax.axvline(beta[:, c].mean(), color='r', ls='--')

        if r == 0:
            ax.set_title(f"$\\beta_{c}$")

        if c == 0:
            ax.set_ylabel(f"{window}")

plt.tight_layout()
plt.show()



# %%
# Means
beta_mean = {}

for window in windows_ms:
    beta = models[window].stan_variable("beta")
    beta_mean[window] = beta.mean(axis=0)


bias_mean = {}

for window in windows_ms:
    bias = models[window].stan_variable("bias")
    bias_mean[window] = bias.mean(axis=0)




# %%
from scipy.special import expit

test_tool = np.setdiff1d(tools, tools_train)[0]
hole = 12

features = features_tools[test_tool][hole]
cut_signal = np.diff(features[0])**2 / dt
cut = np.argmax(cut_signal > threshold)


n_samples = features.shape[1]
prob = np.zeros(n_samples)

segments = []
first_window = windows_ms[0]

segments.append((
    0,
    cut + int(first_window[1] / (1000 * dt)),
    first_window
))

# Ventanas intermedias
for i in range(1, len(windows_ms)):

    prev_window = windows_ms[i - 1]
    current_window = windows_ms[i]

    start = cut + int(prev_window[1] / (1000 * dt))
    end = cut + int(current_window[1] / (1000 * dt))

    segments.append((
        start,
        end,
        current_window
    ))

# Extender la última ventana hasta el final de la señal
segments[-1] = (
    segments[-1][0],
    n_samples,
    windows_ms[-1]
)

for start, end, window in segments:

    start = max(0, start)
    end = min(n_samples, end)

    if end <= start:
        continue

    X = features[:, start:end].T

    X = scalers[window].transform(X)

    prob[start:end] = expit(
        X @ beta_mean[window]
        + bias_mean[window]
    )


time = np.arange(n_samples) * dt * 1000

# Plot
fig, ax1 = plt.subplots(figsize=(14, 5))

ax1.plot(
    time,
    prob,
    color='red',
    lw=2,
    label='Predicted probability'
)

ax1.set_ylabel('Probability')
ax1.set_xlabel('Time [ms]')
ax1.set_ylim(0, 1.05)

# Señal original
ax2 = ax1.twinx()

ax2.plot(
    time,
    features[0],
    color='steelblue',
    alpha=0.5,
    label='Feature 0'
)

ax2.set_ylabel('Feature 0')

# Inicio del mecanizado
ax1.axvline(
    cut * dt * 1000,
    ls='--',
    c='black',
    lw=1.5,
    label='Cut start'
)

# Límites de ventanas
for start_ms, _ in windows_ms[1:]:

    xpos = cut + int(start_ms / (1000 * dt))

    ax1.axvline(
        xpos * dt * 1000,
        ls=':',
        c='gray'
    )

plt.title(
    f"Tool {test_tool} - Hole {hole}"
)

plt.tight_layout()
plt.show()

# %%

# Tiempo relativo al inicio del mecanizado
time_rel = time - cut * dt * 1000

# Zoom desde 0 hasta 220 ms
mask = (time_rel >= 0) & (time_rel <= 220)

fig, ax1 = plt.subplots(figsize=(12,5))

# Probabilidad
ax1.plot(time_rel[mask], prob[mask], lw=2, color='C0')
ax1.set_xlabel("Tiempo desde inicio del mecanizado (ms)")
ax1.set_ylabel("Probabilidad")
ax1.set_ylim(-0.05, 1.05)
ax1.grid(alpha=0.3)

# Señal Fz
ax2 = ax1.twinx()
ax2.plot(time_rel[mask], features[0][mask], '--', color='C1', alpha=0.7)
ax2.set_ylabel("Feature 0")

# Límites entre ventanas (automático)
for start_ms, _ in windows_ms[1:]:
    ax1.axvline(
        start_ms,
        color='k',
        ls=':',
        alpha=0.5
    )


plt.tight_layout()
plt.show()

# %%
# Histogram plots per window
fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)

axs = axs.ravel()

for ax, window in zip(axs, windows_ms):

    # Datos de entrenamiento de esa ventana
    X = np.vstack([X_tools[tool][window] for tool in tools_train])
    y = np.concatenate([
        np.full(X_tools[tool][window].shape[0], y_tools[tool], dtype=int)
        for tool in tools_train
    ])

    # Escalado
    X = scalers[window].transform(X)

    # MAP
    beta = models[window].stan_variable("beta").mean(axis=0)
    bias = models[window].stan_variable("bias").mean()

    # Proyección
    X_proj = X @ beta + bias

    # Histogramas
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

    ax.set_title(f"{window[0]}-{window[1]} ms")
    ax.axvline(0, color="k", ls="--", alpha=0.5)

axs[0].legend()

fig.supxlabel(r"$\beta^\top x + b$")
fig.supylabel("Density")

plt.tight_layout()
plt.show()

# %%

# ==== New model with recursive priors====

tools_train = [2, 3, 5]
threshold = 1.

windows_ms = [
    (0, 50),
    (50, 120),
    (120, 160),
    (160, 220)
]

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
# Posterior plot for betas from Laplace approximation
beta = np.stack([
    fit.stan_variable("beta")
    for fit in models.values()
])

n_windows, n_draws, n_features = beta.shape

# Plot
fig, axs = plt.subplots(
    n_windows,
    n_features,
    figsize=(3 * n_features, 2.8 * n_windows),
    squeeze=False,
    sharex=False,
)

for r, window in enumerate(windows_ms):

    for c in range(n_features):

        ax = axs[r, c]

        # Draws for beta_c in current window
        beta_wc = beta[r, :, c]

        mean = np.mean(beta_wc)

        q_low, q_high = np.quantile(
            beta_wc,
            [0.025, 0.975]
        )

        ax.hist(
            beta_wc,
            bins=30,
            density=True,
            alpha=0.7
        )

        ax.axvline(
            mean,
            color="r",
            linestyle="--",
            label="Mean"
        )

        ax.axvline(
            q_low,
            color="k",
            linestyle=":"
        )

        ax.axvline(
            q_high,
            color="k",
            linestyle=":"
        )

        if r == 0:
            ax.set_title(
                rf"$\beta_{{{c}}}$"
            )

        if c == 0:
            ax.set_ylabel(
                f"Window {window}"
            )

        if r == n_windows - 1:
            ax.set_xlabel("Coefficient value")

plt.tight_layout()
plt.show()


# %%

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
