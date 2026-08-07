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
# %%

# Get data for different time sections

threshold = 1.

windows_ms = [
    (0, 15),
    (15, 120),
    (120, 187),
    (187, 210)
]
X_tools, y_tools = {}, {}

for tool, features in features_tools.items():

    # Detectar inicio del corte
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
hole = 83

features = features_tools[test_tool][hole]

# Inicio del mecanizado
cut = np.diff(features[0])**2 / dt
cut = np.argmax(cut > threshold)

n_samples = features.shape[1]
prob = np.zeros(n_samples)

# Límites de cada ventana en muestras
limits = [
    cut + int(15/(1000*dt)),
    cut + int(120/(1000*dt)),
    cut + int(187/(1000*dt)),
    cut + int(210/(1000*dt)),
]

# Índices de toda la señal
segments = [
    (0, limits[0], (0,15)),
    (limits[0], limits[1], (15,120)),
    (limits[1], limits[2], (120,187)),
    (limits[2], n_samples, (187,210)),
]

for start, end, window in segments:

    X = features[:, start:end].T
    X = scalers[window].transform(X)

    prob[start:end] = expit(
        X @ beta_mean[window] + bias_mean[window]
    )

time = np.arange(n_samples) * dt * 1000

# === Plot ====
fig, ax1 = plt.subplots(figsize=(12,4))

ax1.plot(time, prob, lw=2, color = 'red')
ax1.set_ylabel("Prob")
ax1.set_ylim(0,1.05)

ax2 = ax1.twinx()
ax2.plot(time, features[0], alpha=0.5)
ax2.set_ylabel("Feat 0")

# Inicio del mecanizado
ax1.axvline(cut*dt*1000, ls="--", c="k")

# Cambios de modelo
for x in limits[:-1]:
    ax1.axvline(x*dt*1000, ls=":", c="gray")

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
ax1.set_ylim(0, 1)
ax1.grid(alpha=0.3)

# Señal Fz
ax2 = ax1.twinx()
ax2.plot(time_rel[mask], features[0][mask], '--', color='C1', alpha=0.7)
ax2.set_ylabel("Feature 0")

# Líneas de cambio de modelo
for x in [15, 120, 187, 210]:
    ax1.axvline(x, color='k', ls=':', alpha=0.5)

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

    ax.set_title(f"{window[0]}–{window[1]} ms")
    ax.axvline(0, color="k", ls="--", alpha=0.5)

axs[0].legend()

fig.supxlabel(r"$\beta^\top x + b$")
fig.supylabel("Density")

plt.tight_layout()
plt.show()

# %%
