#%%
# ==== Import packages ====
import sys
import joblib
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from scipy.special import expit

import cmdstanpy
import matplotlib
import matplotlib.pyplot as plt
import arviz as az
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
# == Get data per window ====
threshold = 1.

windows_ms = [
    (0, 25),
    (25, 60),
    (60, 130),
    (130, 290),
]

X_tools, y_tools = {}, {}

for tool, features in features_tools.items():

    # Detect start drilling
    cut = (np.diff(features[:, 0, :], n=1, axis=-1))**2 / dt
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

# Define training tools and threshold for change detection
tools_train = [3, 4, 5]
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


# Scaling & creating data frames
scaler = StandardScaler()
X_all = np.vstack(X_windows)
scaler.fit(X_all)

X_windows = [
    scaler.transform(X_window)
    for X_window in X_windows
]

K = X_windows[0].shape[1]

# Initial priors for the first window
beta_mu = np.full(K, 0)
beta_sigma = np.full(K, 50)
bias_mu = 0
bias_sigma = 2.0


#%%
# === Stratified Sampling ====
sample_percentage = 0.1

X_windows_sampled, y_windows_sampled = (
    helper.stratified_sample_windows(
        X_windows,
        y_windows,
        percentage=sample_percentage,
        random_state=123
    )
)

X_windows = X_windows_sampled
y_windows = y_windows_sampled

# %%
# === Model fitting ===
fmodel = Path("src/logit_dyn.stan")
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

models = {}

inflation = 1.2


# Creating data for STAN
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
        "bias_mu": bias_mu,
        "bias_sigma": bias_sigma
    }

    print(f"Fitting window {w_idx + 1}/{len(X_windows)}")

# Fitting with Laplace aproximation

    mode_fit = stan_model.optimize(
        data=data,
        jacobian=True)

    
    fit_model = stan_model.laplace_sample(
        data=data,
        mode=mode_fit,
        draws=500,
        jacobian=True,
    )

 #   fit_model = stan_model.sample(
 #       data=data,
 #       chains=4,
 #       iter_warmup=1000,
 #       iter_sampling=3000,
 #   )

    models[w_idx] = fit_model

    # Posterior -> prior next window
 
    beta_draws = fit_model.stan_variable("beta")
    bias_draws = fit_model.stan_variable("bias")

    beta_mu = beta_draws.mean(axis=0)
    beta_sd = beta_draws.std(axis=0, ddof=1)

    bias_mu = bias_draws.mean()
    bias_sd = bias_draws.std(ddof=1)

    # Regularization: inflation of the standard deviation for the next window
    bias_sigma = inflation * bias_sd
    beta_sigma = inflation * beta_sd


#%%
# ==== Save models ====
models_bayes = {
    w: {
        "beta": models[w].stan_variable("beta"),
        "bias": models[w].stan_variable("bias"),
    }
    for w in models
}

joblib.dump(models_bayes, "models_bayes.joblib")
joblib.dump(scaler,       "scaler_bayes.joblib")