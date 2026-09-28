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
# ==== Get data per window ====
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

    n_holes    = features.shape[0]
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

        x = np.take_along_axis(features, sample_idx, axis=-1)

        # (holes, features, time) -> (holes, time, features)
        x = np.transpose(x, (0, 2, 1))

        # (holes*time, features)
        x = x.reshape(-1, n_features)

        X_windows[(start_ms, end_ms)] = x

    y_tools[tool] = 0 if entry_material[tool] == 'a' else 1
    X_tools[tool] = X_windows


#%%
# ==== Aggregate windows across training tools ====
tools_train = [3, 4, 5]

X_windows_raw = []
y_windows     = []

for window in windows_ms:

    X_window = np.vstack([
        X_tools[tool][window]
        for tool in tools_train
    ])

    y_window = np.concatenate([
        np.full(X_tools[tool][window].shape[0], y_tools[tool], dtype=int)
        for tool in tools_train
    ])

    X_windows_raw.append(X_window)
    y_windows.append(y_window)


#%%
# ==== Per-window scaling ====
# Each window has its own StandardScaler — consistent with the frequentist pipelines.
scalers   = {}
X_windows = []

for w_idx, X_window in enumerate(X_windows_raw):
    scaler_w = StandardScaler()
    X_windows.append(scaler_w.fit_transform(X_window))
    scalers[w_idx] = scaler_w

K = X_windows[0].shape[1]


#%%
# ==== Stratified sampling ====
n_max = 5000

X_windows_sampled, y_windows_sampled = helper.stratified_sample_windows(
    X_windows,
    y_windows,
    n_max=n_max,
    random_state=123,
)

X_windows = X_windows_sampled
y_windows = y_windows_sampled


#%%
# ==== Model fitting — sequential Bayesian logistic regression ====
fmodel    = Path("src/logit_dyn.stan")
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

# Initial (diffuse) priors
beta_mu    = np.zeros(K)
beta_sigma = np.full(K, 50.0)
bias_mu    = 0.0
bias_sigma = 2.0

inflation  = 1.0   # posterior-to-prior spread inflation between windows

models = {}

for w_idx, (X_window, y_window) in enumerate(zip(X_windows, y_windows)):

    print(f"\nFitting window {w_idx + 1}/{len(X_windows)}  "
          f"{windows_ms[w_idx]} ms")

    data = {
        "N":          X_window.shape[0],
        "K":          X_window.shape[1],
        "X":          X_window,
        "y":          y_window,
        "beta_mu":    beta_mu,
        "beta_sigma": beta_sigma,
        "bias_mu":    bias_mu,
        "bias_sigma": bias_sigma,
    }

    # Laplace approximation around the posterior mode
    mode_fit  = stan_model.optimize(data=data, jacobian=True)
    fit_model = stan_model.laplace_sample(
        data=data,
        mode=mode_fit,
        draws=2000,
        jacobian=True,
    )

    models[w_idx] = fit_model

    # Posterior -> prior for next window (with inflation)
    beta_draws = fit_model.stan_variable("beta")
    bias_draws = fit_model.stan_variable("bias")

    beta_mu    = beta_draws.mean(axis=0)
    beta_sd    = beta_draws.std(axis=0, ddof=1)

    bias_mu    = bias_draws.mean()
    bias_sd    = bias_draws.std(ddof=1)

    beta_sigma = np.maximum(inflation * beta_sd, 0.1)
    bias_sigma = max(inflation * bias_sd, 0.5)

    print(f"  beta_mu  : {beta_mu.round(3)}")
    print(f"  beta_sigma: {beta_sigma.round(3)}")
    print(f"  bias_mu  : {bias_mu:.3f}  bias_sigma: {bias_sigma:.3f}")


#%%
# ==== Save models ====
models_bayes = {
    w: {
        "beta": models[w].stan_variable("beta"),   # (2000, K)
        "bias": models[w].stan_variable("bias"),   # (2000,)
    }
    for w in models
}

#joblib.dump(models_bayes, "models_bayes.joblib")
#joblib.dump(scalers,      "scaler_bayes.joblib")   

print("\nSaved: models_bayes.joblib, scaler_bayes.joblib")