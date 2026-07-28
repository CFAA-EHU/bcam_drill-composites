#%%
# ==== Import packages ====

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


import cmdstanpy
import helper
import scipy
import matplotlib


from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression

matplotlib.use("TkAgg")
def _configure_cmdstan_from_env() -> None:
    """Ensure cmdstanpy can find CmdStan installed inside the active env."""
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
X_tools, y_tools = helper.get_stable_features(
    features_tools,
    frac_holes=1.,
    frac_times=1.,
    seed=1234,
    flatten= False
)

#%%
# ==== Data for training ====

tools_train = [2, 3, 5]
feat_idx = [0, 1, 2, 3, 5]

step = 100

X_train = np.concatenate(
    [X_tools[t][:, ::step, feat_idx] for t in tools_train],
    axis=0
)

y_train = np.concatenate(
    [y_tools[t][:, ::step] for t in tools_train],
    axis=0
)

H, T, K = X_train.shape

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train.reshape(-1, K)
).reshape(H, T, K)


stan_data = {
    "H": H,
    "T": T,
    "K": K,
    "X": X_train,
    "y": y_train.astype(int),
}

# %%
fmodel = os.path.join('src', 'bayes_smooth.stan')
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

#model_fit = stan_model.sample(
#    chains= 4,
#    iter_warmup= 500,
#    iter_sampling= 500,
#    data= stan_data,
#    refresh=10,
#    adapt_delta= 0.9
#)


mode_fit = stan_model.optimize(
    data=stan_data,
    jacobian=True,
)
fit_model = stan_model.laplace_sample(
    data=stan_data,
    mode=mode_fit,
    draws=500,
    jacobian=True,
)

# %%
# === Plot posterior mode (training set) ===
# fit_model es el objeto devuelto por laplace_sample
param_df = fit_model.draws_pd(vars=['beta', 'bias', 'alpha'])
param_y = fit_model.draws_pd(vars=['p'])


# Suponiendo que tu DataFrame 'draws_df' tiene columnas:

beta_cols = [col for col in param_df.columns if col.startswith('beta')]
betas = param_df[beta_cols].values    # shape (500, K)
bias = param_df['bias'].values        # (500,)
alpha = param_df['alpha'].values      # (500,)



test_tool = 4          # herramienta no usada en train
hole = 85              # el agujero que quieres ver

# Datos completos del agujero (sin diezmar ni escalar)
X_hole = X_tools[test_tool][hole]           # shape (T_original, n_features_all)
# Aplicar diezmado y selección de características
X_hole_sub = X_hole[::step, feat_idx]       # shape (T_sub, K)

# Escalar con el scaler de entrenamiento
X_hole_scaled = scaler.transform(X_hole_sub)  # (T_sub, K)

# Fuerza (canal 0 del agujero, diezmada)
force = X_tools[test_tool][hole][::step, 0]   # asumiendo que la fuerza es la 1ª columna original

from scipy.special import expit

T_sub = X_hole_scaled.shape[0]
n_draws = betas.shape[0]

# Contribución instantánea: eta_inst[t, d] = X[t]·β_d + bias_d
eta_inst = X_hole_scaled @ betas.T + bias[None, :]   # (T_sub, n_draws)

# Filtro exponencial
eta = np.zeros((T_sub, n_draws))
eta[0, :] = eta_inst[0, :]
for t in range(1, T_sub):
    eta[t, :] = alpha * eta[t-1, :] + (1 - alpha) * eta_inst[t, :]

# Convertir a probabilidad
p = expit(eta)   # (T_sub, n_draws)




# %%
p_mean = np.mean(p, axis=1)
p_low = np.percentile(p, 2.5, axis=1)
p_high = np.percentile(p, 97.5, axis=1)

# Eje de tiempos (en segundos)
dt = dt  # ejemplo: si muestreas a 100 kHz, dt original = 1e-5 s (ajústalo)
time_axis = np.arange(T_sub) * step * dt

# Gráfico
import matplotlib.pyplot as plt

fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(time_axis, p_mean, color='C0', label='Prob. CFRP (media)')
ax1.fill_between(time_axis, p_low, p_high, alpha=0.3, color='C0', label='IC 95%')
ax1.set_ylabel('Probabilidad de CFRP')
ax1.set_ylim(0, 1)
ax1.legend(loc='upper left')

ax2 = ax1.twinx()
ax2.plot(time_axis, force, color='black', alpha=0.5, linewidth=0.8)
ax2.set_ylabel('Fuerza (Fz)')
ax2.set_yticks([])

ax1.set_xlabel('Tiempo (s)')
ax1.set_title(f'Prob. suavizada (Laplace) – Herramienta {test_tool}, Agujero {hole}')
plt.show()
# %%
