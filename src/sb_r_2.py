#%%
# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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



#%%
# === Functions ===
def vip(pls):

    T = pls.x_scores_
    W = pls.x_weights_
    Q = pls.y_loadings_

    p = W.shape[0]
    h = W.shape[1]

    s = np.diag(T.T @ T @ Q.T @ Q)

    total_s = np.sum(s)

    vip_scores = np.zeros(p)

    for j in range(p):

        weight = np.array([
            (W[j, a]**2) / np.sum(W[:, a]**2)
            for a in range(h)
        ])

        vip_scores[j] = np.sqrt(
            p * np.sum(s * weight) / total_s
        )

    return vip_scores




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
# del data

# %%
# ==== Extract features ====
features_tools = helper.get_features(
    {k: data_tools[k] for k in tools},
    dt
)

X_tools, y_tools, tool_idx, hole_idx, time_idx = helper.get_stable_features_2(
    features_tools,
    frac_holes=1.,
    frac_times=0.01,
    seed=1234
)

#%%
from sklearn.cross_decomposition import PLSRegression


# === PLS Model for VIP ===

# PLS Exploration

X = np.vstack(list(X_tools))
y = np.hstack(list(y_tools)).astype(float)
y2 = pd.get_dummies(y, drop_first=False)
y2 = y2.astype(int)


vip_all = []

for i in np.arange(1, 1001):
    rng = np.random.default_rng(seed = i)
    idx_ = rng.choice(X.shape[0], size = 5000, replace = False)
  
    X_ = X[idx_]
    y_ = y[idx_]
    
    scaler = StandardScaler()
    X_ = scaler.fit_transform(X_)
    
    pls = PLSRegression(n_components=6)
    pls.fit(X_, y_)
    vip_all.append(vip(pls))
    #print(i)


vip_all = np.array(vip_all)

print("VIP Mean:", vip_all.mean(axis=0))
print("VIP 2.5%:", np.percentile(vip_all, 2.5, axis=0))
print("VIP 97.5%:", np.percentile(vip_all, 97.5, axis=0))


# Features f0, f1, f2 & f3 are most relevant


# %%
tools_train = np.array([2, 4, 5])

mask = np.isin(tool_idx, tools_train)

X_train = X_tools[mask][:, :4]
y_train = y_tools[mask]


tool_train = tool_idx[mask]
hole_train = hole_idx[mask]

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)


_, tool_train = np.unique(tool_train, return_inverse=True)
_, hole_train = np.unique(hole_train, return_inverse=True)

T = tool_train.max() + 1
H = hole_train.max() + 1

_, first_obs = np.unique(hole_train, return_index=True)

hole_to_tool = tool_train[first_obs]

stan_data = {

    "N": X_train.shape[0],
    "K": X_train.shape[1],
    "X": X_train,
    "y": y_train.astype(np.int32),
    "T": T,
    "H": H,
    "tool_idx": tool_train + 1,
    "hole_idx": hole_train + 1,
    "hole_to_tool": hole_to_tool + 1,
}

fmodel = os.path.join('src', 'logit_u2u_h.stan')
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)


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

#fit_model = stan_model.sample(
#    data=stan_data,
#    chains=4,
#    iter_warmup=1000,
#    iter_sampling=3000,
#)


# %%

# No considera el efecto aleatorio de la herramienta

X_test = X_tools[tool_idx == 3][:, :4]
y_test = y_tools[tool_idx == 3]

# Scaling
X_test = scaler.transform(X_test)


# Parámetros del modelo
beta = fit_model.stan_variable('beta').mean(axis=0)   # vector de longitud 4
gamma = fit_model.stan_variable('gamma').mean(axis=0)  # vector de longitud H

logit_pred = X_test @ beta
prob_pred = scipy.special.expit(logit_pred)

# Histogram
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(prob_pred[y_test == 0], bins=40, alpha=0.7, label='Aluminio')
ax.hist(prob_pred[y_test == 1], bins=40, alpha=0.7, label='CFRP')
ax.set_xlabel('Probabilidad predicha de CFRP')
ax.set_ylabel('Frecuencia')
ax.set_title('Tool 3 – Predicted Probability')
ax.legend()
plt.show()



# %%

sigmoid = scipy.special.expit

draws = fit_model.draws_xr()
beta = draws['beta'].to_numpy().reshape(-1, beta.shape[-1])   # (n_draws, 4)
del draws

test_tool = np.setdiff1d(tools, tools_train)[0]
fdata = features_tools[test_tool][:, :4, :]


fc = (np.diff(fdata[:, 0, :], n=1, axis=-1) / dt) ** 2
delta = 1e5
id_change = np.argmax(fc > delta, axis=-1)

delay = 2500
X_test = np.take_along_axis(
    fdata, id_change[:, None, None] + delay, axis=-1
)[..., 0]  # (n_holes, 4)

X_test = scaler.transform(X_test)   # o sc.transform si se llamaba sc


y_pred = np.mean(sigmoid(X_test @ beta.T), axis=1)

# Histograma
fig, ax = plt.subplots()
ax.hist(y_pred, bins=20, label=f'Tool {test_tool} ({entry_material[test_tool]})')
ax.legend()
ax.set_xlabel('Predicted Probability of CFRP')
ax.set_ylabel('Number of Holes')
plt.show()


# %%
# === Plot test of model ===
import numpy as np
import matplotlib.pyplot as plt
import scipy.special
import os


#Get draws
draws = fit_model.draws_xr()
beta_raw = draws['beta'].to_numpy()                # (cadenas, muestras, K)
beta = beta_raw.reshape(-1, beta_raw.shape[-1]) 
sigma_alpha = draws['sigma_alpha'].to_numpy().reshape(-1)
sigma_gamma = draws['sigma_gamma'].to_numpy().reshape(-1)
del draws, beta_raw

# 
test_tool = np.setdiff1d(tools, tools_train)[0]
material = entry_material[test_tool]


fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(10, 8))

# Zona estable
# ============================================================
X_stable = scaler.transform(X_tools[tool_idx == test_tool][:, :4])
prob_stable = np.mean(sigmoid(X_stable @ beta.T), axis=1)

axs[0, 0].set_title('Stable zone - ' + material)
axs[0, 0].hist(prob_stable, bins=40, label=material, alpha=0.7)
axs[0, 0].set_yscale('log')
axs[0, 0].legend()
axs[0, 0].set_xlabel('Probability of CFRP')
axs[0, 0].set_ylabel('Frequency (log scale)')

# ============================================================
# SUBPLOT (1,0): Transición (un punto por agujero)
# ============================================================
fdata = features_tools[test_tool][:, :4, :]            # (n_holes, 4, n_times)
n_times = fdata.shape[-1]

# Detección del cambio (primera banda)
fc = (np.diff(fdata[:, 0, :], n=1, axis=-1) / dt) ** 2
delta = 2e5
id_change = np.argmax(fc > delta, axis=-1)            # (n_holes,)

# Retardo y extracción del punto
delay = 1250
point_idx = np.clip(id_change + delay, 0, n_times - 1)  # protección de rango
X_trans = np.take_along_axis(fdata, point_idx[:, None, None], axis=-1)[..., 0]  # (n_holes, 4)
X_trans = scaler.transform(X_trans)
prob_trans = np.mean(sigmoid(X_trans @ beta.T), axis=1)

axs[1, 0].set_title(f'{delay} samples into transition - {material}')
axs[1, 0].hist(prob_trans, bins=40, alpha=0.7)
axs[1, 0].set_xlabel('Probability of CFRP')
axs[1, 0].set_ylabel('Number of holes')


# SUBPLOT (0,1) y (1,1): Evolución temporal en un agujero
# ============================================================
# 
n_holes = features_tools[test_tool].shape[0]

hole = 20 if n_holes > 150 else n_holes // 2   # usa 150 si existe, si no, el del medio

fdata_hole = features_tools[test_tool][hole, :4, :]   # (4, n_times)
nt_hole = fdata_hole.shape[1]
fdata_scaled = scaler.transform(fdata_hole.T)         # (n_times, 4)
prob_time = np.mean(sigmoid(fdata_scaled @ beta.T), axis=1)

# ---- Subplot (0,1): Serie temporal completa ----
axt0 = axs[0, 1].twinx()
axs[0, 1].set_title(f'Probability in time: hole {hole}')
axs[0, 1].plot(np.arange(nt_hole) * dt, prob_time, 'C0', label='P(CFRP)')
axt0.plot(np.arange(nt_hole) * dt, features_tools[test_tool][hole, 0],
           'k', alpha=0.5, label='Band 0')
axs[0, 1].set_ylabel('Probability of CFRP')
axs[0, 1].set_xlabel('Time (s)')
axt0.set_yticks([])

# ---- Subplot (1,1): Zoom a la transición ----
axt1 = axs[1, 1].twinx()
axs[1, 1].set_title(f'Zoom to transition: hole {hole}')
axs[1, 1].plot(np.arange(nt_hole) * dt, prob_time, 'C0')
axt1.plot(np.arange(nt_hole) * dt, features_tools[test_tool][hole, 0],
           'k', alpha=0.5)
axs[1, 1].set_xlabel('Time (s)')
axs[1, 1].set_ylabel('Probability of CFRP')

# Líneas verticales: detección del cambio (rojo) y punto usado para predicción (magenta)
change_time = id_change[hole] * dt
pred_time   = point_idx[hole] * dt   # id_change + delay, ya protegido
axs[1, 1].axvline(change_time, color='r', linestyle='--', label='Change detected')
axs[1, 1].axvline(pred_time, color='m', linestyle='--', label=f'Prediction point (+{delay})')

# Ajustar límites del zoom alrededor de la transición, si hay cambio
if id_change[hole] > 0:
    margin = 0.1  # segundos
    axs[1, 1].set_xlim(change_time - margin, pred_time + margin)
else:
    # Si no hay detección, mostrar toda la señal
    axs[1, 1].set_xlim(0, nt_hole * dt)

axs[1, 1].legend(loc='upper right')
axt1.set_yticks([])


fig.subplots_adjust(wspace=0.2, hspace=0.3)
plt.show()
# %%
# Sequential learning
sigmoid = scipy.special.expit

# Get samples from posterior
#------------------------------------
draws = fit_model.draws_xr()
beta = draws["beta"].to_numpy().reshape(-1,4)


# Estimate probabilities all long the transition for one hole

hole_id = 2

test_tool = np.setdiff1d(tools, tools_train)[0]
signal = features_tools[test_tool][hole_id, :4, :]

n_feat, n_samples = signal.shape
X_test = signal.T
X_test = scaler.transform(X_test)

#gamma_ = alpha_ + rng.normal(loc=0, scale=sigma_gamma)


eta = X_test @ beta.T 
prob = sigmoid(eta)

prob_low, prob_high, prob_mean = np.percentile(prob, [2.5, 97.5, 50], axis=1)



# %%
fig, ax = plt.subplots(figsize=(12,5))
ax.plot(prob_mean, lw=2, label="Posterior mean")

ax.fill_between(
    np.arange(len(prob_mean)),
    prob_low,
    prob_high,
    alpha=0.25,
    label="95% Credible Interval"
)

ax.set_xlabel("Sample")
ax.set_ylabel("P(CFRP)")
ax.legend()
plt.show()

# %%
