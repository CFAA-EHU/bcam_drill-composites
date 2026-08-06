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
    frac_times=0.01,
    seed=1234,
)

# %%
# === Fit model: logistic regression ===
tools_train = [4, 3, 5]

X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
sc = StandardScaler()

cols_ = [0, 1, 2, 3, 5]
X = sc.fit_transform(X[:,cols_])

data = {
    'N': X.shape[0],
    'K': X.shape[1],
    'X': X,
    'y': y,
}

fmodel = os.path.join('src', 'bayes_smooth.stan')
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

mode_fit = stan_model.optimize(
    data=data,
    jacobian=True,
)
fit_model = stan_model.laplace_sample(
    data=data,
    mode=mode_fit,
    draws=500,
    jacobian=True,
)

# %%
import numpy as np
from scipy.special import expit


def hmm_forward(llr, epsilon, b0=0.5):
    """
    llr : array (T, S)  -- LLR_t por instante y por draw (NO promediado)
    epsilon : prob. de cambio de material por ventana
    b0 : creencia previa P(Al) al empezar el agujero

    Devuelve: belief (T, S) -- b_t(Al) por instante y por draw,
              sin colapsar. Promedia DESPUÉS: belief.mean(axis=1)
    """
    llr = np.atleast_2d(llr)
    if llr.ndim == 1:
        llr = llr[:, None]
    T, S = llr.shape

    belief = np.empty((T, S))
    b_prev = np.full(S, b0)

    for t in range(T):
        # Prediccion
        b_pred = (1 - epsilon) * b_prev + epsilon * (1 - b_prev)

        # 
        b_pred = np.clip(b_pred, 1e-12, 1 - 1e-12)  # estabilidad numérica
        logit_pred = np.log(b_pred / (1 - b_pred))
        logit_t = logit_pred + llr[t]

        b_t = 1.0 / (1.0 + np.exp(-logit_t))
        belief[t] = b_t
        b_prev = b_t

    return belief


# %%

# === not-HMM ===
draws = fit_model.draws_xr().drop_vars('trans')
beta = draws['beta'].to_numpy()
bias = draws['bias'].to_numpy()
del draws


#%%
test_tool = np.setdiff1d(tools, tools_train)[0]
hole = 10


X_test = sc.transform(features_tools[test_tool][hole, cols_,:].T)

eta = X_test @ beta.T + bias[None, :]

# llr
pi_al = np.mean(y)      
pi_cfrp = 1 - pi_al

prior_log_odds = np.log(pi_al / pi_cfrp)
llr = eta - prior_log_odds


e = 1/60000

belief_draws = hmm_forward(
    llr,
    epsilon=e
)

prob_raw = scipy.special.expit(eta).mean(axis=1)
belief = belief_draws.mean(axis=1)    

series = llr.mean(axis = 1)  

# %%
fig, ax1 = plt.subplots(figsize=(12,4))

# Tiempo
t = np.arange(X_test.shape[0])
fdata = features_tools[test_tool]
fc = (np.diff(fdata[:, 0, :], n=1, axis=-1)/dt)**2
delta = 1e5
id_change = np.argmax(fc > delta, axis=-1)


# -------- Feature --------
feature = features_tools[test_tool][hole, 0, :]

ax1.plot(
    t,
    feature,
    color='C0',
    lw=1,
    label='Feature 0'
)

ax1.set_xlabel("Time sample")
ax1.set_ylabel("Feature 0", color='C0')
ax1.tick_params(axis='y', labelcolor='C0')
ax1.axvline(id_change[hole], color='blue', linestyle='--')
ax1.axvline(id_change[hole] + 1000, color='blue', linestyle='--')
# -------- Probability --------
ax2 = ax1.twinx()

ax2.plot(
    t,
    prob_raw,
    color='C2',
    lw=2,
    label='P(Al | x₁:t)'
)


ax2.plot(
    t,
    belief,
    color='C3',
    lw=2,
    label='P(Al | x₁:t)'
)


ax2.set_ylabel("Probability", color='C3')
ax2.set_ylim(-0.02, 1.02)
ax2.tick_params(axis='y', labelcolor='C3')

plt.title(f"Tool {test_tool} - Hole {hole}")
plt.tight_layout()
plt.show()


    # %%
from statsmodels.tsa.stattools import acf
import numpy as np
taus = []

for s in range(llr.shape[1]):
    rho = acf(llr[17500:27000, s], nlags=5000, fft=True)

    positive = rho[1:] > 0
    tau = 1 + 2*np.sum(rho[1:][positive])

    taus.append(tau)

taus_1 = np.asarray(taus)


taus = []

for s in range(llr.shape[1]):
    rho = acf(llr[30000:37000, s], nlags=5000, fft=True)

    positive = rho[1:] > 0
    tau = 1 + 2*np.sum(rho[1:][positive])

    taus.append(tau)

taus_2 = np.asarray(taus)




# %%
