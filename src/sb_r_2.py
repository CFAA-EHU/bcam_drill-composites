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

X_tools, y_tools = helper.get_stable_features_2(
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
