# %%

# ==== Import packages ====
import os
import sys
import json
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
# del data

# %%
# ==== Extract features ====
features_tools = helper.get_features(
    {k: data_tools[k] for k in tools},
    dt
)

#%%
fs       = 1/dt
IDLE_N   = 2000   # 200ms for estimating baseline
K_SIGMA  = 5.0     
MIN_T    = 14000   # ignore false positives before 1.4s

t_star1 = {}

for tool in [2, 3, 4, 5]:
    lp     = features_tools[tool][:, 0, :]
    n_holes, n_ts = lp.shape
    t1     = np.full(n_holes, -1, dtype=int)

    for h in range(n_holes):
        sig   = lp[h]
        theta = sig[:IDLE_N].mean() + K_SIGMA * sig[:IDLE_N].std()
        cross = np.where(sig[MIN_T:] > theta)[0]   
        if len(cross):
            t1[h] = cross[0] + MIN_T               # reindex

    t_star1[tool] = t1
    valid = t1[t1 > 0]


#%%
# ==== Script to get contact points & change in material

entry_material = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}

cuts_ = {
    (2, 'a'): (int(36e3), int(42e3)),
    (2, 'c'): (int(24e3), int(30e3)),
    (3, 'a'): (int(19e3), int(25e3)),
    (3, 'c'): (int(31e3), int(37e3)),
    (4, 'a'): (int(19e3), int(25e3)),
    (4, 'c'): (int(31e3), int(37e3)),
    (5, 'a'): (int(36e3), int(42e3)),
    (5, 'c'): (int(24e3), int(30e3)),
}


lp_norm = {}
for tool in [2, 3, 4, 5]:
    lp   = features_tools[tool][:, 0, :]
    mat1 = entry_material[tool]
    m0, m1 = cuts_[(tool, mat1)]                       
    lo   = lp[:, m0:m1].mean(axis=1, keepdims=True)   
    lp_norm[tool] = lp - lo                            


K_DERIV2  = 8.0
END_GUARD = 2_000
PERSIST_N = 60

t_star2 = {}
for tool in [2, 3, 4, 5]:
    lp_n      = lp_norm[tool]          # normalizing
    n_holes, n_ts = lp_n.shape
    t2        = np.full(n_holes, -1, dtype=int)

    dlp2      = np.gradient(lp_n, axis=1) ** 2

    mat1      = entry_material[tool]
    m0, m1    = cuts_[(tool, mat1)]    #stable zone

    for h in range(n_holes):
        end = n_ts - END_GUARD
        if m1 >= end:
            continue

        noise_var = dlp2[h, m0:m1].mean()
        if noise_var == 0:
            continue
        theta = K_DERIV2 * noise_var

        seg  = dlp2[h, m1:end]        # 
        mask = seg > theta

        conv = np.convolve(mask.astype(np.int8),
                           np.ones(PERSIST_N, dtype=np.int8), mode='valid')
        hits = np.where(conv >= PERSIST_N)[0]
        if len(hits):
            t2[h] = hits[0] + m1

    t_star2[tool] = t2


contact_points = {
    int(tool): {
        't1': t_star1[tool].tolist(),   # lista de ints, -1 = no detectado
        't2': t_star2[tool].tolist(),
    }
    for tool in [2, 3, 4, 5]
}

# metadata
contact_points['_meta'] = {
    'fs': 10_000,
    'entry_material': entry_material,      # {2:'c', 3:'a', 4:'a', 5:'c'}
    'cuts': {f'{t},{m}': list(v) for (t, m), v in cuts_.items()},
    'K_DERIV2': K_DERIV2,
    'PERSIST_N': PERSIST_N,
}

# Save
#with open('contact_points.json', 'w') as f:
#    json.dump(contact_points, f, indent=2)

