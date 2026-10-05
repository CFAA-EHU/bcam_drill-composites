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
# del data

# %%
# ==== Extract features ====
features_tools = helper.get_features(
    {k: data_tools[k] for k in tools},
    dt
)

#%%
fs       = 1/dt
IDLE_N   = 2000   # 200ms para estimar baseline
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
        cross = np.where(sig[MIN_T:] > theta)[0]   # búsqueda tras 1.4s
        if len(cross):
            t1[h] = cross[0] + MIN_T               # reajustar índice

    t_star1[tool] = t1
    valid = t1[t1 > 0]
    print(
        f"T{tool}  detectados {len(valid)}/{n_holes} | "
        f"media {valid.mean():.0f} s ({valid.mean()/fs*1e3:.1f} ms) | "
        f"std {valid.std():.0f} s ({valid.std()/fs*1e3:.1f} ms)"
    )

#%%
fig, axs = plt.subplots(4, 4, figsize=(14, 10), sharey='row')
for i, tool in enumerate([2, 3, 4, 5]):
    lp = features_tools[tool][:, 0, :]
    for j, h in enumerate([0, 10, 99, 151]):
        ax = axs[i, j]
        ax.plot(lp[h], lw=0.7, color='steelblue')
        t1 = t_star1[tool][h]
        if t1 > 0:
            ax.axvline(t1, color='crimson', lw=1.5, label=f't*₁={t1/fs*1e3:.0f} ms')
        ax.set_title(f'T{tool} | agujero {h}')
        ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

#%%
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

# ── Normalización: cero = zona estable del primer material (per-hole) ─────────
lp_norm = {}
for tool in [2, 3, 4, 5]:
    lp   = features_tools[tool][:, 0, :]
    mat1 = entry_material[tool]
    m0, m1 = cuts_[(tool, mat1)]                       # zona estable 1er material
    lo   = lp[:, m0:m1].mean(axis=1, keepdims=True)   # media por agujero
    lp_norm[tool] = lp - lo                            # primer plateau → 0

# ── t*_2 via derivada cuadrada, búsqueda desde m1 de cuts_ ───────────────────
K_DERIV2  = 8.0
END_GUARD = 2_000
PERSIST_N = 60

t_star2 = {}
for tool in [2, 3, 4, 5]:
    lp_n      = lp_norm[tool]          # cero = media zona estable 1er material
    n_holes, n_ts = lp_n.shape
    t2        = np.full(n_holes, -1, dtype=int)

    dlp2      = np.gradient(lp_n, axis=1) ** 2

    mat1      = entry_material[tool]
    m0, m1    = cuts_[(tool, mat1)]    # m1 = fin zona estable 1er material

    for h in range(n_holes):
        end = n_ts - END_GUARD
        if m1 >= end:
            continue

        noise_var = dlp2[h, m0:m1].mean()
        if noise_var == 0:
            continue
        theta = K_DERIV2 * noise_var

        seg  = dlp2[h, m1:end]        # búsqueda desde m1
        mask = seg > theta

        conv = np.convolve(mask.astype(np.int8),
                           np.ones(PERSIST_N, dtype=np.int8), mode='valid')
        hits = np.where(conv >= PERSIST_N)[0]
        if len(hits):
            t2[h] = hits[0] + m1

    t_star2[tool] = t2



#%%
HOLES = list(range(141, 150))   # ← cambia el rango o lista concreta, ej. [100,105,110,...]

n_holes_plot = len(HOLES)
fig, axes = plt.subplots(n_holes_plot, 4,
                         figsize=(16, n_holes_plot * 2),
                         sharey=False)
fig.suptitle(f'Auditoría agujeros {HOLES[0]}–{HOLES[-1]}', fontsize=12, fontweight='bold')

for ri, hole in enumerate(HOLES):
    for ci, tool in enumerate(tools):
        ax  = axes[ri, ci]
        sig = lp_norm[tool][hole]
        t   = np.arange(len(sig)) / fs * 1e3

        ax.plot(t, sig, color='gray', lw=0.5, alpha=0.8)

        t1 = t_star1[tool][hole]
        t2 = t_star2[tool][hole]

        if t1 > 0:
            ax.axvline(t1 / fs * 1e3, color='steelblue', lw=1.2)
        if t2 > 0:
            ax.axvline(t2 / fs * 1e3, color='tomato',    lw=1.2)

        # título solo en la primera fila
        if ri == 0:
            ax.set_title(f'T{tool} entry={entry_material[tool].upper()}', fontsize=9)

        # etiqueta de agujero solo en la primera columna
        if ci == 0:
            ax.set_ylabel(f'h={hole}', fontsize=8, rotation=0, labelpad=28)

        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.25)

        # tiempos detectados en texto pequeño
        txt = ''
        if t1 > 0: txt += f't1={t1/fs*1e3:.0f}'
        if t2 > 0: txt += f'  t2={t2/fs*1e3:.0f}'
        ax.set_title(txt if ri > 0 else f'T{tool} entry={entry_material[tool].upper()}\n{txt}',
                     fontsize=6)

plt.tight_layout()
plt.show()


#%%
import json, numpy as np

# ── empaquetar detecciones ────────────────────────────────────────────────────
contact_points = {
    int(tool): {
        't1': t_star1[tool].tolist(),   # lista de ints, -1 = no detectado
        't2': t_star2[tool].tolist(),
    }
    for tool in [2, 3, 4, 5]
}

# metadata útil para reproducibilidad
contact_points['_meta'] = {
    'fs': 10_000,
    'entry_material': entry_material,      # {2:'c', 3:'a', 4:'a', 5:'c'}
    'cuts': {f'{t},{m}': list(v) for (t, m), v in cuts_.items()},
    'K_DERIV2': K_DERIV2,
    'PERSIST_N': PERSIST_N,
}

# guardar
with open('contact_points.json', 'w') as f:
    json.dump(contact_points, f, indent=2)

print("Guardado contact_points.json")
# %%
