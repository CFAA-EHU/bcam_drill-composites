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
import plot_format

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
    data, dt, meta = helper.clean_data(data_file, features, return_meta= True)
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
# ==== Script for getting contact points & change in material ====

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

#%%
# ==== Spectral Analysis ====
TOOL          = 2
DEV_ONLY      = True     # exclude the hold-out rows (row positions 0 and 6)
HOLDOUT_ROWS  = (0, 6)
F_MAX         = 700      # Hz, upper limit of the plot (last band ends at 610 Hz)
OUT_DIR       = "images"


fs       = 1/dt

# Stable cutting windows (samples at 10 kHz), same as cuts_ in feature_ext.py
CUTS = {
    (2, "a"): (36_000, 42_000), (2, "c"): (24_000, 30_000),
    (3, "a"): (19_000, 25_000), (3, "c"): (31_000, 37_000),
    (4, "a"): (19_000, 25_000), (4, "c"): (31_000, 37_000),
    (5, "a"): (36_000, 42_000), (5, "c"): (24_000, 30_000),
}
MATERIALS = {"a": "Aluminium", "c": "CFRP"}

# Pass bands of the filter bank (helper.filt_pmts_): low-pass edge and band-pass limits
BANDS = [(0, p["wp"]) if np.isscalar(p["wp"]) else tuple(p["wp"]) for p in helper.filt_pmts_]

# Row position within the tool (0..7) from the file column, in drilling order
meta["row_pos"] = meta["row"].rank(method="dense").astype(int) - 1
keep = ~meta["row_pos"].isin(HOLDOUT_ROWS).values if DEV_ONLY else np.ones(len(meta), bool)
data, meta = data[keep], meta.loc[keep].reset_index(drop=True)
print(f"Tool {TOOL}: {len(meta)} holes" + (" (development rows only)" if DEV_ONLY else ""))

# %%
# ==== Amplitude spectrum of each hole in the stable zone of each material ====
def amp_spectrum_db(x, fs):
    
    w    = np.hanning(x.shape[-1])
    X    = np.fft.rfft(x * w, axis=-1)
    amp  = 2 * np.abs(X) / w.sum()
    freq = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    return freq, 20 * np.log10(amp + 1e-12)

SPEC = {}
for mat in MATERIALS:
    i0, i1 = CUTS[(TOOL, mat)]
    seg = data[:, i0:i1]
    seg = seg - seg.mean(axis=1, keepdims=True)          # remove the static thrust level
    freq, S = amp_spectrum_db(seg, fs)
    sel = freq <= F_MAX
    SPEC[mat] = S[:, sel]
freq = freq[sel]
print(f"Frequency resolution: {freq[1] - freq[0]:.2f} Hz")

# %%
# ==== Figure ====
vmin = np.percentile(np.concatenate([SPEC[m] for m in MATERIALS]), 5)
vmax = np.percentile(np.concatenate([SPEC[m] for m in MATERIALS]), 99.5)
colors = {"a": "#1f77b4", "c": "#d62728"}

fig = plt.figure(figsize=(7.0, 6.0))
gs  = fig.add_gridspec(2, 2, height_ratios=[1.4, 1.0], hspace=0.35, wspace=0.08)

for j, mat in enumerate(MATERIALS):
    ax = fig.add_subplot(gs[0, j])
    im = ax.imshow(SPEC[mat], aspect="auto", origin="lower", cmap="viridis",
                   extent=[freq[0], freq[-1], 0, SPEC[mat].shape[0]], vmin=vmin, vmax=vmax)
    for lo, hi in BANDS:                                   # band limits of the filter bank
        for f in (lo, hi):
            if f > 0:
                ax.axvline(f, color="red", lw=0.8, ls="--", alpha=0.9)
    ax.set_title(MATERIALS[mat])
    ax.set_xlim(0, F_MAX)
    ax.set_xlabel("Frequency (Hz)")
    if j == 0:
        ax.set_ylabel("Hole (drilling order)")
    else:
        ax.set_yticklabels([])
cb = fig.colorbar(im, ax=fig.axes, location="right", fraction=0.025, pad=0.02)
cb.set_label("Amplitude")

ax = fig.add_subplot(gs[1, :])
for lo, hi in BANDS:                                       # shaded pass bands
    ax.axvspan(lo, hi, color="0.85", lw=0)
for mat in MATERIALS:                                      # median and interquartile range over holes
    q25, q50, q75 = np.percentile(SPEC[mat], [25, 50, 75], axis=0)
    ax.fill_between(freq, q25, q75, color=colors[mat], alpha=0.25, lw=0)
    ax.plot(freq, q50, color=colors[mat], lw=0.8, label=MATERIALS[mat])
ax.set_xlim(0, F_MAX)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude")
ax.legend(loc="upper right", frameon=False)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(os.path.join(OUT_DIR, f"F0_spectra_tool{TOOL}.svg"), bbox_inches="tight")
plt.show()
# %%
