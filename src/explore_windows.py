# %%
# ==== Import packages ====
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

import helper

matplotlib.use("TkAgg")

# %%
# ==== Config ====
tool   = 5
hole   = 110         # agujero para plot de threshold
holes      = [0, 40, 80, 100, 140, 151]

threshold = 1e6     # escala derivada para visualización

colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

# %%
# ==== Load data ====
data_file = helper.get_files('Kistler', tool)
data, dt  = helper.clean_data(data_file, ['Fz'])
data      = data[:, 0]
data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)

features  = helper.get_features({tool: data}, dt)[tool]  # (n_holes, 6, n_time)


# %%
# === Cut point selection ====
# Signal from selected hole
raw_sig  = data[hole]                                            
filt_sig = features[hole, 0, :]                                  

n = min(len(raw_sig), len(filt_sig))
time = np.arange(n) * dt                                         

# Derivatove
deriv   = (np.diff(filt_sig[:n]) / dt) ** 2
t_deriv = time[:-1]

# ==== Plot ====
fig, ax1 = plt.subplots(figsize=(12, 5))
ax2 = ax1.twinx()

# Signal raw
ax1.plot(time[:n], raw_sig[:n],
         color='tab:blue', alpha=0.35, linewidth=0.8, label='Original')

# Signal filtered
ax1.plot(time[:n], filt_sig[:n],
         color='red', linewidth=1.5, label='Filtered')

# Derivative
ax2.plot(t_deriv, deriv,
         color='green', linewidth=1.2, label=r'$(d\,\mathrm{Filtered})^2$')
ax2.axhline(threshold,color='blue', linestyle='--', linewidth=1.4,label='Threshold')

# Midpoint from stable zone
ax1.axvline(x = 2.8, color='gray', linestyle='--', linewidth=1.5, label='Midpoint Stable zone')

# Markers 
ax2.plot(2.225, 1.7e6, '*', markersize=14, color='gold',
         markeredgecolor='black', markeredgewidth=0.5, zorder=10)

ax2.plot(3.275, 2.8e6, '*', markersize=14, color='gold',
         markeredgecolor='black', markeredgewidth=0.5, zorder=10)


ax1.set_xlim(2,5)
ax1.set_xlabel('Time (s)')
ax1.set_ylabel(r'$F_z$')
ax2.set_ylabel(r'$(d\,\mathrm{Filtered})^2$', color='green')
ax2.tick_params(axis='y', labelcolor='green')

ax1.set_title(f'Tool {tool} — Hole {hole}')
ax1.grid(alpha=0.2)

# Leyenda combinada
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2,
           loc='upper left', ncol=2, framealpha=0.9)

plt.tight_layout()
img_dir = os.path.join(os.getcwd(), 'images')
plt.savefig(os.path.join(img_dir, f"tool{tool}_hole{hole}.png"), dpi=300, bbox_inches='tight')
plt.show()


#%%
# ==== Plot 1: Threshold selection ====
signal    = features[hole, 0, :]
time      = np.arange(len(signal)) * dt * 1000       # ms
deriv     = (np.diff(signal) / dt)**2
t_deriv   = time[:-1]


fig, ax = plt.subplots(figsize=(12, 5))
ax2 = ax.twinx()

ax.plot(time, signal, color="b", label="Feature 0")
ax2.plot(t_deriv, deriv, color="r", alpha=0.6, label=r"$(dX/dt)^2$")

crossings = np.flatnonzero(deriv > threshold)
if crossings.size > 0:
    cut_time = t_deriv[crossings[0]]
    ax2.axvline(
        cut_time,
        color="m",
        ls="--",
        lw=1.5,
        label=f"Threshold crossing = {cut_time:.1f} ms"
    )

ax.set_xlabel("Time [ms]")
ax.set_ylabel("Feature 0", color="b")
ax2.set_ylabel(r"$(dX/dt)^2$", color="r")
ax.set_xlim(cut_time - 100, cut_time + 100)
ax.set_title(f"Tool {tool} — Hole {hole}")
ax.grid(alpha=0.2)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

plt.tight_layout()
plt.show()

# %%
#%%
# ==== Config ====
TOOL      = 5
HOLE      = 110
N_SNAPS   = 20
SNAP_SAMP = 100

C_SIG  = "#046AF0"
C_B1   = "#EB720F"
C_B2   = "#EB720F"
C_BLUE = "#EB720F"

# ==== Contact points ====
with open("contact_points.json") as f:
    cp = json.load(f)

t1_idx = cp[str(TOOL)]["t1"][HOLE]
t2_idx = cp[str(TOOL)]["t2"][HOLE]

# ==== Signal ====
data_file = helper.get_files('Kistler', TOOL)
data, dt  = helper.clean_data(data_file, ['Fz'])
data      = data[:, 0]
data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)
features  = helper.get_features({TOOL: data}, dt)[TOOL]
del data

signal  = features[HOLE, 0, :]
time_ms = np.arange(len(signal)) * dt * 1000
time_s  = time_ms / 1000

SNAP_MS = SNAP_SAMP * dt * 1000
SNAP_S  = SNAP_MS / 1000
t_star1 = t1_idx * dt * 1000
t_star2 = t2_idx * dt * 1000 + 50
t_s1    = t_star1 / 1000
t_s2    = t_star2 / 1000

# ==== Figure ====
fig, (ax_main, ax_zoom) = plt.subplots(
    1, 2, figsize=(10, 3), dpi=300,
    gridspec_kw={"width_ratios": [2, 1]},
    sharey=True
)
fig.subplots_adjust(top=0.88, bottom=0.14, left=0.06,
                    right=0.98, wspace=0.25)

# ==== Panel 1: full signal in seconds ====
PRE_MS  = 50
t_min_s = (t_star1 - PRE_MS) / 1000
t_max_s = (t_star2 + SNAP_MS * N_SNAPS + 30) / 1000
mask    = (time_s >= t_min_s) & (time_s <= t_max_s)

for s in range(N_SNAPS):
    alpha_band = 0.20 if s % 2 == 1 else 0.08
    ax_main.axvspan(t_s1 + s * SNAP_S, t_s1 + (s + 1) * SNAP_S,
                    color=C_B1, alpha=alpha_band, linewidth=0, zorder=1)
    ax_main.axvspan(t_s2 + s * SNAP_S, t_s2 + (s + 1) * SNAP_S,
                    color=C_B2, alpha=alpha_band, linewidth=0, zorder=1)
    ax_main.axvline(t_s1 + (s + 1) * SNAP_S, color=C_B1, lw=0.4, alpha=0.3, zorder=2)
    ax_main.axvline(t_s2 + (s + 1) * SNAP_S, color=C_B2, lw=0.4, alpha=0.3, zorder=2)

ax_main.plot(time_s[mask], signal[mask], color=C_SIG, lw=0.8, zorder=3)
ax_main.axvline(t_s1, color="#111111", lw=1.0, ls="--", zorder=4)
ax_main.axvline(t_s2, color="#111111", lw=1.0, ls="--", zorder=4)

ax_main.set_xlim(t_min_s, t_max_s)
ax_main.spines["top"].set_visible(False)
ax_main.spines["right"].set_visible(False)
ax_main.tick_params(labelsize=8)
ax_main.set_xlabel("Time (s)")
ax_main.set_ylabel("$F_z$")

# ==== Panel 2: zoom on event 1 in milliseconds ====
WIN_SAMP = N_SNAPS * SNAP_SAMP
idx1     = t1_idx
idx_end  = idx1 + WIN_SAMP
t_event  = np.arange(WIN_SAMP) * dt * 1000
sig_ev   = signal[idx1:idx_end]

for s in range(N_SNAPS):
    x0 = s * SNAP_MS
    x1 = (s + 1) * SNAP_MS
    alpha_band = 0.20 if s % 2 == 1 else 0.08
    ax_zoom.axvspan(x0, x1, color=C_BLUE, alpha=alpha_band,
                    linewidth=0, zorder=1)
    ax_zoom.axvline(x1, color=C_BLUE, lw=0.4, alpha=0.5, zorder=2)

ax_zoom.plot(t_event, sig_ev, color=C_SIG, lw=0.9, zorder=3)
ax_zoom.axvline(0, color="#111111", lw=1.0, ls="--", zorder=4)

ax_zoom.set_xlim(0, N_SNAPS * SNAP_MS)
ax_zoom.spines["top"].set_visible(False)
ax_zoom.spines["right"].set_visible(False)
ax_zoom.tick_params(labelsize=8)
ax_zoom.set_xlabel("Time (ms)")
fig.suptitle("Feature windows placement relative to detected contact points", fontsize = 10)
# ==== Save ====
import os
img_dir = os.path.join(os.getcwd(), 'images')
os.makedirs(img_dir, exist_ok=True)
plt.savefig(os.path.join(img_dir, f"snapshot_tool{TOOL}_hole{HOLE}.png"),
            dpi=300, bbox_inches='tight')
plt.show()
# %%
