# %%
# ==== Import packages ====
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

threshold = 1.     # escala derivada para visualización

windows_ms = [
    (0,   25),
    (25,  60),
    (60,  130),
    (130, 290),
]

colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

# %%
# ==== Load data ====
data_file = helper.get_files('Kistler', tool)
data, dt  = helper.clean_data(data_file, ['Fz'])
data      = data[:, 0]
data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)

features  = helper.get_features({tool: data}, dt)[tool]  # (n_holes, 6, n_time)
del data

# %%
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
# ==== Plot 2: Windows across holes ====
n_holes = len(holes)

fig, axs = plt.subplots(n_holes, 1, figsize=(13, 3 * n_holes), sharex=False)

if n_holes == 1:
    axs = [axs]

for ax, hole in zip(axs, holes):

    signal  = features[hole, 0, :]
    time    = np.arange(len(signal)) * dt * 1000
    deriv   = (np.diff(signal))**2 / dt
    t_deriv = time[:-1]

    crossings = np.flatnonzero(deriv > threshold)

    if crossings.size == 0:
        ax.set_ylabel(f"Hole {hole}\n(no cut)")
        ax.grid(alpha=0.2)
        continue

    cut = t_deriv[crossings[0]]

    ax2 = ax.twinx()
    ax.plot(time, signal, color="b", lw=0.8)
    ax2.plot(t_deriv, deriv, color="r", alpha=0.5, lw=0.8)

    ax.axvline(cut, color="k", ls="--", lw=1.5, label="Cut")

    for i, (start, end) in enumerate(windows_ms):
        x0, x1 = cut + start, cut + end
        ax.axvspan(x0, x1, color=colors[i], alpha=0.15)
        ax.axvline(x0, color=colors[i], ls=":", lw=1)
        ax.axvline(x1, color=colors[i], ls=":", lw=1)

    ax.set_xlim(cut - 50, cut + windows_ms[-1][1] + 20)
    ax.set_ylabel(f"Hole {hole}", color="b")
    ax2.set_ylabel(r"$(dX/dt)^2$", color="r", fontsize=8)
    ax2.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=0.2)

axs[-1].set_xlabel("Time [ms]")

# Legend de ventanas (una sola vez)
handles = [
    plt.Rectangle((0, 0), 1, 1, color=colors[i], alpha=0.4,
                  label=f"W{i}: {s}–{e} ms")
    for i, (s, e) in enumerate(windows_ms)
]
axs[0].legend(handles=handles, loc="upper left", fontsize=8)

fig.suptitle(f"Tool {tool} — Window assignment", y=1.01)
plt.tight_layout()
plt.show()


#%%
import json
import numpy as np
import matplotlib.pyplot as plt
import helper

# ── config ────────────────────────────────────────────────────────────
TOOL      = 3
HOLE      = 0
N_SNAPS   = 20
SNAP_SAMP = 100

C_SIG  = "#046AF0" 
C_B1   = "#EB720F"
C_B2   = "#EB720F"
C_BLUE = "#EB720F"

with open("contact_points.json") as f:
    cp = json.load(f)

t1_idx = cp[str(TOOL)]["t1"][HOLE]
t2_idx = cp[str(TOOL)]["t2"][HOLE]

# Signal
data_file = helper.get_files('Kistler', TOOL)
data, dt  = helper.clean_data(data_file, ['Fz'])
data      = data[:, 0]
data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)
features  = helper.get_features({TOOL: data}, dt)[TOOL]
del data

signal  = features[HOLE, 0, :]
time_ms = np.arange(len(signal)) * dt * 1000

SNAP_MS = SNAP_SAMP * dt * 1000
t_star1 = t1_idx * dt * 1000
t_star2 = t2_idx * dt * 1000


fig, (ax_main, ax_zoom) = plt.subplots(
    1, 2, figsize=(10, 3), dpi=300,
    gridspec_kw={"width_ratios": [2, 1]},
    sharey=True
)
fig.subplots_adjust(top=0.88, bottom=0.14, left=0.06,
                    right=0.98, wspace=0.25)


PRE_MS = 50
t_min  = t_star1 - PRE_MS
t_max  = t_star2 + SNAP_MS * N_SNAPS + 30
mask   = (time_ms >= t_min) & (time_ms <= t_max)

for s in range(N_SNAPS):
    if s % 2 == 1:
        ax_main.axvspan(t_star1 + s * SNAP_MS, t_star1 + (s + 1) * SNAP_MS,
                        color=C_B1, alpha=0.15, linewidth=0, zorder=1)
        ax_main.axvspan(t_star2 + s * SNAP_MS, t_star2 + (s + 1) * SNAP_MS,
                        color=C_B2, alpha=0.15, linewidth=0, zorder=1)

ax_main.plot(time_ms[mask], signal[mask], color=C_SIG, lw=0.8, zorder=3)
ax_main.axvline(t_star1, color="#111111", lw=1.0, ls="--", zorder=4)
ax_main.axvline(t_star2, color="#111111", lw=1.0, ls="--", zorder=4)

ax_main.set_xlim(t_min, t_max)
ax_main.spines["top"].set_visible(False)
ax_main.spines["right"].set_visible(False)
ax_main.tick_params(labelsize=8)
ax_main.set_xlabel("")
ax_main.set_ylabel("")
ax_main.set_title("")

# Window zoom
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

ax_zoom.set_xlim(0, 40)
ax_zoom.spines["top"].set_visible(False)
ax_zoom.spines["right"].set_visible(False)
ax_zoom.tick_params(labelsize=8)
ax_zoom.set_xlabel("")
ax_zoom.set_ylabel("")
ax_zoom.set_title("")

plt.show()
# %%
