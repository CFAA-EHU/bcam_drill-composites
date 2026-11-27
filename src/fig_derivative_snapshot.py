# === Imports ===
import os
import json
import numpy as np
import matplotlib.pyplot as plt

import helper
import plot_format  # noqa: F401  (figure style)

# === Data ===
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
FIG_DIR = os.path.join(ROOT, "images")
os.chdir(ROOT)                                     # helper reads data/raw and data/preprocessed relative to the root

TOOL, HOLE = 5, 110                                # hole shown in both figures

with open(os.path.join(ROOT, "contact_points.json")) as f:
    cp = json.load(f)
data, dt = helper.clean_data(helper.get_files("Kistler", TOOL), ["Fz"])
data     = data[HOLE:HOLE + 1, 0] - data[HOLE:HOLE + 1, 0, :5000].mean(axis=1, keepdims=True)
lp       = helper.get_features({TOOL: data}, dt)[TOOL][0, 0]          # low-pass force (channel 0)
raw      = helper.align_raw({TOOL: data})[TOOL][0]                    # raw force aligned with the filter bank

# === Constants & Setup ===
FS        = 1 / dt
SNAP_SAMP = 100
N_SNAPS   = 20
T1, T2    = cp[str(TOOL)]["t1"][HOLE], cp[str(TOOL)]["t2"][HOLE]       # detected instants (samples)
K_DERIV2  = cp["_meta"]["K_DERIV2"]
PERSIST_N = cp["_meta"]["PERSIST_N"]
M0, M1    = cp["_meta"]["cuts"][f"{TOOL},{cp['_meta']['entry_material'][str(TOOL)]}"]   # stable zone of layer 1
C_SIG, C_EV1, C_EV2 = "#046AF0", "#009E73", "#E69F00"


# === Script ===
# Squared derivative and threshold exactly as in the detection of t2 (build_events.py), in (N/s)^2
d2    = np.gradient(lp - lp[M0:M1].mean()) ** 2 * FS ** 2
theta = K_DERIV2 * d2[M0:M1].mean()
t     = np.arange(len(lp)) * dt
T2c   = T2 + PERSIST_N - 1                          # last sample of the run: t2 is confirmed here


# === Results ===
os.makedirs(FIG_DIR, exist_ok=True)

# ---- Figure: detection of the events ----
fig, ax1 = plt.subplots(figsize=(7.0, 3.5))
ax2 = ax1.twinx()
ax1.plot(t[:len(raw)], raw, color="tab:blue", alpha=0.35, lw=0.8, label="Original")
ax1.plot(t, lp, color="red", lw=1.5, label="Filtered")
ax1.axvspan(M0 * dt, M1 * dt, color="0.85", lw=0, zorder=0, label="Stable zone (layer 1)")
for ti, lab in ((T1, r"$t^*_1$"), (T2, r"$t^*_2$")):
    ax1.axvline(ti * dt, color="black", ls="--", lw=1.0)
    ax1.annotate(lab, (ti * dt, 0.0), xycoords=("data", "axes fraction"), xytext=(3, 5),
                 textcoords="offset points", fontsize=9)

x0, x1 = T1 * dt - 0.3, T2 * dt + 0.5
vis    = (t >= x0) & (t <= x1)
ymax   = 1.05 * d2[vis].max()
ax2.axhline(theta, color="blue", ls="--", lw=1.0, zorder=1, label=r"Threshold $\theta$")
ax2.plot(t, d2, color="green", lw=1.0, zorder=2, label=r"$(\mathrm{d}\tilde{F}_z/\mathrm{d}t)^2$")
off = 0.04 * ymax                                                       # markers just above the points
ax2.plot([T1 * dt, T2c * dt], [d2[T1] + off, d2[T2c] + off], "v", ms=8, color="gold",
         mec="black", mew=0.6, zorder=10)

ax1.set_xlim(x0, x1)
ax1.set_ylim(bottom=-20)
ax2.set_ylim(0, ymax)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel(r"Force $F_z$ (N)")
ax2.set_ylabel(r"$(\mathrm{d}\tilde{F}_z/\mathrm{d}t)^2$ (N$^2$/s$^2$)")
ax1.grid(alpha=0.2)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
           fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "derivative.svg"), bbox_inches="tight")
plt.show()

# ---- Figure: snapshots of both events and zoom on event 1 ----
snap_s = SNAP_SAMP * dt
fig, (ax, az) = plt.subplots(1, 2, figsize=(7, 3.5), gridspec_kw={"width_ratios": [2, 1]})
fig.subplots_adjust(top=0.88, bottom=0.14, left=0.06, right=0.98, wspace=0.25)
lo, hi = T1 - 500, T2 + N_SNAPS * SNAP_SAMP + 300                       # 50 ms before t1 to 30 ms after window 2
for s in range(N_SNAPS):
    a = 0.20 if s % 2 else 0.08
    for ts, c in ((T1, C_EV1), (T2, C_EV2)):
        ax.axvspan(ts * dt + s * snap_s, ts * dt + (s + 1) * snap_s, color=c, alpha=a, lw=0, zorder=1)
ax.plot(t[lo:hi], lp[lo:hi], color=C_SIG, lw=0.8, zorder=3)
for ts in (T1, T2):
    ax.axvline(ts * dt, color="#111111", lw=0.5, ls="--", zorder=4)
ax.set_xlim(t[lo], t[hi])
ax.set_xlabel("Time (s)")
ax.set_ylabel(r"Force $\tilde{F}_z$ (N)")

n_zoom = 3                                                               # first three snapshots of event 1
t_ms   = np.arange(n_zoom * SNAP_SAMP) * dt * 1000
for s in range(n_zoom):
    az.axvspan(s * snap_s * 1000, (s + 1) * snap_s * 1000, color=C_EV1, alpha=0.20 if s % 2 else 0.08, lw=0)
az.plot(t_ms, lp[T1:T1 + n_zoom * SNAP_SAMP], color=C_SIG, lw=0.9, zorder=3)
az.axvline(0, color="#111111", lw=1.0, ls="--")
az.set_xlim(0, t_ms[-1] + dt * 1000)
az.set_xlabel("Time from detected event (ms)")
az.set_ylabel(r"Force $\tilde{F}_z$ (N)")
for a_ in (ax, az):
    a_.spines["top"].set_visible(False)
    a_.spines["right"].set_visible(False)
fig.savefig(os.path.join(FIG_DIR, "snapshots.svg"), bbox_inches="tight")
plt.show()