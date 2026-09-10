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
deriv     = np.diff(signal)**2 / dt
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