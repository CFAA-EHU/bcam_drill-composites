# === Imports ===
import os
import numpy as np
import matplotlib.pyplot as plt

import helper
import plot_format  # noqa: F401  (figure style)

# === Data ===
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
FIG_DIR = os.path.join(ROOT, "images")
os.chdir(ROOT)                                     # helper reads data/raw and data/preprocessed relative to the root

TOOL         = 2
DEV_ONLY     = True                                # exclude the hold-out rows
HOLDOUT_ROWS = (0, 6)

data, dt, meta = helper.clean_data(helper.get_files("Kistler", TOOL), ["Fz"], return_meta=True)
data = data[:, 0] - data[:, 0, :5000].mean(axis=1, keepdims=True)            # remove the sensor offset
meta["row_pos"] = meta["row"].rank(method="dense").astype(int) - 1           # row position in drilling order
keep = ~meta["row_pos"].isin(HOLDOUT_ROWS).values if DEV_ONLY else np.ones(len(meta), bool)
data = data[keep]
print(f"Tool {TOOL}: {len(data)} holes" + (" (development rows only)" if DEV_ONLY else ""))

# === Constants & Setup ===
FS        = 1 / dt
F_MAX     = 700                                    # Hz, upper limit (last band ends at 610 Hz)
MATERIALS = {"a": "Aluminium", "c": "CFRP"}
COLORS    = {"a": "#1f77b4", "c": "#d62728"}
BANDS     = [(0, p["wp"]) if np.isscalar(p["wp"]) else tuple(p["wp"]) for p in helper.filt_pmts_]


# === Functions ===
def amp_spectrum_db(x, fs):
    """Hann-windowed amplitude spectrum (dB) of each row of x."""
    w    = np.hanning(x.shape[-1])
    X    = np.fft.rfft(x * w, axis=-1)
    freq = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    return freq, 20 * np.log10(2 * np.abs(X) / w.sum() + 1e-12)


# === Script ===
SPEC = {}
for mat in MATERIALS:
    i0, i1  = helper.cuts_[(TOOL, mat)]                                       # stable cutting zone
    seg     = data[:, i0:i1] - data[:, i0:i1].mean(axis=1, keepdims=True)    # remove the static thrust level
    freq, S = amp_spectrum_db(seg, FS)
    SPEC[mat] = S[:, freq <= F_MAX]
freq = freq[freq <= F_MAX]


# === Results ===
vmin = np.percentile(np.concatenate(list(SPEC.values())), 5)
vmax = np.percentile(np.concatenate(list(SPEC.values())), 99.5)

fig = plt.figure(figsize=(7.0, 6.0))
gs  = fig.add_gridspec(2, 2, height_ratios=[1.4, 1.0], hspace=0.35, wspace=0.08)
for j, mat in enumerate(MATERIALS):
    ax = fig.add_subplot(gs[0, j])
    im = ax.imshow(SPEC[mat], aspect="auto", origin="lower", cmap="viridis",
                   extent=[freq[0], freq[-1], 0, SPEC[mat].shape[0]], vmin=vmin, vmax=vmax)
    for lo, hi in BANDS:                                                      # band limits of the filter bank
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
fig.colorbar(im, ax=fig.axes, location="right", fraction=0.025, pad=0.02).set_label("Amplitude")

ax = fig.add_subplot(gs[1, :])
for lo, hi in BANDS:                                                          # shaded pass bands
    ax.axvspan(lo, hi, color="0.85", lw=0)
for mat in MATERIALS:                                                         # median and interquartile range
    q25, q50, q75 = np.percentile(SPEC[mat], [25, 50, 75], axis=0)
    ax.fill_between(freq, q25, q75, color=COLORS[mat], alpha=0.25, lw=0)
    ax.plot(freq, q50, color=COLORS[mat], lw=0.8, label=MATERIALS[mat])
ax.set_xlim(0, F_MAX)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude")
ax.legend(loc="upper right", frameon=False)

os.makedirs(FIG_DIR, exist_ok=True)
fig.savefig(os.path.join(FIG_DIR, f"F0_spectra_tool{TOOL}.svg"), bbox_inches="tight")
plt.show()