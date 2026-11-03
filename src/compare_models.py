#%%
# === Imports ===
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import plot_format  # noqa: F401

# === Constants ===

N_SNAPS    = 20
EVAL_SNAPS = [4, 9, 14, 19]
EVAL_MS    = [50, 100, 150, 200]
ALL_MS     = [(s + 1) * 10 for s in range(N_SNAPS)]   # [10, 20, …, 200]
TAU_BARS   = 0.75    # Fig 1 y 2
TAU_LINES  = 0.95    # Fig 3 — cambia aquí para explorar
BAR_W      = 0.15

COLORS = {
    "Freq LR":    "#0072B2",
    "Bayes LR":   "#E69F00",
    "MiniRocket": "#009E73",
    "TEASER":     "#D55E00",
}
MARKERS = {
    "Freq LR":    "o",
    "Bayes LR":   "s",
    "MiniRocket": "^",
    "TEASER":     "D",
}
MODELS_ORDER = ["Freq LR", "Bayes LR", "MiniRocket", "TEASER"]

KEY_DEV = [
    ("Freq LR",    "Raw", "P_Fr",      "P_Fr_lo",      "P_Fr_hi",      None       ),
    ("Freq LR",    "IIR", "P_Fi",      "P_Fi_lo",      "P_Fi_hi",      None       ),
    ("Bayes LR",   "Raw", "P_A",       "P_A_lo",       "P_A_hi",       None       ),
    ("Bayes LR",   "IIR", "P_Bp",      "P_Bp_lo",      "P_Bp_hi",      None       ),
    ("MiniRocket", "Raw", "P_MR_raw",  "P_MR_raw_lo",  "P_MR_raw_hi",  None       ),
    ("MiniRocket", "IIR", "P_MR",      "P_MR_lo",      "P_MR_hi",      None       ),
    ("TEASER",     "Raw", "P_TE",      None,            None,           "D_TE"     ),
    ("TEASER",     "IIR", "P_TE_IRR",  None,            None,           "D_TE_IRR" ),
]
KEY_HOLD = [
    ("Freq LR",    "Raw", "Ph_Fr",      "Ph_Fr_lo",      "Ph_Fr_hi",      None          ),
    ("Freq LR",    "IIR", "Ph_Fi",      "Ph_Fi_lo",      "Ph_Fi_hi",      None          ),
    ("Bayes LR",   "Raw", "Ph_A",       "Ph_A_lo",       "Ph_A_hi",       None          ),
    ("Bayes LR",   "IIR", "Ph_Bp",      "Ph_Bp_lo",      "Ph_Bp_hi",      None          ),
    ("MiniRocket", "Raw", "Ph_MR_raw",  "Ph_MR_raw_lo",  "Ph_MR_raw_hi",  None          ),
    ("MiniRocket", "IIR", "Ph_MR",      "Ph_MR_lo",      "Ph_MR_hi",      None          ),
    ("TEASER",     "Raw", "P_TE_h",     None,            None,            "D_TE_h"      ),
    ("TEASER",     "IIR", "P_TE_IRR_h", None,            None,            "D_TE_IRR_h"  ),
]

METRIC_IDX = {"acc": (0, 1, 2), "hm": (3, 4, 5), "cov": (6, 6, 6)}
YLIMS      = {"acc": (0, 108),  "hm": (0, 108),  "cov": (0, 108) }

# ==== Functions ====

def extract(all_, key, idx, n):
    arr = all_[key]
    ax  = 1 if arr.ndim == 2 else 0
    return arr if arr.shape[ax] == n else (arr[:, idx] if arr.ndim == 2 else arr[idx])

def first_decision(P, tau):
    committed = np.maximum(P, 1.0 - P) >= tau
    D = np.argmax(committed, axis=0)
    D[~committed.any(axis=0)] = N_SNAPS - 1
    return D


def acc_point(P_snap, y, D, s):
    mask = D <= s
    if not mask.any():
        return np.nan
    Pc, yc = P_snap[mask], y[mask]
    v = np.isfinite(Pc)
    return ((Pc[v] >= 0.5).astype(int) == yc[v]).mean() if v.any() else np.nan

def acc_bounds(P_snap, Plo, Phi, y, D, s):
    mask = D <= s
    if not mask.any():
        return np.nan, np.nan
    yv = y[mask]; Pv = P_snap[mask]
    lo = Plo[mask]; hi = Phi[mask]
    v  = np.isfinite(Pv)
    if not v.any():
        return np.nan, np.nan
    yv, lo, hi = yv[v], lo[v], hi[v]
    return (((np.where(yv==1, lo, hi) >= 0.5).astype(int) == yv).mean(),
            ((np.where(yv==1, hi, lo) >= 0.5).astype(int) == yv).mean())

def hm(acc, s):
    if np.isnan(acc): return np.nan
    eps = (s + 1) / N_SNAPS
    d   = acc + (1.0 - eps)
    return 2.0 * acc * (1.0 - eps) / d if d > 0 else 0.0


def compute_all(all_, key_list, idx, y, tau):
    n, out = len(idx), {}
    for model, repr_, k_P, k_lo, k_hi, k_D in key_list:
        if k_P not in all_: continue
        P      = extract(all_, k_P, idx, n)
        has_ci = k_lo is not None and k_lo in all_
        if has_ci:
            Plo = extract(all_, k_lo, idx, n)
            Phi = extract(all_, k_hi, idx, n)
        D = (extract(all_, k_D, idx, n) if (k_D and k_D in all_)
             else first_decision(P, tau))
        for s in range(N_SNAPS):
            acc        = acc_point(P[s], y, D, s)
            a_lo, a_hi = acc_bounds(P[s], Plo[s], Phi[s], y, D, s) if has_ci else (np.nan, np.nan)
            cov        = (D <= s).mean()
            out[(model, repr_, s)] = (acc, a_lo, a_hi,
                                      hm(acc, s), hm(a_lo, s), hm(a_hi, s), cov)
    return out


def get_series(data, model, repr_, snaps, metric):
    i_mid, i_lo, i_hi = METRIC_IDX[metric]
    pull = lambda i: np.array([data.get((model, repr_, s), (np.nan,)*7)[i] * 100
                                for s in snaps])
    return pull(i_mid), pull(i_lo), pull(i_hi)

YLABELS = {
    "acc": r"Accuracy (\%)",
    "hm":  r"Harmonic Mean (\%)",
    "cov": r"Coverage (\%)",
}

REPR_TITLES = {"Raw": "Raw Signal", "IIR": "IIR Filtered Signal"}

def _style_ax(ax, x_vals, x_labels, metric):
    ax.set_xticks(x_vals)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(*YLIMS[metric])
    if metric == "cov":
        ax.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, zorder=0)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def fig_bars(data, eval_snaps, eval_ms):
    offsets = (np.arange(len(MODELS_ORDER)) - (len(MODELS_ORDER) - 1) / 2) * BAR_W
    x_pos   = np.arange(len(eval_snaps), dtype=float)

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey="row",
                             gridspec_kw={"hspace": 0.40, "wspace": 0.10})

    for col, repr_ in enumerate(["Raw", "IIR"]):
        axes[0, col].set_title(REPR_TITLES.get(repr_, repr_), fontsize=10, fontweight="bold", pad=6)
        for row, metric in enumerate(["acc", "hm", "cov"]):
            ax = axes[row, col]
            for m_i, model in enumerate(MODELS_ORDER):
                vals, vlo, vhi = get_series(data, model, repr_, eval_snaps, metric)
                x, color = x_pos + offsets[m_i], COLORS[model]
                if model == "TEASER":
                    ax.plot(x, vals, marker=MARKERS[model], color=color,
                            linestyle="none", markersize=7,
                            markeredgecolor="black", markeredgewidth=0.6, zorder=4)
                else:
                    ax.bar(x, vals, width=BAR_W * 0.88, color=color,
                           alpha=0.82, edgecolor=color, linewidth=0.7, zorder=3)
                    if metric != "cov":
                        ok = np.isfinite(vlo) & np.isfinite(vhi)
                        if ok.any():
                            ax.errorbar(x[ok], vals[ok],
                                        yerr=[vals[ok]-vlo[ok], vhi[ok]-vals[ok]],
                                        fmt="none", color="black",
                                        capsize=3, capthick=0.8, elinewidth=0.8, zorder=5)
            _style_ax(ax, x_pos, [str(ms) for ms in eval_ms], metric)
            ax.set_xlim(-0.5, len(eval_snaps) - 0.5)

            if col == 0:
                ax.set_ylabel(YLABELS[metric])
            if row == 2:
                ax.set_xlabel("Time (ms)")

    handles = ([mpatches.Patch(color=COLORS[m], alpha=0.82, label=m)
                for m in ["Freq LR", "Bayes LR", "MiniRocket"]] +
               [Line2D([0],[0], marker=MARKERS["TEASER"], color="w",
                       markerfacecolor=COLORS["TEASER"], markeredgecolor="black",
                       markersize=8, label="TEASER"),
                Line2D([0],[0], color="black", linewidth=0.9, label="Worst/best-case CI")])
    fig.legend(handles=handles, loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


def fig_lines(data, all_ms, truncate_hm=True):
    all_snaps = list(range(N_SNAPS))
    ms        = np.array(all_ms)

    snaps_hm = list(range(N_SNAPS - 1)) if truncate_hm else all_snaps
    ms_hm    = ms[:-1]                  if truncate_hm else ms

    SNAP_DATA = {"acc": (all_snaps, ms), "hm": (snaps_hm, ms_hm), "cov": (all_snaps, ms)}
    YLIMS_L   = {"acc": (0, 105),       "hm": (0, 100),           "cov": (0, 105)}

    fig, axes = plt.subplots(3, 2, figsize=(10, 8.5), sharey="row",
                             gridspec_kw={"hspace": 0.38, "wspace": 0.10})

    for col, repr_ in enumerate(["Raw", "IIR"]):
        ls_repr = "--" if repr_ == "Raw" else "-"
        axes[0, col].set_title(REPR_TITLES.get(repr_, repr_), fontsize=10, fontweight="bold", pad=6)
        for row, metric in enumerate(["acc", "hm", "cov"]):
            ax            = axes[row, col]
            snaps_m, ms_m = SNAP_DATA[metric]

            tick_ms = [t for t in ms_m if t % 20 == 0]
            for t in tick_ms:
                ax.axvline(t, color="gray", linestyle=":",
                           linewidth=0.7, alpha=0.5, zorder=0)

            for model in MODELS_ORDER:
                color = COLORS[model]
                vals, _, _ = get_series(data, model, repr_, snaps_m, metric)
                ax.plot(ms_m, vals,
                        color=color, linestyle=ls_repr, linewidth=1.8,
                        zorder=4 if model == "TEASER" else 3)

            ax.set_xticks(tick_ms)
            ax.set_xticklabels([str(t) for t in tick_ms], rotation=90, ha="center")
            ax.set_xlim(ms_m[0] - 5, ms_m[-1] + 5)
            ax.set_ylim(*YLIMS_L[metric])

            if metric == "cov":
                ax.axhline(100, color="gray", linestyle="--",
                           linewidth=0.8, alpha=0.6, zorder=0)
            ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)

            if col == 0:
                ax.set_ylabel(YLABELS[metric])
            if row == 2:
                ax.set_xlabel("Time (ms)")

    handles = ([Line2D([0],[0], color=COLORS[m], linewidth=1.6,
                       linestyle="-", label=m)
                for m in ["Freq LR", "Bayes LR", "MiniRocket"]] +
               [Line2D([0],[0], color=COLORS["TEASER"], linewidth=1.6,
                       linestyle="-", label="TEASER")])
    fig.legend(handles=handles, loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=12)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig

# ==== Make figures ====

all_     = dict(np.load("probs_all.npz"))
idx_dev  = all_["idx_dev"].astype(int)
y_all    = all_["y"].astype(int)
y_hold   = all_["y_hold"].astype(int)
idx_hold = np.arange(len(y_hold))

data_dev   = compute_all(all_, KEY_DEV,  idx_dev,  y_all[idx_dev], TAU_BARS)
data_hold  = compute_all(all_, KEY_HOLD, idx_hold, y_hold,          TAU_BARS)
data_lines = compute_all(all_, KEY_HOLD, idx_hold, y_hold,          TAU_LINES)
data_lines_2 = compute_all(all_, KEY_HOLD, idx_hold, y_hold,          0.99)

img_dir = os.path.join(os.getcwd(), 'images')

fig1 = fig_bars(data_dev,   EVAL_SNAPS, EVAL_MS)
fig1.savefig(os.path.join(img_dir, "fig_development.svg"),   bbox_inches="tight")

fig2 = fig_bars(data_hold,  EVAL_SNAPS, EVAL_MS)
fig2.savefig(os.path.join(img_dir, "fig_holdout.svg"),  bbox_inches="tight")

fig3 = fig_lines(data_lines, ALL_MS, truncate_hm=True)
fig3.savefig(os.path.join(img_dir, "fig_model_comparison_95.svg"), bbox_inches="tight")

fig4 = fig_lines(data_lines_2, ALL_MS, truncate_hm=True)
fig4.savefig(os.path.join(img_dir, "fig_model_comparison_99.svg"), bbox_inches="tight")

plt.show()
