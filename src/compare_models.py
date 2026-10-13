#%%
# ==== Imports ====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics           import accuracy_score, roc_auc_score, f1_score
from scipy.special import expit

#%%
# ==== Setup ====
TOOLS     = [2, 3, 4, 5]
TOOLS_DEV = [2, 3, 4]
TOOL_HOLD = 5
SNAP_SAMP = 100
N_SNAPS   = 20
WIN_SAMP = N_SNAPS * SNAP_SAMP
THR       = 0.5
N_BOOT    = 500
SNAPS_REP = np.arange(0, N_SNAPS, 1)   # snaps reportados: 0,2,4,…,18
RNG       = np.random.default_rng(42)
dt        = 1 / 10000
TAU_LEVELS = [0.90, 0.95, 0.99]


# Factor for sampling size in build_features (raw and iir)
FACTOR_RAW = 10   
FACTOR_IIR =  5   

#%% 
# === Functions ====

def get_metrics(y, p, thr=0.5):
    if len(np.unique(y)) < 2 or np.ptp(p) < 1e-9:
        return accuracy_score(y, p >= thr), 0.5, f1_score(y, p >= thr)
    return (accuracy_score(y, p >= thr),
            roc_auc_score(y, p),
            f1_score(y, p >= thr))

def fmt(pt, lo, hi):
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"


def boot_ci(y, p, n_boot=500, thr=0.5, rng=None):
    rng = rng or np.random.default_rng(42)
    n   = len(y)
    acc_b = np.full(n_boot, np.nan)
    auc_b = np.full(n_boot, np.nan)
    f1_b  = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = rng.integers(0, n, n);  yb, pb = y[idx], p[idx]
        if yb.sum() in (0, n):
            continue
        acc_b[i] = accuracy_score(yb, pb >= thr)
        auc_b[i] = roc_auc_score(yb, pb)
        f1_b[i]  = f1_score(yb, pb >= thr)
    lo = lambda v: np.nanpercentile(v, 2.5)
    hi = lambda v: np.nanpercentile(v, 97.5)
    return lo(acc_b), hi(acc_b), lo(auc_b), hi(auc_b), lo(f1_b), hi(f1_b)

def post_ci(y, draws, thr=0.5):
    n_draws = draws.shape[1]
    acc_d = np.full(n_draws, np.nan)
    auc_d = np.full(n_draws, np.nan)
    f1_d  = np.full(n_draws, np.nan)
    for d in range(n_draws):
        pd_ = draws[:, d]
        if np.any(~np.isfinite(pd_)) or pd_.max() - pd_.min() < 1e-9:
            continue
        acc_d[d] = accuracy_score(y, pd_ >= thr)
        auc_d[d] = roc_auc_score(y, pd_)
        f1_d[d]  = f1_score(y, pd_ >= thr)
    lo = lambda v: np.nanpercentile(v, 2.5)
    hi = lambda v: np.nanpercentile(v, 97.5)
    return lo(acc_d), hi(acc_d), lo(auc_d), hi(auc_d), lo(f1_d), hi(f1_d)


def metrics_ci(y, p, B=500, thr=0.5, seed=0):
    rng  = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        i  = rng.integers(0, len(y), len(y))   # un solo índice por iteración
        yb = y[i];  pb = p[i]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        rows.append([accuracy_score(yb, pb >= thr),
                     roc_auc_score(yb, pb),
                     f1_score(yb, pb >= thr)])
    bs = np.array(rows) if rows else np.full((1, 3), np.nan)
    pt = [accuracy_score(y, p >= thr), roc_auc_score(y, p), f1_score(y, p >= thr)]
    return pt, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


# Function for create data-frame
def make_rows(models, y, snaps_rep, N_SNAPS, thr=THR, n_boot=N_BOOT, seed=0):
    rng  = np.random.default_rng(seed)
    rows = []
    for s in snaps_rep:
        t_ms      = (s + 1) * 10
        earliness = (s + 1) / N_SNAPS
        for nombre, P in models:
            p_arr = P[s]
            ok    = np.isfinite(p_arr)
            if ok.sum() == 0 or len(np.unique(y[ok])) < 2:
                continue
            y_ok = y[ok];  p_ok = p_arr[ok]
            acc, auc, f1 = get_metrics(y_ok, p_ok, thr)
            hm  = 2 * acc * (1 - earliness) / (acc + (1 - earliness) + 1e-15)
            al, ah, ul, uh, fl, fh = boot_ci(y_ok, p_ok, n_boot, thr, rng)
            rows.append({"t (ms)": t_ms, "Model": nombre,
                         "ACC": fmt(acc, al, ah),
                         "AUC": fmt(auc, ul, uh),
                         "F1" : fmt(f1,  fl, fh),
                         "HM" : f"{hm:.3f}"})
    return rows



#%%
# ==== Metrics DataFrame ====
# Load data
dev  = np.load("probs_dev.npz")
hold = np.load("probs_hold.npz")

y_all    = dev["y"].astype(int)
idx_dev  = dev["idx_dev"]
idx_hold = hold["idx_hold"] 
y_dev    = y_all[idx_dev]
y_hold   = hold["y"].astype(int)

# Verificación rápida antes de las tablas
print(f"Dev  — eventos: {len(y_dev)}  Al:{(y_dev==1).sum()}  CFRP:{(y_dev==0).sum()}")
print(f"Hold — eventos: {len(y_hold)}  Al:{(y_hold==1).sum()}  CFRP:{(y_hold==0).sum()}")

# Models
models_dev = [
    ("Freq  LR Raw",  dev["P_Fr"][:, idx_dev]),
    ("Bayes LR Raw",  dev["P_A"] [:, idx_dev]),
    ("Bayes LR IIR",  dev["P_Bp"][:, idx_dev]),
    ("MiniRocket",    dev["P_MR"][:, idx_dev]),
    ("TEASER Raw",    dev["P_TE"][:, idx_dev]),     
    ("TEASER IIR",    dev["P_TE_IIR"][:, idx_dev]), 
]

models_hold = [
    ("Freq  LR Raw",  hold["P_Fr"]),
    ("Bayes LR Raw",  hold["P_A"]),
    ("Bayes LR IIR",  hold["P_Bp"]),
    ("MiniRocket",    hold["P_MR"]),
    ("TEASER Raw",    hold["P_TE"]),                 
    ("TEASER IIR",    hold["P_TE_IIR"]),             
]

dev_rows  = make_rows(models_dev,  y_dev,  SNAPS_REP, N_SNAPS)
hold_rows = make_rows(models_hold, y_hold, SNAPS_REP, N_SNAPS)

print("\n═══ Métricas LOTO — dev set (Tools 2,3,4) ═══")
print(pd.DataFrame(dev_rows).to_string(index=False))

print("\n═══ Métricas Holdout — Tool 5 ═══")
print(pd.DataFrame(hold_rows).to_string(index=False))

#%%# ── Máscaras de segundo contacto dentro de cada conjunto ──────────────────
entry_mat = {2: 0, 3: 1, 4: 1, 5: 0}   # 0=CFRP, 1=Al
ev    = np.load("events.npz")
n_all   = len(ev["y"])
y = ev["y"].astype(np.int8)
tool_id = ev["tool"].astype(np.int8)

contact_order = np.zeros(n_all, dtype=np.int8)   # 1=primer, 2=segundo


for g in TOOLS:
    idx_g = np.where(tool_id == g)[0]
    contact_order[idx_g[0::2]] = 1   # primeros contactos de la herramienta g
    contact_order[idx_g[1::2]] = 2   # segundos contactos

# Verificación: ¿los labels coinciden con la estructura esperada?
for g in TOOLS:
    idx_1 = np.where((tool_id == g) & (contact_order == 1))[0]
    idx_2 = np.where((tool_id == g) & (contact_order == 2))[0]
    print(f"Tool {g}  primer={np.unique(y[idx_1])}  segundo={np.unique(y[idx_2])}")

mask_2nd_dev  = contact_order[idx_dev]  == 2   # bool, len = n_dev
mask_2nd_hold = contact_order[idx_hold] == 2   # bool, len = n_hold

y_2nd_dev  = y_dev[mask_2nd_dev]
y_2nd_hold = y_hold[mask_2nd_hold]

print(f"Dev  2nd — Al:{(y_2nd_dev==1).sum()}  CFRP:{(y_2nd_dev==0).sum()}")
print(f"Hold 2nd — Al:{(y_2nd_hold==1).sum()}  CFRP:{(y_2nd_hold==0).sum()}")

# ── Modelos filtrados al segundo contacto ─────────────────────────────────
# models_dev ya tiene shape (N_SNAPS, n_dev) — filtramos columnas
models_2nd_dev = [
    (nombre, P[:, mask_2nd_dev]) for nombre, P in models_dev
]
models_2nd_hold = [
    (nombre, P[:, mask_2nd_hold]) for nombre, P in models_hold
]

# ── Métricas solo primeros 10 snaps ───────────────────────────────────────
SNAPS_10 = np.arange(0, 10)

rows_2nd_dev  = make_rows(models_2nd_dev,  y_2nd_dev,  SNAPS_10, N_SNAPS)
rows_2nd_hold = make_rows(models_2nd_hold, y_2nd_hold, SNAPS_10, N_SNAPS)

print("\n═══ Dev — 2º contacto (t ≤ 100 ms) ═══")
print(pd.DataFrame(rows_2nd_dev).to_string(index=False))

print("\n═══ Hold — 2º contacto (t ≤ 100 ms) ═══")
print(pd.DataFrame(rows_2nd_hold).to_string(index=False))


#%%
# ==== Plot Results ====
ev    = np.load("events.npz")
pr    = np.load("probs_dev.npz")
y = ev['y'].astype(int)

y_dev = pr["y_dev"].astype(int)
idx   = pr["idx_dev"]
PROBS = {
    "Freq LR Raw" : pr["P_Fr"],
    "Bayes LR Raw": pr["P_A"],
    "Bayes LR IIR": pr["P_Bp"],
    "MiniRocket"  : pr["P_MR"],
}
T = np.arange(1, pr["P_Fr"].shape[0] + 1) * SNAP_SAMP / 10_000 * 1000  # [10…300] ms


R = {}
for name, P in PROBS.items():
    snaps = []
    for s in range(len(T)):
        p_s = P[s, idx]
        ok  = np.isfinite(p_s)
        if ok.sum() == 0 or len(np.unique(y_dev[ok])) < 2:
            snaps.append(([np.nan]*3, [np.nan]*3, [np.nan]*3))
        else:
            snaps.append(metrics_ci(y_dev[ok], p_s[ok]))
    R[name] = snaps


C = {
    "Freq LR Raw" : "#2a78d6",
    "Bayes LR Raw": "#eb6834",
    "Bayes LR IIR": "#1baf7a",
    "MiniRocket"  : "#eda100",
}

ev_idx = np.where((ev["tool"] == 2) & (ev["hole"] == 0))[0]
fz     = ev["raw"][ev_idx[0]] if len(ev_idx) > 0 else np.zeros(len(T) * SNAP_SAMP)
tfz    = np.arange(len(fz)) / 10_000 * 1000    # 0 … 299.9 ms  ← corregido

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for ax, (ki, yt, yl) in zip(axes, [(0,"ACC",(0.1,.92)),
                                    (1,"AUC",(0.1,.95)),
                                    (2,"F1", (0.0,.92))]):
    fzn = yl[0] + (fz - fz.min()) / (fz.max() - fz.min() + 1e-12) * (yl[1] - yl[0])
    ax.fill_between(tfz, yl[0], fzn, color="#999", alpha=0.12, lw=0)
    ax.plot(tfz, fzn, color="#888", lw=0.7, alpha=0.3)

    for name, rv in R.items():
        pt = np.array([r[0][ki] for r in rv])
        lo = np.array([r[1][ki] for r in rv])
        hi = np.array([r[2][ki] for r in rv])
        ax.fill_between(T, lo, hi, color=C[name], alpha=0.20, lw=0)
        ax.plot(T, pt, color=C[name], lw=2, label=name)

    ax.axvline(90,  color="#444", lw=0.9, ls="--", alpha=0.5)
    ax.axvline(200, color="#b00", lw=0.9, ls="--", alpha=0.5)
    ax.axhline(0.5, color="#ccc", lw=0.6, ls=":")
    ax.set(ylim=yl, ylabel=yt)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].legend(loc="lower right", ncol=2, fontsize=8, frameon=False)
axes[-1].set_xlabel("t* + t (ms)")
axes[-1].set_xticks(T[::2])
fig.suptitle("ETSC · Dev LOTO T2–T4", fontweight="bold")
fig.tight_layout()
# fig.savefig("ETSC_figure.pdf", dpi=300, bbox_inches="tight")
plt.show()
# %%
def make_rows_2nd_per_tool(models_dev, models_hold,
                            y_dev, y_hold,
                            tool_id, idx_dev, idx_hold,
                            contact_order, snaps_rep, thr=THR):
    rows = []

    # ── Dev: Tools 2, 3, 4 ──────────────────────────────────────────────
    for g in TOOLS_DEV:
        mask = (tool_id[idx_dev] == g) & (contact_order[idx_dev] == 2)
        y_g  = y_dev[mask]
        if len(y_g) == 0:
            continue
        mat = "Al" if y_g[0] == 1 else "CFRP"

        for s in snaps_rep:
            t_ms = (s + 1) * 10
            for nombre, P in models_dev:
                p_g = P[s][mask]
                ok  = np.isfinite(p_g) & (p_g >= 0)
                if ok.sum() == 0:
                    continue
                p_ok = p_g[ok]
                rec  = (p_ok >= thr).mean() if y_g[0] == 1 else (p_ok < thr).mean()
                rows.append({"Set": "Dev", "Tool": g, "2nd_mat": mat,
                             "t (ms)": t_ms, "Model": nombre,
                             "n": int(ok.sum()),
                             "Recall": f"{rec:.3f}",
                             "p_mean": f"{p_ok.mean():.3f}"})

    # ── Holdout: Tool 5 ─────────────────────────────────────────────────
    mask_h = contact_order[idx_hold] == 2
    y_h2   = y_hold[mask_h]
    if len(y_h2) > 0:
        mat = "Al" if y_h2[0] == 1 else "CFRP"
        for s in snaps_rep:
            t_ms = (s + 1) * 10
            for nombre, P in models_hold:
                p_g = P[s][mask_h]
                ok  = np.isfinite(p_g) & (p_g >= 0)
                if ok.sum() == 0:
                    continue
                p_ok = p_g[ok]
                rec  = (p_ok >= thr).mean() if y_h2[0] == 1 else (p_ok < thr).mean()
                rows.append({"Set": "Hold", "Tool": 5, "2nd_mat": mat,
                             "t (ms)": t_ms, "Model": nombre,
                             "n": int(ok.sum()),
                             "Recall": f"{rec:.3f}",
                             "p_mean": f"{p_ok.mean():.3f}"})

    return rows

SNAPS_10 = np.arange(0, 10)
df_2nd = pd.DataFrame(
    make_rows_2nd_per_tool(models_dev, models_hold,
                           y_dev, y_hold,
                           tool_id, idx_dev, idx_hold,
                           contact_order, SNAPS_10)
)
print(df_2nd.to_string(index=False))