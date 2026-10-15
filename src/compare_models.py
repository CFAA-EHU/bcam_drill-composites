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
N_SNAPS   = 10
WIN_SAMP = N_SNAPS * SNAP_SAMP
THR       = 0.5
N_BOOT    = 500
SNAPS_REP = np.arange(0, N_SNAPS, 1)   # snaps reportados: 0,2,4,…,18
RNG       = np.random.default_rng(42)
dt        = 1 / 10000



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

def make_rows_conf(models, y, snaps_rep, thresholds=THRESHOLDS,
                   n_boot=N_BOOT, seed=0):
    """
    models : list of (nombre, P, P_lo, P_hi)
        P     : (N_SNAPS, n_events)  — media / estimación puntual
        P_lo  : (N_SNAPS, n_events) o None — límite inferior CI
        P_hi  : (N_SNAPS, n_events) o None — límite superior CI

    Regla de clasificación:
        Con intervalo → Al si P_lo >= thr, CFRP si P_hi <= 1-thr
        Sin intervalo → Al si P    >= thr, CFRP si P    <= 1-thr
    Accuracy siempre usa P (media).
    """
    rng  = np.random.default_rng(seed)
    rows = []

    for thr in thresholds:
        lo_thr = 1 - thr

        for s in snaps_rep:
            t_ms      = (s + 1) * 10
            earliness = (s + 1) / N_SNAPS

            for nombre, P, P_lo, P_hi in models:
                p_mean = P[s]
                valid  = np.isfinite(p_mean) & (p_mean >= 0)

                if P_lo is not None and P_hi is not None:
                    # Criterio intervalo: el CI entero debe cruzar el umbral
                    classified = valid & (
                        (P_lo[s] >= thr)      |   # lower bound ≥ τ → Al
                        (P_hi[s] <= lo_thr)       # upper bound ≤ 1-τ → CFRP
                    )
                else:
                    # Criterio puntual
                    classified = valid & ((p_mean >= thr) | (p_mean <= lo_thr))

                n_valid = valid.sum()
                n_cls   = classified.sum()
                if n_valid == 0 or n_cls == 0:
                    continue

                coverage = n_cls / n_valid
                y_c      = y[classified]
                p_c      = p_mean[classified]   # ← media, no lo
                y_pred   = (p_c >= 0.5).astype(int)
                acc      = (y_pred == y_c).mean()
                hm       = 2 * acc * (1 - earliness) / (acc + (1 - earliness) + 1e-15)

                auc = roc_auc_score(y_c, p_c) if len(np.unique(y_c)) >= 2 else np.nan

                acc_boots = []
                for _ in range(n_boot):
                    idx_b = rng.integers(0, n_cls, size=n_cls)
                    y_b, p_b = y_c[idx_b], p_c[idx_b]
                    acc_boots.append(((p_b >= 0.5).astype(int) == y_b).mean())
                acc_lo, acc_hi = np.nanpercentile(acc_boots, [2.5, 97.5])

                rows.append({
                    "Threshold" : thr,
                    "t (ms)"    : t_ms,
                    "Model"     : nombre,
                    "n_valid"   : int(n_valid),
                    "n_cls"     : int(n_cls),
                    "Coverage"  : round(coverage, 3),
                    "Accuracy"  : round(acc,      3),
                    "Acc_lo"    : round(acc_lo,   3),
                    "Acc_hi"    : round(acc_hi,   3),
                    "AUC"       : round(auc, 3) if not np.isnan(auc) else np.nan,
                    "HM"        : round(hm,       3),
                })

    return pd.DataFrame(rows)


#%%
# ==== Metrics DataFrame ====
# Load data
N_SNAPS = 20
dev  = np.load("probs_dev.npz")
hold = np.load("probs_hold.npz")

y_all    = dev["y"].astype(int)
idx_dev  = dev["idx_dev"]
idx_hold = hold["idx_hold"] 
y_dev    = y_all[idx_dev]
y_hold   = hold["y"].astype(int)


# Models
models_dev = [
    ("Freq  LR Raw",  dev["P_Fr"][:, idx_dev]),
    ("Bayes LR Raw",  dev["P_A"] [:, idx_dev]),
    ("Bayes LR IIR",  dev["P_Bp"][:, idx_dev]),
    ("MiniRocket Raw", dev["P_MR_raw"][:, idx_dev]),
    ("MiniRocket IIR",    dev["P_MR"][:, idx_dev]),
    ("TEASER Raw",    dev["P_TE"][:, idx_dev]),     
    ("TEASER IIR",    dev["P_TE_IIR"][:, idx_dev]), 
]

models_hold = [
    ("Freq  LR Raw",  hold["P_Fr"]),
    ("Bayes LR Raw",  hold["P_A"]),
    ("Bayes LR IIR",  hold["P_Bp"]),
    ("MiniRocket Raw", hold["P_MR_raw"]),
    ("MiniRocket IIR",    hold["P_MR"]),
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


plt.show()
# %%
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# === Metrics with different confidence thresholds ===
THRESHOLDS = [0.50, 0.85, 0.90, 0.95, 0.99]   # 0.50 = baseline
N_SNAPS    = 20
N_BOOT     = 500


# ── cargar probabilidades (ajusta según tu script) ────────────────────
pr_dev  = np.load("probs_dev.npz")
pr_hold = np.load("probs_hold.npz")


idx_dev  = pr_dev["idx_dev"]
y_dev    = pr_dev["y"][idx_dev].astype(int)
y_hold   = pr_hold["y"].astype(int)

# Tuplas: (nombre, P_mean, P_lo, P_hi)   ← None = sin intervalo

models_dev = [
    ("Freq LR Raw",    pr_dev["P_Fr"][:, idx_dev],
                       pr_dev["P_Fr_lo"][:, idx_dev], pr_dev["P_Fr_hi"][:, idx_dev]),
    ("Freq LR IIR",    pr_dev["P_Fi"][:, idx_dev],
                       pr_dev["P_Fi_lo"][:, idx_dev], pr_dev["P_Fi_hi"][:, idx_dev]),
    ("Bayes LR Raw",   pr_dev["P_A"][:, idx_dev],
                       pr_dev["P_A_lo"][:, idx_dev],  pr_dev["P_A_hi"][:, idx_dev]),
    ("Bayes LR IIR",   pr_dev["P_Bp"][:, idx_dev],
                       pr_dev["P_Bp_lo"][:, idx_dev], pr_dev["P_Bp_hi"][:, idx_dev]),
    ("MiniRocket Raw", pr_dev["P_MR_raw"][:, idx_dev], None, None),
    ("MiniRocket IIR", pr_dev["P_MR"][:, idx_dev],    None, None),
    ("TEASER Raw",     pr_dev["P_TE"][:, idx_dev],    None, None),
    ("TEASER IIR",     pr_dev["P_TE_IIR"][:, idx_dev], None, None),
]

models_hold = [
    ("Freq LR Raw",    pr_hold["P_Fr"],
                       pr_hold["P_Fr_lo"], pr_hold["P_Fr_hi"]),
    ("Freq LR IIR",    pr_hold["P_Fi"],
                       pr_hold["P_Fi_lo"], pr_hold["P_Fi_hi"]),
    ("Bayes LR Raw",   pr_hold["P_A"],
                       pr_hold["P_A_lo"],  pr_hold["P_A_hi"]),
    ("Bayes LR IIR",   pr_hold["P_Bp"],
                       pr_hold["P_Bp_lo"], pr_hold["P_Bp_hi"]),
    ("MiniRocket Raw", pr_hold["P_MR_raw"], None, None),
    ("MiniRocket IIR", pr_hold["P_MR"],    None, None),
    ("TEASER Raw",     pr_hold["P_TE"],    None, None),
    ("TEASER IIR",     pr_hold["P_TE_IIR"], None, None),
]

snaps_rep = list(range(10))   

df_dev  = make_rows_conf(models_dev,  y_dev,  snaps_rep)
df_hold = make_rows_conf(models_hold, y_hold, snaps_rep)
df_dev["Set"]  = "Dev"
df_hold["Set"] = "Hold"
df = pd.concat([df_dev, df_hold], ignore_index=True)

# ── resumen: mejor tiempo por modelo y umbral ─────────────────────────
# "mejor" = mayor HM con Coverage >= 0.5
summary = (
    df[df["Coverage"] >= 0.8]
    .sort_values("HM", ascending=False)
    .groupby(["Set", "Threshold", "Model"])
    .first()
    .reset_index()
    [["Set", "Threshold", "Model", "t (ms)",
      "Coverage", "Accuracy", "Acc_lo", "Acc_hi", "HM"]]
)

print(summary.to_string(index=False))
#df.to_csv("conf_threshold_analysis.csv", index=False)

#%%