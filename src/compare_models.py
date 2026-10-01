#%%
# ==== Chunk: Métricas LOTO — ACC, AUC, F1 + Bootstrap (A') ====
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

# ---- Cargar predicciones dev ----
ev      = np.load("events.npz")
tool    = ev["tool"]
y       = ev["y"]

TOOL_HOLD = 5
idx_dev   = np.where(tool != TOOL_HOLD)[0]   # (912,)
y_dev     = y[idx_dev]

probs  = np.load("probs_dev.npz")
P_Ap   = probs["P_Ap"][:, idx_dev]    # slice aquí
P_A    = probs["P_A"][:, idx_dev]
P_Bp   = probs["P_Bp"][:, idx_dev]


# ---- Bootstrap CI para modelo A' ----
N_BOOT = 500
RNG    = np.random.default_rng(42)

def _boot(y, p, n_boot=N_BOOT, thr=0.8):
    n = len(y)
    acc_b = np.empty(n_boot)
    auc_b = np.empty(n_boot)
    f1_b  = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.sum() in (0, n):           # muestra degenerada
            acc_b[i] = auc_b[i] = f1_b[i] = np.nan
            continue
        acc_b[i] = accuracy_score(yb, pb >= thr)
        auc_b[i] = roc_auc_score(yb, pb)
        f1_b[i]  = f1_score(yb, pb >= thr)
    lo = lambda v: np.nanpercentile(v, 2.5)
    hi = lambda v: np.nanpercentile(v, 97.5)
    return lo(acc_b), hi(acc_b), lo(auc_b), hi(auc_b), lo(f1_b), hi(f1_b)

def _pt(y, p, thr=0.8):
    return (accuracy_score(y, p >= thr),
            roc_auc_score(y, p),
            f1_score(y, p >= thr))

# ---- Snaps a reportar ----
# 10, 50, 100, 200, 300, 450, 600 ms
SNAPS_REP = [0, 4, 9, 19, 29, 44, 59]

rows = []
for s in SNAPS_REP:
    t_ms = (s + 1) * 10

    # A'  frecuentista — punto + bootstrap CI
    acc, auc, f1 = _pt(y_dev, P_Ap[s])
    al, ah, ul, uh, fl, fh = _boot(y_dev, P_Ap[s])
    rows.append({"t (ms)": t_ms, "Modelo": "A′  Freq.",
                 "ACC": f"{acc:.3f} [{al:.3f}, {ah:.3f}]",
                 "AUC": f"{auc:.3f} [{ul:.3f}, {uh:.3f}]",
                 "F1":  f"{f1:.3f} [{fl:.3f}, {fh:.3f}]"})

    # A   bayesiano raw — punto
    acc, auc, f1 = _pt(y_dev, P_A[s])
    rows.append({"t (ms)": t_ms, "Modelo": "A   Bayes",
                 "ACC": f"{acc:.3f}", "AUC": f"{auc:.3f}", "F1": f"{f1:.3f}"})

    # B'  bayesiano IIR — punto
    acc, auc, f1 = _pt(y_dev, P_Bp[s])
    rows.append({"t (ms)": t_ms, "Modelo": "B′  Bayes+IIR",
                 "ACC": f"{acc:.3f}", "AUC": f"{auc:.3f}", "F1": f"{f1:.3f}"})

df = pd.DataFrame(rows)
print(df.to_string(index=False))

#
#%%
# ==== Chunk T5: Inferencia + Visualización ====
