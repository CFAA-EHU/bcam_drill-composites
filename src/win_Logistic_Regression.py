#%%
# ==== Import packages ====
import sys, time
from pathlib import Path

import numpy as np

import cmdstanpy
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import helper

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
matplotlib.use("TkAgg")

def _configure_cmdstan_from_env() -> None:
    """Ensure cmdstanpy can find CmdStan installed inside the active env."""
    import os
    if os.environ.get('CMDSTAN'):
        return

    cmdstan_candidate = Path(sys.executable).resolve().parent / 'cmdstan'
    if cmdstan_candidate.exists():
        cmdstanpy.set_cmdstan_path(str(cmdstan_candidate))


_configure_cmdstan_from_env()

#%%
# ==== Configuración ====
TOOLS_DEV = [2, 3, 4]
TOOL_HOLD = 5
N_SNAPS   = 60
N_DRAWS   = 500
C_FIXED   = 0.1
THR       = 0.5
N_BOOT    = 500
RNG       = np.random.default_rng(42)

#%%
# ==== Cargar datos ====
ev    = np.load("events.npz")
y     = ev["y"]; tool = ev["tool"]

feat  = np.load("features.npz")
X_raw = feat["X_raw"]   # (60, 1216, 3)
X_iir = feat["X_iir"]   # (60, 1216, 18)

# LOTO sobre dev
idx_dev = np.where(tool != TOOL_HOLD)[0]
y_dev   = y[idx_dev]
loto    = {g: {"tr": np.where((tool != g) & (tool != TOOL_HOLD))[0],
               "te": np.where(tool == g)[0]} for g in TOOLS_DEV}

# Mapa: índice global -> índice local en idx_dev
global_to_dev = {g: i for i, g in enumerate(idx_dev)}
def te_local(te_global):
    return np.array([global_to_dev[i] for i in te_global])

#%%
# ==== Stan model ====
def _bayes_fold(sm, X_tr, X_te, y_tr, n_draws=N_DRAWS):
    mu, sd      = X_tr.mean(0), X_tr.std(0) + 1e-8
    Xtr_z       = (X_tr - mu) / sd
    Xte_z       = (X_te - mu) / sd
    dat         = {"N": len(y_tr), "D": X_tr.shape[1],
                   "X": Xtr_z.tolist(), "y": y_tr.tolist()}
    opt         = sm.optimize(data=dat, jacobian=False, show_console=False)
    lap         = sm.laplace_sample(data=dat, mode=opt, draws=n_draws,
                                    jacobian=False, show_console=False)
    drw         = lap.draws_pd()
    Beta        = drw[[c for c in drw if c.startswith("beta[")]].values  # (n_draws, D)
    Alpha       = drw[[c for c in drw if c.startswith("alpha")]].values.ravel()  # (n_draws,)
    probs_draws = 1 / (1 + np.exp(-(Xte_z @ Beta.T + Alpha)))  # (n_te, n_draws)
    probs_mean  = probs_draws.mean(1).astype(np.float32)
    return probs_mean, probs_draws.astype(np.float32)

# ==== Helpers métricas ====
def _metrics(y, p):
    return (accuracy_score(y, p >= THR),
            roc_auc_score(y, p),
            f1_score(y, p >= THR))

def _boot_ci(y, p):
    n = len(y)
    acc_b, auc_b, f1_b = np.empty(N_BOOT), np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.sum() in (0, n):
            acc_b[i] = auc_b[i] = f1_b[i] = np.nan; continue
        acc_b[i] = accuracy_score(yb, pb >= THR)
        auc_b[i] = roc_auc_score(yb, pb)
        f1_b[i]  = f1_score(yb, pb >= THR)
    lo = lambda v: np.nanpercentile(v, 2.5)
    hi = lambda v: np.nanpercentile(v, 97.5)
    return lo(acc_b), hi(acc_b), lo(auc_b), hi(auc_b), lo(f1_b), hi(f1_b)

def _post_ci(y, draws):
    """draws: (n_dev, n_draws) — acumulado sobre folds."""
    acc_d, auc_d, f1_d = np.empty(N_DRAWS), np.empty(N_DRAWS), np.empty(N_DRAWS)
    for d in range(N_DRAWS):
        pd_ = draws[:, d]
        acc_d[d] = accuracy_score(y, pd_ >= THR)
        auc_d[d] = roc_auc_score(y, pd_)
        f1_d[d]  = f1_score(y, pd_ >= THR)
    lo = lambda v: np.percentile(v, 2.5)
    hi = lambda v: np.percentile(v, 97.5)
    return lo(acc_d), hi(acc_d), lo(auc_d), hi(auc_d), lo(f1_d), hi(f1_d)

def fmt_ci(pt, lo, hi):
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"


#%%
# ==== Arrays de salida ====
n_all = len(y)

# Predicciones medias (para visualización)
P_Ap_dev  = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
P_A_dev   = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
P_A_lo    = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
P_A_hi    = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
P_Bp_dev  = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
P_Bp_lo   = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
P_Bp_hi   = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)

# Tabla de métricas
SNAPS_REP = [0, 4, 9, 19, 29, 44, 59]
metric_rows = []

#%%

sm = cmdstanpy.CmdStanModel(stan_file="src/logit_dyn.stan")

# ==== LOTO principal ====
t0 = time.time()

for s in range(N_SNAPS):

    # Buffers de draws para CI posterior (acumulados sobre folds)
    draws_A  = np.full((len(y_dev), N_DRAWS), np.nan, dtype=np.float32)
    draws_Bp = np.full((len(y_dev), N_DRAWS), np.nan, dtype=np.float32)

    for g in TOOLS_DEV:
        tr, te    = loto[g]["tr"], loto[g]["te"]
        te_loc    = te_local(te)

        # ---- A' frecuentista ----
        clf = LogisticRegression(C=C_FIXED, max_iter=1000, random_state=42)
        clf.fit(X_raw[s, tr], y[tr])
        P_Ap_dev[s, te] = clf.predict_proba(X_raw[s, te])[:, 1]

        # ---- A bayesiano raw ----
        mn, drw = _bayes_fold(sm, X_raw[s, tr], X_raw[s, te], y[tr])
        P_A_dev[s, te]   = mn
        P_A_lo [s, te]   = np.percentile(drw, 2.5,  axis=1)
        P_A_hi [s, te]   = np.percentile(drw, 97.5, axis=1)
        draws_A[te_loc]  = drw

        # ---- B' bayesiano IIR ----
        mn, drw = _bayes_fold(sm, X_iir[s, tr], X_iir[s, te], y[tr])
        P_Bp_dev[s, te]   = mn
        P_Bp_lo [s, te]   = np.percentile(drw, 2.5,  axis=1)
        P_Bp_hi [s, te]   = np.percentile(drw, 97.5, axis=1)
        draws_Bp[te_loc]  = drw

    # ---- Métricas en snaps seleccionados ----
    if s in SNAPS_REP:
        t_ms = (s + 1) * 10

        p_Ap = P_Ap_dev[s, idx_dev]
        p_A  = P_A_dev [s, idx_dev]
        p_Bp = P_Bp_dev[s, idx_dev]

        # A' bootstrap
        acc, auc, f1 = _metrics(y_dev, p_Ap)
        al, ah, ul, uh, fl, fh = _boot_ci(y_dev, p_Ap)
        metric_rows.append({"t (ms)": t_ms, "Modelo": "A′  Freq.",
                             "ACC": fmt_ci(acc, al, ah),
                             "AUC": fmt_ci(auc, ul, uh),
                             "F1":  fmt_ci(f1,  fl, fh)})

        # A posterior CI
        acc, auc, f1 = _metrics(y_dev, p_A)
        al, ah, ul, uh, fl, fh = _post_ci(y_dev, draws_A)
        metric_rows.append({"t (ms)": t_ms, "Modelo": "A   Bayes",
                             "ACC": fmt_ci(acc, al, ah),
                             "AUC": fmt_ci(auc, ul, uh),
                             "F1":  fmt_ci(f1,  fl, fh)})

        # B' posterior CI
        acc, auc, f1 = _metrics(y_dev, p_Bp)
        al, ah, ul, uh, fl, fh = _post_ci(y_dev, draws_Bp)
        metric_rows.append({"t (ms)": t_ms, "Modelo": "B′  Bayes+IIR",
                             "ACC": fmt_ci(acc, al, ah),
                             "AUC": fmt_ci(auc, ul, uh),
                             "F1":  fmt_ci(f1,  fl, fh)})

    print(f"  snap {s:02d} ✓  ({time.time()-t0:.0f}s)")

#%%
# ==== Guardar resultados ====
np.savez("probs_dev.npz",
         P_Ap  = P_Ap_dev,
         P_A   = P_A_dev,  P_A_lo  = P_A_lo,  P_A_hi  = P_A_hi,
         P_Bp  = P_Bp_dev, P_Bp_lo = P_Bp_lo, P_Bp_hi = P_Bp_hi,
         y_dev = y_dev,    idx_dev = idx_dev)

# %%

