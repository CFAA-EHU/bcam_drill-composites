#%%
# ==== Import packages ====
import sys, time, json
from pathlib import Path

import numpy as np

import cmdstanpy
import matplotlib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import pandas as pd
import helper


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.decomposition import PCA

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
# === Functions ====

# Create data set
def build_events(t_star1, t_star2, entry_material, tools):
    label_map = {'a': 1, 'c': 0}
    y_list, tool_list, hole_list, ev_list, tstar_list = [], [], [], [], []
    for tool in tools:
        mat1 = entry_material[tool]
        mat2 = 'a' if mat1 == 'c' else 'c'
        for h in range(len(t_star1[tool])):
            for t_star, mat, ev in [(t_star1[tool][h], mat1, 1),
                                     (t_star2[tool][h], mat2, 2)]:
                if t_star < 0:
                    continue
                y_list.append(label_map[mat])
                tool_list.append(tool)
                hole_list.append(h)
                ev_list.append(ev)
                tstar_list.append(int(t_star))
    return (np.array(y_list,    dtype=np.int8),
            np.array(tool_list, dtype=np.int8),
            np.array(hole_list, dtype=np.int16),
            np.array(ev_list,   dtype=np.int8),
            np.array(tstar_list, dtype=np.int32))


# Get regression features
def four_stats(x, dt):
    """[mean, std, slope] de un segmento 1D."""
    n  = len(x)
    t  = np.arange(n, dtype=np.float32) * dt
    tc = t - t.mean()
    mu    = x.mean()
    sigma = x.std()
    slope = float((tc * (x - mu)).sum() / ((tc * tc).sum() + 1e-12))
    return np.array([mu, sigma, slope], dtype=np.float32)

# Build features for all events
def build_features(features_tools, tool_id, hole_id, tstar,
                   n_snaps=20, snap_samp=100, win_samp=None,
                   dt=1/10_000, max_delay=65):
 
    if win_samp is None:
        win_samp = n_snaps * snap_samp          # 20 * 100 = 2000
    assert win_samp >= n_snaps * snap_samp, (
        f"win_samp={win_samp} < n_snaps*snap_samp={n_snaps*snap_samp}: "
        "los snaps finales quedarán truncados."
    )

    n_ev  = len(tstar)
    X_raw = np.full((n_snaps, n_ev,  3), np.nan, dtype=np.float32)
    X_iir = np.full((n_snaps, n_ev, 18), np.nan, dtype=np.float32)

    for i in range(n_ev):
        tool = int(tool_id[i])
        h    = int(hole_id[i])
        ts   = int(tstar[i]) - max_delay
        n_ts = features_tools[tool].shape[2]

        if ts < 0 or ts + win_samp > n_ts:
            continue

        win = features_tools[tool][h, :, ts:ts + win_samp]  # (6, 2000)

        for s in range(n_snaps):
            end = (s + 1) * snap_samp            # 100, 200, …, 2000
            X_raw[s, i] = four_stats(win[0, :end], dt)
            X_iir[s, i] = np.concatenate([four_stats(win[ch, :end], dt)
                                           for ch in range(6)])
    return X_raw, X_iir


# Fit models
def bayes_fold(sm, X_tr, X_te, y_tr, n_draws=500):
    mu, sd  = X_tr.mean(0), X_tr.std(0) + 1e-8
    Xtr_z   = (X_tr - mu) / sd
    Xte_z   = (X_te - mu) / sd
    dat     = {"N": len(y_tr), "D": X_tr.shape[1],
               "X": Xtr_z.tolist(), "y": y_tr.tolist()}

    opt = sm.optimize(data=dat, jacobian=True, show_console=False)
    lap = sm.laplace_sample(data=dat, mode=opt, draws=n_draws,
                            jacobian=True, show_console=False)
    drw   = lap.draws_pd()
    Beta  = drw[[c for c in drw if c.startswith("beta[")]].values
    Alpha = drw[[c for c in drw if c.startswith("alpha")]].values.ravel()

    # Filtrar draws con valores no finitos
    valid = np.isfinite(Beta).all(axis=1) & np.isfinite(Alpha)
    n_ok  = valid.sum()
    if n_ok == 0:
        # Laplace completamente degenerado → prior predictivo (p=0.5)
        p_const = np.full(len(Xte_z), 0.5, dtype=np.float32)
        p_draws = np.full((len(Xte_z), n_draws), 0.5, dtype=np.float32)
        return p_const, p_draws

    if n_ok < n_draws:
        # Resamplear los válidos para mantener la forma (n_test, n_draws)
        idx    = np.random.choice(np.where(valid)[0], size=n_draws, replace=True)
        Beta   = Beta[idx]
        Alpha  = Alpha[idx]
    else:
        Beta  = Beta[valid]
        Alpha = Alpha[valid]

    p_draws = 1 / (1 + np.exp(-(Xte_z @ Beta.T + Alpha)))  # (n_test, n_draws)
    return p_draws.mean(1).astype(np.float32), p_draws.astype(np.float32)


# Metrics
def get_metrics(y, p, thr=0.5):
    return (accuracy_score(y, p >= thr),
            roc_auc_score(y, p),
            f1_score(y, p >= thr))

def post_ci(y, draws, thr=0.5):
    
    n_draws = draws.shape[1]
    acc_d = np.full(n_draws, np.nan)
    auc_d = np.full(n_draws, np.nan)
    f1_d  = np.full(n_draws, np.nan)

    for d in range(n_draws):
        pd_ = draws[:, d]
        # Descartar draws degenerados (NaN, Inf, o predicción constante)
        if (np.any(~np.isfinite(pd_)) or
                pd_.max() - pd_.min() < 1e-9):
            continue
        acc_d[d] = accuracy_score(y, pd_ >= thr)
        auc_d[d] = roc_auc_score(y, pd_)
        f1_d[d]  = f1_score(y, pd_ >= thr)

    lo = lambda v: np.nanpercentile(v, 2.5)
    hi = lambda v: np.nanpercentile(v, 97.5)
    return lo(acc_d), hi(acc_d), lo(auc_d), hi(auc_d), lo(f1_d), hi(f1_d)

def post_ci(y, draws, thr=0.5):
    n_draws = draws.shape[1]
    acc_d, auc_d, f1_d = np.empty(n_draws), np.empty(n_draws), np.empty(n_draws)
    for d in range(n_draws):
        pd_ = draws[:, d]
        acc_d[d] = accuracy_score(y, pd_ >= thr)
        auc_d[d] = roc_auc_score(y, pd_)
        f1_d[d]  = f1_score(y, pd_ >= thr)
    lo = lambda v: np.percentile(v, 2.5)
    hi = lambda v: np.percentile(v, 97.5)
    return lo(acc_d), hi(acc_d), lo(auc_d), hi(auc_d), lo(f1_d), hi(f1_d)

def fmt(pt, lo, hi):
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}]" 

def boot_ci(y, p, n_boot=500, thr=0.5, rng=None):
    
    rng = rng or np.random.default_rng(42)
    n   = len(y)
    acc_b = np.empty(n_boot)
    auc_b = np.empty(n_boot)
    f1_b  = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.sum() in (0, n):          # resample degenerado → descarta
            acc_b[i] = auc_b[i] = f1_b[i] = np.nan
            continue
        acc_b[i] = accuracy_score(yb, pb >= thr)
        auc_b[i] = roc_auc_score(yb, pb)
        f1_b[i]  = f1_score(yb, pb >= thr)
    lo = lambda v: np.nanpercentile(v, 2.5)
    hi = lambda v: np.nanpercentile(v, 97.5)
    return lo(acc_b), hi(acc_b), lo(auc_b), hi(auc_b), lo(f1_b), hi(f1_b)

#%%
# ==== Load data ====
tools  = np.array([2, 3, 4, 5])

data_tools = {}
for tool in tools:
    files      = helper.get_files('Kistler', tool)
    data, dt   = helper.clean_data(files, ['Fz'])
    data       = data[:, 0, :]    # (n_holes, n_ts) — ya sale (holes, 1, ts) de clean_data
    data      -= data[:, :5000].mean(axis=1, keepdims=True)
    data_tools[tool] = data

features_tools = helper.get_features(
    {k: data_tools[k] for k in tools}, dt
)   # {tool: (n_holes, 6, n_ts)}

entry_material = helper.entry_material_   # {2:'c', 3:'a', 4:'a', 5:'c'}
cuts_          = helper.cuts_

# Import cutting points for every hole and tool
with open('contact_points.json') as f:
    cp = json.load(f)
cp.pop('_meta', None)

t_star1 = {int(k): np.array(v['t1']) for k, v in cp.items()}
t_star2 = {int(k): np.array(v['t2']) for k, v in cp.items()}


#%%
# ==== Setup ====
TOOLS     = [2, 3, 4, 5]
TOOLS_DEV = [2, 3, 4]
TOOL_HOLD = 5
SNAP_SAMP = 100
N_SNAPS   = 20
N_DRAWS   = 1000
C_FIXED   = 0.1
THR       = 0.5
N_BOOT    = 1000
SNAPS_REP = np.arange(0, N_SNAPS, 2)
RNG       = np.random.default_rng(42)
dt = dt


# ==== Dataset ====
y, tool_id, hole_id, ev_id, tstar = build_events(
    t_star1, t_star2, entry_material, TOOLS
)

X_raw, X_iir = build_features(
    features_tools, tool_id, hole_id, tstar,
    n_snaps=N_SNAPS, snap_samp=SNAP_SAMP, win_samp=None, dt=dt
)

# Use only mean of signal
IDX_MEAN = [0, 3, 9, 12, 15]

X_raw = X_raw[:, :, [0]]        # (20, 1216, 1)   — media de Fz
X_iir = X_iir[:, :, IDX_MEAN]   # (20, 1216, 5)   — media de cada canal

print(f"Eventos: {len(y)}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}")
print(f"X_raw {X_raw.shape}  X_iir {X_iir.shape}")

# ==== LOTO splits ====
idx_dev = np.where(tool_id != TOOL_HOLD)[0]
y_dev   = y[idx_dev]
loto    = {g: {"tr": np.where((tool_id != g) & (tool_id != TOOL_HOLD))[0],
               "te": np.where(tool_id == g)[0]} for g in TOOLS_DEV}
g2loc   = {g: i for i, g in enumerate(idx_dev)}
te_loc  = lambda te: np.array([g2loc[i] for i in te])

# ==== Stan ====
sm = cmdstanpy.CmdStanModel(stan_file="src/logit_dyn.stan")

# ==== Arrays de salida ====
n_all   = len(y)
n_dev   = len(y_dev)
kw      = dict(dtype=np.float32)
P_Ap    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A     = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A_lo  = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A_hi  = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp_lo = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp_hi = np.full((N_SNAPS, n_all), np.nan, **kw)

metric_rows = []

# ==== LOTO principal ====
t0 = time.time()
for s in range(N_SNAPS):
    draws_A  = np.full((n_dev, N_DRAWS), np.nan, **kw)
    draws_Bp = np.full((n_dev, N_DRAWS), np.nan, **kw)


    for g in TOOLS_DEV:
        tr, te = loto[g]["tr"], loto[g]["te"]
        tl     = te_loc(te)

        # A' frecuentista
        # A' frecuentista
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X_raw[s][tr])
        Xte_s = sc.transform(X_raw[s][te])
        clf = LogisticRegression(C=C_FIXED, max_iter=1000, solver='lbfgs')
        clf.fit(Xtr_s, y[tr])          
        P_Ap[s, te] = clf.predict_proba(Xte_s)[:, 1]   

        # A bayesiano raw
        mn, drw = bayes_fold(sm, X_raw[s, tr], X_raw[s, te], y[tr], N_DRAWS)
        P_A[s, te]    = mn
        P_A_lo[s, te] = np.percentile(drw, 2.5,  axis=1)
        P_A_hi[s, te] = np.percentile(drw, 97.5, axis=1)
        draws_A[tl]   = drw

        # B' bayesiano IIR
        mn, drw = bayes_fold(sm, X_iir[s, tr], X_iir[s, te], y[tr], N_DRAWS)
        P_Bp[s, te]    = mn
        P_Bp_lo[s, te] = np.percentile(drw, 2.5,  axis=1)
        P_Bp_hi[s, te] = np.percentile(drw, 97.5, axis=1)
        draws_Bp[tl]   = drw

    if s in SNAPS_REP:
        t_ms = (s + 1) * 10
        for p_arr, draws, nombre in [
            (P_Ap[s, idx_dev], None,     "A′ Freq"),
            (P_A [s, idx_dev], draws_A,  "A  Bayes"),
            (P_Bp[s, idx_dev], draws_Bp, "B′ Bayes+IIR")
            
        ]:
            acc, auc, f1 = get_metrics(y_dev, p_arr, THR)
            ci = boot_ci(y_dev, p_arr, N_BOOT, THR, RNG) if draws is None \
                 else post_ci(y_dev, draws, THR)
            al, ah, ul, uh, fl, fh = ci
            metric_rows.append({"t (ms)": t_ms, "Modelo": nombre,
                                 "ACC": fmt(acc, al, ah),
                                 "AUC": fmt(auc, ul, uh),
                                 "F1" : fmt(f1,  fl, fh)})

    print(f"  snap {s:02d}/{N_SNAPS-1}  ({time.time()-t0:.1f}s)")

# ==== Guardar ====
np.savez("probs_dev.npz",
         P_Ap=P_Ap, P_A=P_A, P_A_lo=P_A_lo, P_A_hi=P_A_hi,
         P_Bp=P_Bp, P_Bp_lo=P_Bp_lo, P_Bp_hi=P_Bp_hi,
         y_dev=y_dev, idx_dev=idx_dev)
   

print("\n", pd.DataFrame(metric_rows).to_string(index=False))
# %%
# ============================================================
# DIAGNÓSTICO — AUC/ACC vs tiempo + evolución probabilidades
# ============================================================
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_auc_score, accuracy_score

res     = np.load("probs_dev.npz")
P_Ap    = res["P_Ap"];    P_A  = res["P_A"];  P_Bp = res["P_Bp"]
y_dev   = res["y_dev"];   idx_dev = res["idx_dev"].astype(int)

N_SNAPS = P_Ap.shape[0]
t_ms    = np.arange(1, N_SNAPS + 1) * 10

models = {
    "A′ Freq"     : P_Ap[:, idx_dev],
    "A  Bayes"    : P_A [:, idx_dev],
    "B′ Bayes+IIR": P_Bp[:, idx_dev],
}
COLS = {
    "A′ Freq"     : "#4477AA",
    "A  Bayes"    : "#EE6677",
    "B′ Bayes+IIR": "#228833",
}

# ── métricas en todos los snaps ───────────────────────────────
auc_all = {m: [] for m in models}
acc_all = {m: [] for m in models}
for s in range(N_SNAPS):
    for m, P in models.items():
        p = P[s]
        auc_all[m].append(roc_auc_score(y_dev, p))
        acc_all[m].append(accuracy_score(y_dev, p >= THR))

# ── Figura 1: AUC / ACC vs tiempo ────────────────────────────
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
fig1.suptitle("Evolución de métricas — LOTO dev (T2,T3,T4)", fontsize=12)

for m in models:
    ax1.plot(t_ms, auc_all[m], marker='o', ms=4, lw=1.8,
             color=COLS[m], label=m)
    ax2.plot(t_ms, acc_all[m], marker='o', ms=4, lw=1.8,
             color=COLS[m], label=m)

ax1.axhline(0.5, color='gray', lw=0.8, ls='--')
ax2.axhline(0.5, color='gray', lw=0.8, ls='--')
ax1.set_ylabel("AUC");  ax1.set_ylim(0.4, 1.0)
ax2.set_ylabel("ACC");  ax2.set_ylim(0.4, 1.0)
ax2.set_xlabel("Tiempo desde t* (ms)")
ax1.legend(fontsize=9, framealpha=0.4)
ax1.grid(True, lw=0.4, alpha=0.5)
ax2.grid(True, lw=0.4, alpha=0.5)
fig1.tight_layout()

# ── Figura 2: evolución de probabilidades ────────────────────
SNAPS_SHOW = [0, 4, 9, 14]        # 10, 50, 100, 150 ms
n_show = len(SNAPS_SHOW)

fig2, axes = plt.subplots(3, n_show, figsize=(12, 7), sharey=True)
fig2.suptitle("Distribución P(Al) por clase — snaps seleccionados", fontsize=12)

for row, (m, P) in enumerate(models.items()):
    for col, s in enumerate(SNAPS_SHOW):
        ax = axes[row, col]
        p  = P[s]
        ax.hist(p[y_dev == 0], bins=25, alpha=0.6, color="#4477AA",
                density=True, label="CFRP")
        ax.hist(p[y_dev == 1], bins=25, alpha=0.6, color="#EE6677",
                density=True, label="Al")
        ax.axvline(THR, color='k', lw=0.8, ls='--')
        ax.set_title(f"{(s+1)*10} ms", fontsize=9)
        if col == 0:
            ax.set_ylabel(m, fontsize=8, rotation=45, labelpad=40,
                          ha='right')
        if row == 0 and col == 0:
            ax.legend(fontsize=7, framealpha=0.4)

fig2.tight_layout()
plt.show()
# %%
# ============================================================
# DIAGNÓSTICO POSTERIOR — ArviZ (un fold, snap final)
# ============================================================
import arviz as az
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Configuración del diagnóstico ────────────────────────────
G_DIAG  = 3          # fold a inspeccionar
S_DIAG  = N_SNAPS - 1   # snap final
N_DIAG  = 1000       # draws para diagnóstico

tr = loto[G_DIAG]["tr"]
te = loto[G_DIAG]["te"]

# Nombres de features
names_A   = ["mean"]
names_Bp  = [f"ch{c}_{s}" for c in range(5)
             for s in ["mean"]]

# ── Función: fit → ArviZ InferenceData ───────────────────────
def fit_arviz(sm, X_tr_raw, X_te_raw, y_tr, feat_names, n_draws=1000):
    sc   = StandardScaler()
    Xtr  = sc.fit_transform(X_tr_raw)
    Xte  = sc.transform(X_te_raw)
    data = {"N": len(y_tr), "D": Xtr.shape[1],
            "X": Xtr, "y": y_tr.tolist()}
    opt  = sm.optimize(data=data, show_console=False, jacobian=True)
    lap  = sm.laplace_sample(data=data, mode=opt,
                             draws=n_draws, show_console=False)
    beta_draws  = lap.stan_variable("beta")
    alpha_draws = lap.stan_variable("alpha")

    post = {
        f"beta_{name}": beta_draws[:, i][np.newaxis]
        for i, name in enumerate(feat_names)
    }
    post["alpha"] = alpha_draws[np.newaxis]

    idata = az.from_dict({"posterior": post})    # ← único cambio
    return idata, list(post.keys())[:-1]

# ── 0. Extraer nombres ──────────────────────────────────────────────
def get_bnames(idata):
    obj = idata[0] if isinstance(idata, tuple) else idata
    return [v for v in obj.posterior.data_vars if v != "alpha"]



# ── Fit de los tres modelos ───────────────────────────────────
print("Fitting A  …")
idata_A, beta_names_A = fit_arviz(
    sm, X_raw[S_DIAG, tr], X_raw[S_DIAG, te], y[tr], names_A, N_DIAG)


print("Fitting B′ …")
idata_Bp = fit_arviz(
    sm, X_iir[S_DIAG, tr], X_iir[S_DIAG, te], y[tr], names_Bp, N_DIAG)





#%%


# Si tus idata son tuples (idata, bnames), desempaquétalos primero:
_iA   = idata_A[0]   if isinstance(idata_A,   tuple) else idata_A
_iBp  = idata_Bp[0]  if isinstance(idata_Bp,  tuple) else idata_Bp


bnames_A   = get_bnames(_iA)
bnames_Bp  = get_bnames(_iBp)

# ══════════════════════════════════════════════════════════════════════
# 1. FOREST PLOT  — nueva API arviz-plots
# ══════════════════════════════════════════════════════════════════════
for label, idata_obj, bnames in [
        ("A  (raw, 3 feat)",  _iA,   bnames_A),
        ("B′ (IIR, 18 feat)", _iBp,  bnames_Bp),
]:
    n_vars = len(bnames) + 1   # +1 por alpha
    fig, _ = plt.subplots(figsize=(7, 0.45 * n_vars))
    az.plot_forest(
        idata_obj,
        var_names=bnames + ["alpha"],
        combined=True,
        ci_probs=[0.025,0.975],          # ← nuevo nombre (era hdi_prob)
    )
    plt.title(f"Forest — Modelo {label}")
    plt.axvline(0, ls="--", lw=0.8, color="gray")
    plt.tight_layout()
    plt.savefig(f"forest_{label[:2].strip()}.pdf", bbox_inches="tight")
    plt.show()

# %%
