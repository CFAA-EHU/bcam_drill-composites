#%%
# ==== Imports ====
import time
import os
import json
import helper

import numpy as np
import pandas as pd
import cmdstanpy

from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.model_selection import GroupKFold
from aeon.transformations.collection.convolution_based import MiniRocket
from scipy.special import expit

#%%
# ==== Setup ====
TOOLS     = [2, 3, 4, 5]
RESERVED_POS = [0, 6]
RUN_HOLDOUT = False
SNAP_SAMP = 100
N_SNAPS   = 20
N_DRAWS   = 250
WIN_SAMP = N_SNAPS * SNAP_SAMP
THR       = 0.5
N_BOOT    = 250
SEED = 42 # 
CH_MR     = [0, 1, 2, 3, 4, 5]             
PRIOR_SD  = 1.0    # 
CS_MR     = [0.01, 0.1, 1.0, 2.0, 5.0, 10.0] 

# Factor for sampling size in build_features (raw and iir)
FACTOR_RAW = 10   # n_raw_s = 10·(s+1) 
FACTOR_IIR =  5   # n_iir_s = 5·(s+1)·6 


#%%
# ==== Functions ====
def build_events(t_star1, t_star2, entry_material, tools):
    label_map = {'a': 1, 'c': 0}
    y_l, tl_l, hl_l, el_l, ts_l = [], [], [], [], []
    for tool in tools:
        mat1 = entry_material[tool]
        mat2 = 'a' if mat1 == 'c' else 'c'
        for h in range(len(t_star1[tool])):
            for t_star, mat, ev in [(t_star1[tool][h], mat1, 1),
                                     (t_star2[tool][h], mat2, 2)]:
                if t_star < 0:
                    continue
                y_l.append(label_map[mat]); tl_l.append(tool)
                hl_l.append(h);             el_l.append(ev)
                ts_l.append(int(t_star))
    return (np.array(y_l,   dtype=np.int8),
            np.array(tl_l,  dtype=np.int8),
            np.array(hl_l,  dtype=np.int16),
            np.array(el_l,  dtype=np.int8),
            np.array(ts_l,  dtype=np.int32))


def build_features(features_tools, raw_tools,
                   tool_id, hole_id, tstar,
                   n_snaps=N_SNAPS, snap_samp=SNAP_SAMP,
                   factor_raw=FACTOR_RAW, factor_iir=FACTOR_IIR,
                   seed=42):
    win_samp = n_snaps * snap_samp
    n_ev     = len(tstar)

    max_raw = factor_raw * n_snaps        # 200
    max_iir = factor_iir * n_snaps * 6   # 600

    X_raw = np.full((n_snaps, n_ev, max_raw), np.nan, dtype=np.float32)
    X_iir = np.full((n_snaps, n_ev, max_iir), np.nan, dtype=np.float32)

    for i in range(n_ev):
        rng  = np.random.default_rng([seed])   # Todos los eventos usan los mismos indices
        tool = int(tool_id[i]);  h = int(hole_id[i])
        ts = int(tstar[i])
        if ts < 0 or ts + win_samp > features_tools[tool].shape[2]:
            continue
        raw_win = raw_tools[tool][h, ts : ts + win_samp]
        iir_win = features_tools[tool][h, :, ts : ts + win_samp]
        
        idx_r_acc = np.empty(0, dtype=np.int64)
        idx_i_acc = np.empty(0, dtype=np.int64)

        for s in range(n_snaps):
            tramo = np.arange(s * snap_samp, (s + 1) * snap_samp)

            new_r = np.sort(rng.choice(tramo, factor_raw, replace=False))
            new_i = np.sort(rng.choice(tramo, factor_iir, replace=False))

            idx_r_acc = np.concatenate([idx_r_acc, new_r])
            idx_i_acc = np.concatenate([idx_i_acc, new_i])

            n_r = len(idx_r_acc)   # factor_raw * (s+1)
            n_i = len(idx_i_acc)   # factor_iir * (s+1)

            X_raw[s, i, :n_r]      = raw_win[idx_r_acc].astype(np.float32)
            X_iir[s, i, :n_i * 6] = iir_win[:, idx_i_acc].ravel().astype(np.float32)

    return X_raw, X_iir

def build_ts_snap(features_tools, tool_id, hole_id, tstar,
                  channels, n_samp):
    
    n_ev = len(tstar);  n_ch = len(channels)
    X    = np.full((n_ev, n_ch, n_samp), np.nan, dtype=np.float32)
    for i in range(n_ev):
        tool = int(tool_id[i]);  h = int(hole_id[i])
        ts   = int(tstar[i]) 
        if ts < 0 or ts + n_samp > features_tools[tool].shape[2]:
            continue
        for ci, ch in enumerate(channels):
            X[i, ci] = features_tools[tool][h, ch, ts:ts + n_samp]
    return X

def build_ts_snap_raw(raw_tools, tool_id, hole_id, tstar, n_samp):
    n_ev = len(tstar)
    X = np.full((n_ev, 1, n_samp), np.nan, dtype=np.float32)
    for i in range(n_ev):
        tool = int(tool_id[i]); h = int(hole_id[i])
        ts = int(tstar[i])
        if ts < 0 or ts + n_samp > raw_tools[tool].shape[1]:
            continue
        X[i, 0] = raw_tools[tool][h, ts : ts + n_samp]
    return X


def freq_fold(X_tr, X_te, y_tr, groups_tr, n_boot=N_BOOT, rng=None):
    rng = rng or np.random.default_rng(42)

    ok_tr = np.isfinite(X_tr).all(axis=1)
    ok_te = np.isfinite(X_te).all(axis=1)
    X_tr_c = X_tr[ok_tr];  y_tr_c = y_tr[ok_tr]
    g_tr_c = groups_tr[ok_tr]

    p_out   = np.full(len(X_te),           np.nan, dtype=np.float32)
    drw_out = np.full((len(X_te), n_boot), np.nan, dtype=np.float32)

    if len(X_tr_c) == 0 or len(np.unique(y_tr_c)) < 2 or ok_te.sum() == 0:
        return p_out, drw_out

    mu, sd = X_tr_c.mean(0), X_tr_c.std(0) + 1e-8
    Xtr_z  = (X_tr_c - mu) / sd
    Xte_z  = (X_te[ok_te] - mu) / sd

    N_tr    = len(y_tr_c)
    n_valid = ok_te.sum()

    # Selección de C en el fold completo
    cv_clf = LogisticRegressionCV(
        Cs=[10, 1, 0.5, 0.1, 0.01],
        l1_ratios=(0,),
        scoring='neg_log_loss',
        cv=list(GroupKFold(n_splits=len(np.unique(g_tr_c))).split(Xtr_z, y_tr_c, g_tr_c)),
        solver='lbfgs',
        max_iter=1000,
        random_state=0,
        use_legacy_attributes=False,
    )
    cv_clf.fit(Xtr_z, y_tr_c)
    best_C = float(cv_clf.C_)

    # Bootstrap con C fijo
    p_draws = np.full((n_valid, n_boot), np.nan, dtype=np.float32)  
    clf = LogisticRegression(
        C=best_C,
        solver='lbfgs',
        l1_ratio=0.0,
        max_iter=500,
    )
    for b in range(n_boot):
        idx = rng.integers(0, N_tr, N_tr)
        Xb, yb = Xtr_z[idx], y_tr_c[idx]
        if len(np.unique(yb)) < 2:
            continue
        clf.fit(Xb, yb)
        p_draws[:, b] = clf.predict_proba(Xte_z)[:, 1]  

    drw_out[ok_te] = p_draws                                        
    p_out[ok_te]   = np.nanmean(p_draws, axis=1).astype(np.float32)
    return p_out, drw_out

def bayes_fold(sm, X_tr, X_te, y_tr, n_draws=N_DRAWS, prior_sd=PRIOR_SD, rng=None):
    rng = rng or np.random.default_rng(42)

    ok_tr = np.isfinite(X_tr).all(axis=1)
    ok_te = np.isfinite(X_te).all(axis=1)
    X_tr_c = X_tr[ok_tr];  y_tr_c = y_tr[ok_tr]

    p_out   = np.full(len(X_te),           np.nan, dtype=np.float32)
    drw_out = np.full((len(X_te), n_draws), np.nan, dtype=np.float32)

    if len(X_tr_c) == 0 or len(np.unique(y_tr_c)) < 2 or ok_te.sum() == 0:
        return p_out, drw_out

    mu, sd   = X_tr_c.mean(0), X_tr_c.std(0) + 1e-8
    Xtr_z    = (X_tr_c - mu) / sd
    Xte_z    = (X_te[ok_te] - mu) / sd

    dat  = {"N": len(y_tr_c), "D": X_tr_c.shape[1],
            "X": Xtr_z.tolist(), "y": y_tr_c.tolist(),
            "prior_sd": prior_sd}
    opt  = sm.optimize(data=dat, jacobian=True)
    lap  = sm.laplace_sample(data=dat, jacobian=True, mode=opt, draws=n_draws)
    drw  = lap.draws_pd()
    Beta  = drw[[c for c in drw if c.startswith("beta[")]].values
    Alpha = drw[[c for c in drw if c.startswith("alpha")]].values.ravel()

    valid     = np.isfinite(Beta).all(axis=1) & np.isfinite(Alpha)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        return p_out, drw_out

    idx   = rng.choice(valid_idx, size=n_draws, replace=(len(valid_idx) < n_draws))
    Beta  = Beta[idx];  Alpha = Alpha[idx]
    p_draws = expit(Xte_z @ Beta.T + Alpha).astype(np.float32)

    drw_out[ok_te] = p_draws
    p_out[ok_te]   = p_draws.mean(axis=1).astype(np.float32)
    return p_out, drw_out

def mr_fold(Ztr, Zte, y_tr, groups_tr, n_boot=N_BOOT, rng=None):
    rng = rng or np.random.default_rng(42)

    n_te    = Zte.shape[0]
    p_out   = np.full(n_te,           np.nan, dtype=np.float32)
    drw_out = np.full((n_te, n_boot), np.nan, dtype=np.float32)

    if len(np.unique(y_tr)) < 2 or n_te == 0:
        return p_out, drw_out

    # Selección de C sobre el fold completo
    cv_clf = LogisticRegressionCV(
        Cs=CS_MR, l1_ratios=(0,), scoring='neg_log_loss',
        cv=list(GroupKFold(n_splits=len(np.unique(groups_tr))).split(Ztr, y_tr, groups_tr)), solver='lbfgs', max_iter=1000, use_legacy_attributes=False,
    )
    cv_clf.fit(Ztr, y_tr)
    best_C = float(cv_clf.C_)

    N_tr = len(y_tr)
    clf  = LogisticRegression(C=best_C, solver='lbfgs', max_iter=500)

    for b in range(n_boot):
        idx = rng.integers(0, N_tr, N_tr)
        Xb, yb = Ztr[idx], y_tr[idx]
        if len(np.unique(yb)) < 2:
            continue
        clf.fit(Xb, yb)
        drw_out[:, b] = clf.predict_proba(Zte)[:, 1]

    p_out = np.nanmean(drw_out, axis=1).astype(np.float32)
    return p_out, drw_out

def hdi_array(draws: np.ndarray, prob: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    n_events, _ = draws.shape
    lo = np.full(n_events, np.nan, dtype=np.float32)
    hi = np.full(n_events, np.nan, dtype=np.float32)

    for i in range(n_events):
        d = draws[i]
        d = d[np.isfinite(d)]
        n = len(d)
        if n < 4:
            continue
        n_incl = int(np.floor(prob * n))
        if n_incl >= n:
            lo[i] = float(d.min())
            hi[i] = float(d.max())
            continue
        d_sorted = np.sort(d)
        # width de cada ventana posible
        widths = d_sorted[n_incl:] - d_sorted[: n - n_incl]
        best   = int(np.argmin(widths))
        lo[i]  = float(d_sorted[best])
        hi[i]  = float(d_sorted[best + n_incl])

    return lo, hi


#%%
# ==== Load data ====
tools  = np.array([2, 3, 4, 5])

data_tools = {}
meta_tools = {}

for tool in tools:
    files          = helper.get_files('Kistler', tool)
    data, dt, meta = helper.clean_data(files, ['Fz'], return_meta=True)
    data           = data[:, 0, :]
    data          -= data[:, :5000].mean(axis=1, keepdims=True)
    meta['row_pos'] = pd.factorize(meta['file'])[0]
    data_tools[tool] = data
    meta_tools[tool] = meta

features_tools = helper.get_features(
    {k: data_tools[k] for k in tools}, dt
)   # {tool: (n_holes, 6, n_ts)}

raw_tools = helper.align_raw(data_tools)   # Raw aligned with filter

entry_material = helper.entry_material_   # {2:'c', 3:'a', 4:'a', 5:'c'}
cuts_          = helper.cuts_

# Import cutting points for every hole and tool
with open('contact_points.json') as f:
    cp = json.load(f)
cp.pop('_meta', None)

t_star1 = {int(k): np.array(v['t1']) for k, v in cp.items()}
t_star2 = {int(k): np.array(v['t2']) for k, v in cp.items()}


#%%
# ==== Build dataset ====
y, tool_id, hole_id, ev_id, tstar = build_events(
    t_star1, t_star2, entry_material, TOOLS
)
n_all = len(y)
print(f"Eventos: {n_all}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}")

def _meta(col):
    return np.array([meta_tools[int(t)].iloc[int(h)][col]
                     for t, h in zip(tool_id, hole_id)])

plate_id    = _meta('plate').astype(np.int8)
row_id      = _meta('row').astype(np.int16)
row_pos     = _meta('row_pos').astype(np.int8)
hole_in_row = _meta('hole_in_row').astype(np.int8)
row_uid     = tool_id.astype(np.int16) * 100 + row_id    # C10–C17 existen en T2 y T5
reserved    = np.isin(row_pos, RESERVED_POS)

for t in TOOLS:
    m = tool_id == t
    print(f"Tool {t}: desarrollo={(m & ~reserved).sum()}  reservados={(m & reserved).sum()}")


WIN_SAMP_EV = N_SNAPS * SNAP_SAMP
N_CH        = features_tools[TOOLS[0]].shape[1]   # 6

raw_ev = np.full((n_all, WIN_SAMP_EV),       np.nan, dtype=np.float32)
iir_ev = np.full((n_all, N_CH, WIN_SAMP_EV), np.nan, dtype=np.float32)

for i in range(n_all):
    tool = int(tool_id[i]);  h = int(hole_id[i])
    ts   = int(tstar[i])
    sig  = features_tools[tool][h]
    if ts < 0 or ts + WIN_SAMP_EV > sig.shape[1]:
        continue
    raw_ev[i] = raw_tools[tool][h, ts : ts + WIN_SAMP_EV]
    iir_ev[i] = sig[:, ts : ts + WIN_SAMP_EV]

np.savez("events.npz",
         raw         = raw_ev,
         iir         = iir_ev,
         y           = y.astype(np.int8),
         tool        = tool_id.astype(np.int8),
         hole        = hole_id.astype(np.int16),
         ev          = ev_id.astype(np.int8),
         tstar       = tstar.astype(np.int32),
         plate       = plate_id,
         row         = row_id,
         row_uid     = row_uid,
         row_pos     = row_pos,
         hole_in_row = hole_in_row,
         reserved    = reserved)
print(f"events.npz  raw={raw_ev.shape}  iir={iir_ev.shape}")

# ==== Snap features ====
X_raw, X_iir = build_features(
    features_tools, raw_tools,
    tool_id, hole_id, tstar,
    n_snaps=N_SNAPS, snap_samp=SNAP_SAMP, seed=SEED)

print(f"X_raw={X_raw.shape}  X_iir={X_iir.shape}")

#%%

# ==== LOTO indexes ====
dev = ~reserved
folds = {g: {"tr":   np.where(dev & (tool_id != g))[0],
             "te":   np.where(dev & (tool_id == g))[0],
             "hold": np.where(reserved & (tool_id == g))[0]}
         for g in TOOLS}

# Stan
sm = cmdstanpy.CmdStanModel(stan_file="src/logit_dyn.stan")

# ==== Array Names ====
MODEL_NAMES = [f"{m}_{r}" for m in ("freq", "bayes", "mrocket") for r in ("raw", "iir")]
P = {name: {k: np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
            for k in ("mean", "lo", "hi")}
     for name in MODEL_NAMES}

def store(name, s, idx, mean, lo, hi):
    P[name]["mean"][s, idx] = mean
    P[name]["lo"][s, idx]   = lo
    P[name]["hi"][s, idx]   = hi


# ==== LOTO-4 ====
print("\n── LOTO ──")
t0 = time.time()

X_ts_full     = build_ts_snap(features_tools, tool_id, hole_id, tstar, CH_MR, WIN_SAMP)
X_ts_full_raw = build_ts_snap_raw(raw_tools, tool_id, hole_id, tstar, WIN_SAMP)


REPS = {"raw": (X_raw, FACTOR_RAW,     X_ts_full_raw),
        "iir": (X_iir, FACTOR_IIR * 6, X_ts_full)}

for s in range(N_SNAPS):
    n_samp = (s + 1) * SNAP_SAMP

    for g in TOOLS:
        tr = folds[g]["tr"]
        te = folds[g]["te"]
        if RUN_HOLDOUT:
            te = np.concatenate([te, folds[g]["hold"]])

        for k, (rep, (X_feat, n_per_snap, X_ts_all)) in enumerate(REPS.items()):
            n_f      = n_per_snap * (s + 1)
            Xtr, Xte = X_feat[s, tr, :n_f], X_feat[s, te, :n_f]

            # LR frecuentista (bootstrap, intervalo percentil 95 %)
            mn, drw = freq_fold(Xtr, Xte, y[tr], row_pos[tr], n_boot=N_DRAWS,
                                rng=np.random.default_rng([SEED, s, g, 0, k]))
            store(f"freq_{rep}", s, te, mn,
                  np.nanpercentile(drw, 2.5, axis=1), np.nanpercentile(drw, 97.5, axis=1))

            # LR bayesiana (Laplace, HDI 95 %)
            mn, drw = bayes_fold(sm, Xtr, Xte, y[tr], n_draws=N_DRAWS, prior_sd=PRIOR_SD,
                                 rng=np.random.default_rng([SEED, s, g, 1, k]))
            lo, hi = hdi_array(drw)
            store(f"bayes_{rep}", s, te, mn, lo, hi)

            # MiniRocket + LR (bootstrap, intervalo percentil 95 %)
            X_ts  = X_ts_all[:, :, :n_samp]
            valid = np.isfinite(X_ts).all(axis=(1, 2))
            tr_v, te_v = tr[valid[tr]], te[valid[te]]
            if len(tr_v) and len(te_v) and len(np.unique(y[tr_v])) > 1:
                mr       = MiniRocket(random_state=42).fit(X_ts[tr_v])
                Ztr, Zte = mr.transform(X_ts[tr_v]), mr.transform(X_ts[te_v])
                ok       = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
                mn, drw  = mr_fold(Ztr[:, ok], Zte[:, ok], y[tr_v], row_pos[tr_v], n_boot=N_BOOT,
                                   rng=np.random.default_rng([SEED, s, g, 2, k]))
                store(f"mrocket_{rep}", s, te_v, mn,
                      np.nanpercentile(drw, 2.5, axis=1), np.nanpercentile(drw, 97.5, axis=1))

    print(f"  snap {s:02d}/{N_SNAPS-1}  ({time.time()-t0:.1f}s)")


# ==== Guardado ====
out = "probs_final.npz" if RUN_HOLDOUT else "probs_loto4.npz"
np.savez(out,
         **{f"{name}_{k}": P[name][k] for name in MODEL_NAMES for k in ("mean", "lo", "hi")},
         y=y.astype(np.int8), tool=tool_id, hole=hole_id, ev=ev_id,
         plate=plate_id, row_uid=row_uid, row_pos=row_pos,
         reserved=reserved)
print(f"\n{out} guardado  ({time.time()-t0:.1f}s total)")

