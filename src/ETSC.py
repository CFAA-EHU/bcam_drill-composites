#%%
# ==== Imports ====
import time
import os
import json
import helper

import numpy as np
import cmdstanpy

from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from aeon.transformations.collection.convolution_based import MiniRocket
from scipy.special import expit

#%%
# ==== Setup ====
TOOLS     = [2, 3, 4, 5]
TOOLS_DEV = [2, 3, 4]
TOOL_HOLD = 5
SNAP_SAMP = 100
N_SNAPS   = 20
N_DRAWS   = 500
WIN_SAMP = N_SNAPS * SNAP_SAMP
C_FIXED   = 0.1
THR       = 0.5
N_BOOT    = 500
SNAPS_REP = np.arange(0, N_SNAPS, 1)   # snaps reportados: 0,2,4,…,18
SEED = 42 # 
dt        = 1 / 10000
MAX_DELAY = 65
CH_MR     = [0, 1, 2, 3, 4, 5]             
PRIOR_SD  = 1.0    # 


# Factor for sampling size in build_features (raw and iir)
FACTOR_RAW = 10   # n_raw_s = 10·(s+1)  →  10 … 300 features
FACTOR_IIR =  5   # n_iir_s = 5·(s+1)·6 →  30 … 900 features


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


def build_features(features_tools, data_tools,
                   tool_id, hole_id, tstar,
                   n_snaps=N_SNAPS, snap_samp=SNAP_SAMP,
                   max_delay=MAX_DELAY,
                   factor_raw=FACTOR_RAW, factor_iir=FACTOR_IIR,
                   seed=42):
    win_samp = n_snaps * snap_samp
    n_ev     = len(tstar)

    max_raw = factor_raw * n_snaps        # 200
    max_iir = factor_iir * n_snaps * 6   # 600

    X_raw = np.full((n_snaps, n_ev, max_raw), np.nan, dtype=np.float32)
    X_iir = np.full((n_snaps, n_ev, max_iir), np.nan, dtype=np.float32)

    for i in range(n_ev):
        rng  = np.random.default_rng([seed, i])   # RNG determinista por evento
        tool = int(tool_id[i]);  h = int(hole_id[i])
        ts   = int(tstar[i]) - max_delay
        ts_r = ts + max_delay
        if ts < 0 or ts + win_samp > features_tools[tool].shape[2]:
            continue
        if ts_r < 0 or ts_r + win_samp > data_tools[tool].shape[1]:
            continue
        raw_win = data_tools[tool][h, ts_r : ts_r + win_samp]
        iir_win = features_tools[tool][h, :,  ts  : ts  + win_samp]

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
                  channels, n_samp, max_delay=65):
    
    n_ev = len(tstar);  n_ch = len(channels)
    X    = np.full((n_ev, n_ch, n_samp), np.nan, dtype=np.float32)
    for i in range(n_ev):
        tool = int(tool_id[i]);  h = int(hole_id[i])
        ts   = int(tstar[i]) - max_delay
        if ts < 0 or ts + n_samp > features_tools[tool].shape[2]:
            continue
        for ci, ch in enumerate(channels):
            X[i, ci] = features_tools[tool][h, ch, ts:ts + n_samp]
    return X

def build_ts_snap_raw(data_tools, tool_id, hole_id, tstar,
                      n_samp, max_delay=65):
    
    n_ev = len(tstar)
    X = np.full((n_ev, 1, n_samp), np.nan, dtype=np.float32)
    for i in range(n_ev):
        tool = int(tool_id[i]); h = int(hole_id[i])
        ts_r = int(tstar[i])          # sin restar max_delay (raw no tiene delay de filtro)
        if ts_r < 0 or ts_r + n_samp > data_tools[tool].shape[1]:
            continue
        X[i, 0] = data_tools[tool][h, ts_r : ts_r + n_samp]
    return X


def freq_fold(X_tr, X_te, y_tr, n_boot=N_BOOT, rng=None):
    rng = rng or np.random.default_rng(42)

    ok_tr = np.isfinite(X_tr).all(axis=1)
    ok_te = np.isfinite(X_te).all(axis=1)
    X_tr_c = X_tr[ok_tr];  y_tr_c = y_tr[ok_tr]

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
        cv=5,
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

def mr_fold(Ztr, Zte, y_tr, n_boot=N_BOOT, rng=None):
    rng = rng or np.random.default_rng(42)

    n_te    = Zte.shape[0]
    p_out   = np.full(n_te,           np.nan, dtype=np.float32)
    drw_out = np.full((n_te, n_boot), np.nan, dtype=np.float32)

    if len(np.unique(y_tr)) < 2 or n_te == 0:
        return p_out, drw_out

    # Selección de C sobre el fold completo
    cv_clf = LogisticRegressionCV(
        Cs=CS_MR, l1_ratios=(0,), scoring='neg_log_loss',
        cv=5, solver='lbfgs', max_iter=1000, use_legacy_attributes=False,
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

def fmt(pt, lo, hi):
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"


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
# ==== Build dataset ====
y, tool_id, hole_id, ev_id, tstar = build_events(
    t_star1, t_star2, entry_material, TOOLS
)
n_all = len(y)
print(f"Eventos: {n_all}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}")

WIN_SAMP_EV = N_SNAPS * SNAP_SAMP
N_CH        = features_tools[TOOLS[0]].shape[1]   # 6

raw_ev = np.full((n_all, WIN_SAMP_EV),       np.nan, dtype=np.float32)
iir_ev = np.full((n_all, N_CH, WIN_SAMP_EV), np.nan, dtype=np.float32)

for i in range(n_all):
    tool = int(tool_id[i]);  h = int(hole_id[i])
    ts   = int(tstar[i]) - MAX_DELAY
    ts_r = ts + MAX_DELAY
    sig  = features_tools[tool][h]
    if ts < 0 or ts + WIN_SAMP_EV > sig.shape[1]:
        continue
    if ts_r < 0 or ts_r + WIN_SAMP_EV > data_tools[tool].shape[1]:
        continue
    raw_ev[i] = data_tools[tool][h, ts_r : ts_r + WIN_SAMP_EV]
    iir_ev[i] = sig[:, ts : ts + WIN_SAMP_EV]

np.savez("events.npz",
         raw  = raw_ev,
         iir  = iir_ev,
         y    = y.astype(np.int8),
         tool = tool_id.astype(np.int8),
         hole = hole_id.astype(np.int16))

print(f"events.npz  raw={raw_ev.shape}  iir={iir_ev.shape}")

# ==== Snap features ====
X_raw, X_iir = build_features(
    features_tools, data_tools,
    tool_id, hole_id, tstar,
    n_snaps=N_SNAPS, snap_samp=SNAP_SAMP, max_delay=MAX_DELAY, seed=SEED)

print(f"X_raw={X_raw.shape}  X_iir={X_iir.shape}")


# ==== LOTO indexes ====
idx_dev  = np.where(tool_id != TOOL_HOLD)[0]
idx_hold = np.where(tool_id == TOOL_HOLD)[0]
y_dev    = y[idx_dev]
y_hold   = y[idx_hold]
n_dev    = len(y_dev)
n_hold   = len(idx_hold)

loto = {g: {"tr": np.where((tool_id != g) & (tool_id != TOOL_HOLD))[0],
             "te": np.where(tool_id == g)[0]}
        for g in TOOLS_DEV}

g2loc  = {g: i for i, g in enumerate(idx_dev)}
te_loc = lambda te: np.array([g2loc[i] for i in te])

# Stan
sm = cmdstanpy.CmdStanModel(stan_file="src/logit_dyn.stan")

ALPHAS_MR = 1/np.array([0.01, 0.1, 1.0, 2.0, 5.0, 10.0])
CS_MR     = 1.0 / ALPHAS_MR          

# ==== Arrays LOTO ====
kw = dict(dtype=np.float32)
P_Fr    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Fr_lo = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Fr_hi = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Fi    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Fi_lo = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Fi_hi = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A     = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A_lo  = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A_hi  = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp_lo = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp_hi = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR     = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR_lo     = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR_hi     = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR_raw = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR_raw_lo = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR_raw_hi = np.full((N_SNAPS, n_all), np.nan, **kw)

# ==== Arrays Holdout — medias ====           # 
P_Fr_h    = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Fi_h    = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_A_h     = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Bp_h    = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_MR_h    = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_MR_raw_h= np.full((N_SNAPS, n_hold), np.nan, **kw)

# ==== Arrays Holdout — intervalos ====
P_Fr_h_lo  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Fr_h_hi  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Fi_h_lo  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Fi_h_hi  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_A_h_lo   = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_A_h_hi   = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Bp_h_lo  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_Bp_h_hi  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_MR_h_lo      = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_MR_h_hi      = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_MR_raw_h_lo  = np.full((N_SNAPS, n_hold), np.nan, **kw)
P_MR_raw_h_hi  = np.full((N_SNAPS, n_hold), np.nan, **kw)


# ── LOTO ──
print("\n── LOTO ──")
t0 = time.time()

X_ts_full     = build_ts_snap(features_tools, tool_id, hole_id, tstar,
                               CH_MR, WIN_SAMP, MAX_DELAY)
X_ts_full_raw = build_ts_snap_raw(data_tools, tool_id, hole_id, tstar,
                                   WIN_SAMP, MAX_DELAY)

for s in range(N_SNAPS):
    n_samp = (s + 1) * SNAP_SAMP
    n_r    = FACTOR_RAW * (s + 1)
    n_i    = FACTOR_IIR * (s + 1) * 6

    X_ts      = X_ts_full[:, :, :n_samp]
    valid     = np.isfinite(X_ts).all(axis=(1, 2))
    X_ts_raw  = X_ts_full_raw[:, :, :n_samp]
    valid_raw = np.isfinite(X_ts_raw).all(axis=(1, 2))

    for g in TOOLS_DEV:
        tr, te = loto[g]["tr"], loto[g]["te"]

        # Freq LR Raw
        mn, drw = freq_fold(X_raw[s, tr, :n_r], X_raw[s, te, :n_r], y[tr],
                            n_boot=N_DRAWS, rng = np.random.default_rng([SEED, s, g, 0]))
        P_Fr[s, te]    = mn
        P_Fr_lo[s, te] = np.nanpercentile(drw, 2.5,  axis=1)
        P_Fr_hi[s, te] = np.nanpercentile(drw, 97.5, axis=1)

        # Freq LR IIR
        mn, drw = freq_fold(X_iir[s, tr, :n_i], X_iir[s, te, :n_i], y[tr],
                            n_boot=N_DRAWS, rng = np.random.default_rng([SEED, s, g, 1]))
        P_Fi[s, te]    = mn
        P_Fi_lo[s, te] = np.nanpercentile(drw, 2.5,  axis=1)
        P_Fi_hi[s, te] = np.nanpercentile(drw, 97.5, axis=1)

        # Bayes LR Raw
        mn, drw = bayes_fold(sm, X_raw[s, tr, :n_r], X_raw[s, te, :n_r], y[tr],
                             n_draws=N_DRAWS, prior_sd=PRIOR_SD, rng = np.random.default_rng([SEED, s, g, 2]))
        P_A[s, te]    = mn
        lo, hi = hdi_array(drw)
        P_A_lo[s, te] = lo
        P_A_hi[s, te] = hi

        # Bayes LR IIR
        mn, drw = bayes_fold(sm, X_iir[s, tr, :n_i], X_iir[s, te, :n_i], y[tr],
                             n_draws=N_DRAWS, prior_sd=PRIOR_SD, rng = np.random.default_rng([SEED, s, g, 3]))
        P_Bp[s, te]    = mn
        lo, hi = hdi_array(drw)
        P_Bp_lo[s, te] = lo
        P_Bp_hi[s, te] = hi

        # MiniRocket Raw — LOTO
        tr_v_r = tr[valid_raw[tr]]
        te_v_r = te[valid_raw[te]]
        if len(tr_v_r) > 0 and len(te_v_r) > 0 and len(np.unique(y[tr_v_r])) > 1:
            mr_raw = MiniRocket(random_state=42)
            mr_raw.fit(X_ts_raw[tr_v_r])
            Ztr    = mr_raw.transform(X_ts_raw[tr_v_r])
            Zte    = mr_raw.transform(X_ts_raw[te_v_r])
            ok_col = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
            mn, drw = mr_fold(Ztr[:, ok_col], Zte[:, ok_col], y[tr_v_r],
                              n_boot=N_BOOT, rng = np.random.default_rng([SEED, s, g, 4]))
            P_MR_raw[s, te_v_r]    = mn
            P_MR_raw_lo[s, te_v_r] = np.nanpercentile(drw, 2.5,  axis=1)
            P_MR_raw_hi[s, te_v_r] = np.nanpercentile(drw, 97.5, axis=1)

        # MiniRocket IIR — LOTO
        tr_v = tr[valid[tr]]
        te_v = te[valid[te]]
        if len(tr_v) > 0 and len(te_v) > 0 and len(np.unique(y[tr_v])) > 1:
            mr = MiniRocket(random_state=42)
            mr.fit(X_ts[tr_v])
            Ztr    = mr.transform(X_ts[tr_v])
            Zte    = mr.transform(X_ts[te_v])
            ok_col = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
            mn, drw = mr_fold(Ztr[:, ok_col], Zte[:, ok_col], y[tr_v],
                              n_boot=N_BOOT, rng = np.random.default_rng([SEED, s, g, 5]))
            P_MR[s, te_v]    = mn
            P_MR_lo[s, te_v] = np.nanpercentile(drw, 2.5,  axis=1)
            P_MR_hi[s, te_v] = np.nanpercentile(drw, 97.5, axis=1)

    print(f"  loto snap {s:02d}/{N_SNAPS-1}  ({time.time()-t0:.1f}s)")

np.savez("probs_dev.npz",
         P_Fr=P_Fr, P_Fr_lo=P_Fr_lo, P_Fr_hi=P_Fr_hi,
         P_Fi=P_Fi, P_Fi_lo=P_Fi_lo, P_Fi_hi=P_Fi_hi,
         P_A=P_A,   P_A_lo=P_A_lo,   P_A_hi=P_A_hi,
         P_Bp=P_Bp, P_Bp_lo=P_Bp_lo, P_Bp_hi=P_Bp_hi,
         P_MR=P_MR, P_MR_lo=P_MR_lo, P_MR_hi=P_MR_hi,
         P_MR_raw=P_MR_raw, P_MR_raw_lo=P_MR_raw_lo, P_MR_raw_hi=P_MR_raw_hi,
         y=y.astype(np.int8), idx_dev=idx_dev, idx_hold=idx_hold)
print(f"\nprobs_dev.npz guardado  ({time.time()-t0:.1f}s total)")


# ── Holdout Tool 5 ──
print("\n── Holdout Tool 5 ──")
t0_h = time.time()

X_ts_full_raw_h = build_ts_snap_raw(data_tools, tool_id, hole_id, tstar, WIN_SAMP, MAX_DELAY)
X_ts_full_h     = build_ts_snap(features_tools, tool_id, hole_id, tstar, CH_MR, WIN_SAMP, MAX_DELAY)

for s in range(N_SNAPS):
    n_samp = (s + 1) * SNAP_SAMP
    n_r    = FACTOR_RAW * (s + 1)
    n_i    = FACTOR_IIR * (s + 1) * 6

    # Freq LR Raw
    mn, drw    = freq_fold(X_raw[s, idx_dev, :n_r], X_raw[s, idx_hold, :n_r],
                           y_dev, n_boot=N_DRAWS, rng = np.random.default_rng([SEED, s, 99, 0]))
    P_Fr_h[s]    = mn
    P_Fr_h_lo[s] = np.nanpercentile(drw, 2.5,  axis=1)
    P_Fr_h_hi[s] = np.nanpercentile(drw, 97.5, axis=1)

    # Freq LR IIR
    mn, drw    = freq_fold(X_iir[s, idx_dev, :n_i], X_iir[s, idx_hold, :n_i],
                           y_dev, n_boot=N_DRAWS, rng = np.random.default_rng([SEED, s, 99, 1]))
    P_Fi_h[s]    = mn
    P_Fi_h_lo[s] = np.nanpercentile(drw, 2.5,  axis=1)
    P_Fi_h_hi[s] = np.nanpercentile(drw, 97.5, axis=1)

    # Bayes LR Raw
    mn, drw    = bayes_fold(sm, X_raw[s, idx_dev, :n_r], X_raw[s, idx_hold, :n_r],
                            y_dev, n_draws=N_DRAWS, prior_sd=PRIOR_SD, rng = np.random.default_rng([SEED, s, 99, 2]))
    P_A_h[s]    = mn
    lo, hi = hdi_array(drw)
    P_A_h_lo[s] = lo
    P_A_h_hi[s] = hi

    # Bayes LR IIR
    mn, drw    = bayes_fold(sm, X_iir[s, idx_dev, :n_i], X_iir[s, idx_hold, :n_i],
                            y_dev, n_draws=N_DRAWS, prior_sd=PRIOR_SD, rng = np.random.default_rng([SEED, s, 99, 3]))
    P_Bp_h[s]    = mn
    lo, hi = hdi_array(drw)
    P_Bp_h_lo[s] = lo
    P_Bp_h_hi[s] = hi

    # MiniRocket Raw — Holdout
    X_ts_raw_h  = X_ts_full_raw_h[:, :, :n_samp]
    valid_raw_h = np.isfinite(X_ts_raw_h).all(axis=(1, 2))
    tr_v_r      = idx_dev[valid_raw_h[idx_dev]]
    te_v_r      = idx_hold[valid_raw_h[idx_hold]]
    if len(tr_v_r) > 0 and len(te_v_r) > 0 and len(np.unique(y[tr_v_r])) > 1:
        mr_raw = MiniRocket(random_state=42)
        mr_raw.fit(X_ts_raw_h[tr_v_r])
        Ztr    = mr_raw.transform(X_ts_raw_h[tr_v_r])
        Zte    = mr_raw.transform(X_ts_raw_h[te_v_r])
        ok_col = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
        mn, drw = mr_fold(Ztr[:, ok_col], Zte[:, ok_col], y[tr_v_r],
                          n_boot=N_BOOT, rng = np.random.default_rng([SEED, s, 99, 4]))
        loc_v_r = np.searchsorted(idx_hold, te_v_r)
        P_MR_raw_h[s, loc_v_r]    = mn
        P_MR_raw_h_lo[s, loc_v_r] = np.nanpercentile(drw, 2.5,  axis=1)
        P_MR_raw_h_hi[s, loc_v_r] = np.nanpercentile(drw, 97.5, axis=1)

    # MiniRocket IIR — Holdout
    X_ts_h  = X_ts_full_h[:, :, :n_samp]
    valid_h = np.isfinite(X_ts_h).all(axis=(1, 2))
    tr_v    = idx_dev[valid_h[idx_dev]]
    te_v    = idx_hold[valid_h[idx_hold]]
    if len(tr_v) > 0 and len(te_v) > 0 and len(np.unique(y[tr_v])) > 1:
        mr = MiniRocket(random_state=42)
        mr.fit(X_ts_h[tr_v])
        Ztr    = mr.transform(X_ts_h[tr_v])
        Zte    = mr.transform(X_ts_h[te_v])
        ok_col = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
        mn, drw = mr_fold(Ztr[:, ok_col], Zte[:, ok_col], y[tr_v],
                          n_boot=N_BOOT, rng = np.random.default_rng([SEED, s, 99, 5]))
        loc_v = np.searchsorted(idx_hold, te_v)
        P_MR_h[s, loc_v]    = mn
        P_MR_h_lo[s, loc_v] = np.nanpercentile(drw, 2.5,  axis=1)
        P_MR_h_hi[s, loc_v] = np.nanpercentile(drw, 97.5, axis=1)

    print(f"  hold snap {s:02d}/{N_SNAPS-1}  ({time.time()-t0_h:.1f}s)")

np.savez("probs_hold.npz",
         P_Fr=P_Fr_h, P_Fr_lo=P_Fr_h_lo, P_Fr_hi=P_Fr_h_hi,
         P_Fi=P_Fi_h, P_Fi_lo=P_Fi_h_lo, P_Fi_hi=P_Fi_h_hi,
         P_A=P_A_h,   P_A_lo=P_A_h_lo,   P_A_hi=P_A_h_hi,
         P_Bp=P_Bp_h, P_Bp_lo=P_Bp_h_lo, P_Bp_hi=P_Bp_h_hi,
         P_MR=P_MR_h, P_MR_lo=P_MR_h_lo, P_MR_hi=P_MR_h_hi,
         P_MR_raw=P_MR_raw_h, P_MR_raw_lo=P_MR_raw_h_lo, P_MR_raw_hi=P_MR_raw_h_hi,
         y=y_hold.astype(np.int8), idx_hold=idx_hold)
print(f"\nprobs_hold.npz guardado  ({time.time()-t0_h:.1f}s total)")

# %%
# ==== Merge Freq, Bayes & MiniRocket with TEASER ====
dev   = np.load("probs_dev.npz")
t_raw = np.load("teaser_output.npz")
t_iir = np.load("teaser_output_IIR.npz")

np.savez("probs_dev_tmp.npz", **{k: dev[k] for k in dev},
         P_TE=t_raw["P_TE"], P_TE_IIR=t_iir["P_TE_IRR"])
os.replace("probs_dev_tmp.npz", "probs_dev.npz")

hold  = np.load("probs_hold.npz")
np.savez("probs_hold_tmp.npz", **{k: hold[k] for k in hold},
         P_TE=t_raw["P_TE_h"], P_TE_IIR=t_iir["P_TE_IRR_h"])
os.replace("probs_hold_tmp.npz", "probs_hold.npz")