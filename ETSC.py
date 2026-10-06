#%%
# ==== Imports ====
import time
import json
import helper

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import cmdstanpy
from sklearn.linear_model      import LogisticRegression, RidgeClassifierCV
from sklearn.preprocessing     import StandardScaler
from sklearn.metrics           import accuracy_score, roc_auc_score, f1_score
from aeon.transformations.collection.convolution_based import MiniRocket

#%%
# ==== Setup ====
TOOLS     = [2, 3, 4, 5]
TOOLS_DEV = [2, 3, 4]
TOOL_HOLD = 5
SNAP_SAMP = 100
N_SNAPS   = 30
N_DRAWS   = 1000
C_FIXED   = 0.1
THR       = 0.5
N_BOOT    = 500
SNAPS_REP = np.arange(0, N_SNAPS, 2)   # snaps reportados: 0,2,4,…,18
RNG       = np.random.default_rng(42)
dt        = 1 / 10_000
MAX_DELAY = 65
IDX_MEAN  = [0, 3, 9, 12, 15]           # means ch0,ch1,ch3,ch4,ch5
CH_MR     = [0, 1, 3, 4, 5]             # canales MiniRocket (ch2 excluido)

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


def four_stats(x, dt):
    n  = len(x);  t = np.arange(n, dtype=np.float32) * dt
    tc = t - t.mean();  mu = x.mean()
    slope = float((tc * (x - mu)).sum() / ((tc * tc).sum() + 1e-12))
    return np.array([mu, x.std(), slope], dtype=np.float32)


def build_features(features_tools, tool_id, hole_id, tstar,
                   n_snaps=20, snap_samp=100, win_samp=None,
                   dt=1/10_000, max_delay=65):
    if win_samp is None:
        win_samp = n_snaps * snap_samp
    assert win_samp >= n_snaps * snap_samp
    n_ev  = len(tstar)
    X_raw = np.full((n_snaps, n_ev,  3), np.nan, dtype=np.float32)
    X_iir = np.full((n_snaps, n_ev, 18), np.nan, dtype=np.float32)
    for i in range(n_ev):
        tool = int(tool_id[i]);  h = int(hole_id[i])
        ts   = int(tstar[i]) - max_delay
        if ts < 0 or ts + win_samp > features_tools[tool].shape[2]:
            continue
        win = features_tools[tool][h, :, ts:ts + win_samp]
        for s in range(n_snaps):
            end = (s + 1) * snap_samp
            X_raw[s, i] = four_stats(win[0, :end], dt)
            X_iir[s, i] = np.concatenate([four_stats(win[ch, :end], dt)
                                           for ch in range(6)])
    return X_raw, X_iir


def build_ts_snap(features_tools, tool_id, hole_id, tstar,
                  channels, n_samp, max_delay=65):
    """Serie temporal acumulada. Retorna (n_ev, n_ch, n_samp)."""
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


def get_metrics(y, p, thr=0.5):
    return (accuracy_score(y, p >= thr),
            roc_auc_score(y, p),
            f1_score(y, p >= thr))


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


def bayes_fold(sm, X_tr, X_te, y_tr, n_draws=500):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    Xtr_z  = (X_tr - mu) / sd;  Xte_z = (X_te - mu) / sd
    dat    = {"N": len(y_tr), "D": X_tr.shape[1],
              "X": Xtr_z.tolist(), "y": y_tr.tolist()}
    opt    = sm.optimize(data=dat, jacobian = True)
    lap    = sm.laplace_sample(data=dat, jacobian = True, mode=opt, draws=n_draws,
                                )
    drw    = lap.draws_pd()
    Beta   = drw[[c for c in drw if c.startswith("beta[")]].values
    Alpha  = drw[[c for c in drw if c.startswith("alpha")]].values.ravel()
    valid  = np.isfinite(Beta).all(axis=1) & np.isfinite(Alpha)
    n_ok   = valid.sum()
    if n_ok == 0:
        return (np.full(len(Xte_z), 0.5, dtype=np.float32),
                np.full((len(Xte_z), n_draws), 0.5, dtype=np.float32))
    if n_ok < n_draws:
        idx   = np.random.choice(np.where(valid)[0], size=n_draws, replace=True)
        Beta  = Beta[idx];  Alpha = Alpha[idx]
    else:
        Beta  = Beta[valid];  Alpha = Alpha[valid]
    p_draws = 1 / (1 + np.exp(-(Xte_z @ Beta.T + Alpha)))
    return p_draws.mean(1).astype(np.float32), p_draws.astype(np.float32)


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

# Save events
WIN_SAMP_EV = N_SNAPS * SNAP_SAMP   
                                    
N_CH = len(features_tools[TOOLS[0]][0])   

raw_ev = np.full((n_all, WIN_SAMP_EV),        np.nan, dtype=np.float32)
iir_ev = np.full((n_all, N_CH, WIN_SAMP_EV),  np.nan, dtype=np.float32)

for i in range(n_all):
    tool = int(tool_id[i])
    h    = int(hole_id[i])
    ts   = int(tstar[i]) - MAX_DELAY
    sig  = features_tools[tool][h]            # (n_ch, n_samples)
    if ts < 0 or ts + WIN_SAMP_EV > sig.shape[1]:
        continue
    raw_ev[i]    = sig[0, ts : ts + WIN_SAMP_EV]    # ch0 = Fz
    iir_ev[i]    = sig[:,  ts : ts + WIN_SAMP_EV]   # todos los canales

np.savez("events.npz",
         raw  = raw_ev,
         iir  = iir_ev,
         y    = y.astype(np.int8),
         tool = tool_id.astype(np.int8),
         hole = hole_id.astype(np.int16))
print(f"events.npz  raw={raw_ev.shape}  iir={iir_ev.shape}")

X_raw, X_iir = build_features(
    features_tools, tool_id, hole_id, tstar,
    n_snaps=N_SNAPS, snap_samp=SNAP_SAMP, dt=dt, max_delay=MAX_DELAY
)

X_raw = X_raw[:, :, [0]]        # (20, n_all, 1) — media Fz
X_iir = X_iir[:, :, IDX_MEAN]   # (20, n_all, 5) — medias 5 canales

# ==== Leave-one-tool-out (LOTO) indexes =====
idx_dev = np.where(tool_id != TOOL_HOLD)[0]
y_dev   = y[idx_dev]
n_dev   = len(y_dev)
loto    = {g: {"tr": np.where((tool_id != g) & (tool_id != TOOL_HOLD))[0],
               "te": np.where(tool_id == g)[0]} for g in TOOLS_DEV}
g2loc   = {g: i for i, g in enumerate(idx_dev)}
te_loc  = lambda te: np.array([g2loc[i] for i in te])

# Stan model
sm = cmdstanpy.CmdStanModel(stan_file="src/logit_dyn.stan")


kw = dict(dtype=np.float32)
P_Ap    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A     = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A_lo  = np.full((N_SNAPS, n_all), np.nan, **kw)
P_A_hi  = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp    = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp_lo = np.full((N_SNAPS, n_all), np.nan, **kw)
P_Bp_hi = np.full((N_SNAPS, n_all), np.nan, **kw)
P_MR    = np.full((N_SNAPS, n_all), np.nan, **kw)
metric_rows = []


#%%
# ==== LOTO loop ====
t0 = time.time()
for s in range(N_SNAPS):
    n_samp   = (s + 1) * SNAP_SAMP          # n_samp = 100, 200, …, 3000
    draws_A  = np.full((n_dev, N_DRAWS), np.nan, **kw)
    draws_Bp = np.full((n_dev, N_DRAWS), np.nan, **kw)

    X_ts  = build_ts_snap(features_tools, tool_id, hole_id, tstar,
                          CH_MR, n_samp, MAX_DELAY)
    valid = np.isfinite(X_ts).all(axis=(1, 2))

    for g in TOOLS_DEV:
        tr, te = loto[g]["tr"], loto[g]["te"]
        tl     = te_loc(te)

        # A′ — LR frecuentist (Fz)
        sc    = StandardScaler()
        Xtr_s = sc.fit_transform(X_raw[s][tr])
        Xte_s = sc.transform(X_raw[s][te])
        clf   = LogisticRegression(C=C_FIXED, max_iter=1000, solver='lbfgs')
        clf.fit(Xtr_s, y[tr])
        P_Ap[s, te] = clf.predict_proba(Xte_s)[:, 1]

        # A — Bayesiano Fz
        mn, drw = bayes_fold(sm, X_raw[s, tr], X_raw[s, te], y[tr], N_DRAWS)
        P_A[s, te]    = mn
        P_A_lo[s, te] = np.percentile(drw, 2.5,  axis=1)
        P_A_hi[s, te] = np.percentile(drw, 97.5, axis=1)
        draws_A[tl]   = drw

        # B′ — Bayesiano IIR 5 canales
        mn, drw = bayes_fold(sm, X_iir[s, tr], X_iir[s, te], y[tr], N_DRAWS)
        P_Bp[s, te]    = mn
        P_Bp_lo[s, te] = np.percentile(drw, 2.5,  axis=1)
        P_Bp_hi[s, te] = np.percentile(drw, 97.5, axis=1)
        draws_Bp[tl]   = drw

        # C — MiniRocket IIR 5 channels
        tr_v = tr[valid[tr]];  te_v = te[valid[te]]
        if len(tr_v) > 0 and len(te_v) > 0:
            mr = MiniRocket(random_state=42)
            mr.fit(X_ts[tr_v])
            score = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)) \
                        .fit(mr.transform(X_ts[tr_v]), y[tr_v]) \
                        .decision_function(mr.transform(X_ts[te_v]))
            P_MR[s, te_v] = (1 / (1 + np.exp(-score))).astype(np.float32)

    # Metrics
    if s in SNAPS_REP:
        t_ms = (s + 1) * 10
        for p_arr, draws, nombre in [
            (P_Ap[s, idx_dev], None,      "A′ Freq"),
            (P_A [s, idx_dev], draws_A,   "A  Bayes"),
            (P_Bp[s, idx_dev], draws_Bp,  "B′ Bayes+IIR"),
            (P_MR[s, idx_dev], None,      "C  MiniRocket"),
        ]:
            acc, auc, f1 = get_metrics(y_dev, p_arr, THR)
            ci = (boot_ci(y_dev, p_arr, N_BOOT, THR, RNG)
                  if draws is None
                  else post_ci(y_dev, draws, THR))
            al, ah, ul, uh, fl, fh = ci
            metric_rows.append({"t (ms)": t_ms, "Model": nombre,
                                 "ACC": fmt(acc, al, ah),
                                 "AUC": fmt(auc, ul, uh),
                                 "F1" : fmt(f1,  fl, fh)})

    print(f"  snap {s:02d}/{N_SNAPS-1}  ({time.time()-t0:.1f}s)")

# ==== Results ====
df = pd.DataFrame(metric_rows)
print(df.to_string(index=False))
df.to_csv("metrics_loto.csv", index=False)

np.savez("probs_dev.npz",
         P_Ap=P_Ap, P_A=P_A, P_A_lo=P_A_lo, P_A_hi=P_A_hi,
         P_Bp=P_Bp, P_Bp_lo=P_Bp_lo, P_Bp_hi=P_Bp_hi,
         P_MR=P_MR, y_dev=y_dev, idx_dev=idx_dev)


#%%
# ==== Plot Results ====
ev = np.load("events.npz")
pr = np.load("probs_dev.npz")

y, idx = pr["y_dev"].astype(int), pr["idx_dev"]
PROBS  = {"Frequentist′":pr["P_Ap"], "Bayes Fz":pr["P_A"], "Bayes IRR":pr["P_Bp"], "MR":pr["P_MR"]}
S, FS  = 100, 10_000
T      = np.arange(1, pr["P_Ap"].shape[0]+1) * S/FS*1000

def metrics(y, p, B=500):
    rng = np.random.default_rng(0)
    m = lambda f,a,b: f(a,b>=0.5) if f!=roc_auc_score else f(a,b)
    bs = [[m(f,y[i:=rng.integers(0,len(y),len(y))],p[i])
           for f in (accuracy_score,roc_auc_score,f1_score)]
          for _ in range(B) if 0<y[i:=rng.integers(0,len(y),len(y))].sum()<len(y)]
    bs = np.array(bs)
    pt = [m(f,y,p) for f in (accuracy_score,roc_auc_score,f1_score)]
    return pt, np.nanpercentile(bs,2.5,0), np.nanpercentile(bs,97.5,0)

R = {m: [metrics(y[ok:=np.isfinite(P[s,idx])], P[s,idx][ok])
         for s in range(len(T))] for m,P in PROBS.items()}

C = {"Frequentist′":"#2a78d6","Bayes Fz":"#eb6834","Bayes IRR":"#1baf7a","MR":"#eda100"}
fz = ev["raw"][np.where((ev["tool"]==2)&(ev["hole"]==0))[0][0], :len(T)*S]
tfz= np.linspace(T[0],T[-1],len(fz))

fig,axes = plt.subplots(3,1,figsize=(9,7),sharex=True)
for ax,(ki,yt,yl) in zip(axes,[(0,"ACC",(0.1,.92)),(1,"AUC",(0.1,.95)),(2,"F1",(0,.92))]):
    fzn = yl[0]+(fz-fz.min())/(fz.max()-fz.min())*(yl[1]-yl[0])
    ax.fill_between(tfz,yl[0],fzn,color="#999",alpha=0.12,lw=0)
    ax.plot(tfz,fzn,color="#888",lw=0.7,alpha=0.3)
    for m,rv in R.items():
        pt,lo,hi = np.array([r[0][ki] for r in rv]),np.array([r[1][ki] for r in rv]),np.array([r[2][ki] for r in rv])
        ax.fill_between(T,lo,hi,color=C[m],alpha=0.2,lw=0)
        ax.plot(T,pt,color=C[m],lw=2,label=m)
    ax.axvline(90,color="#444",lw=0.9,ls="--",alpha=0.5)
    ax.axvline(210,color="#b00",lw=0.9,ls="--",alpha=0.5)
    ax.axhline(0.5,color="#ccc",lw=0.6,ls=":")
    ax.set(ylim=yl,ylabel=yt); ax.spines[["top","right"]].set_visible(False)

axes[0].legend(loc = "bottom-left",ncol=2,fontsize=8,frameon=False)

axes[-1].set_xlabel("t (ms)"); axes[-1].set_xticks(T[::2])
fig.suptitle("ETSC · Dev LOTO T2–T4",fontweight="bold")
fig.tight_layout()
#fig.savefig("ETSC_figure.pdf",dpi=300,bbox_inches="tight")
plt.show()
