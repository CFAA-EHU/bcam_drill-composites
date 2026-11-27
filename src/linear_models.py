# === Imports ===
import os
import warnings

import numpy as np
import cmdstanpy
from joblib import Parallel, delayed
from scipy import special                          # special.expit (module reference: safe for joblib workers)
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.model_selection import GroupKFold

import helper

# Silence known, harmless warnings here and in the parallel workers (they inherit the environment):
# RuntimeWarning (nanpercentile on rows without data), UserWarning (sklearn: l1_ratio unused with l2),
# DeprecationWarning (sklearn: float(C_) on a 1-element array).
os.environ["PYTHONWARNINGS"] = "ignore::RuntimeWarning,ignore::UserWarning,ignore::DeprecationWarning"
warnings.simplefilter("ignore", (RuntimeWarning, UserWarning, DeprecationWarning))
cmdstanpy.disable_logging()                                   # no per-chain INFO messages

# === Data ===
# events.npz: 200 ms windows from the detected instant t* (10 kHz) and their metadata.
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
EVENTS_FILE = os.path.join(ROOT, "events.npz")
STAN_FILE   = os.path.join(ROOT, "src", "logit_dyn.stan")
OUT_DIR     = os.path.join(ROOT, "results")

E        = np.load(EVENTS_FILE)
raw_ev   = E["raw"].astype(np.float32)
iir_ev   = E["iir"].astype(np.float32)
y        = E["y"].astype(int)
tool_id  = E["tool"].astype(int)
hole_id  = E["hole"].astype(int)
row_pos  = E["row_pos"].astype(int)
reserved = E["reserved"].astype(bool)
hole_uid = helper.hole_uid(tool_id, hole_id)       # bootstrap unit
n_all    = len(y)

# === Constants & Setup ===
SNAP_SAMP  = 100                                   # samples per snapshot at 10 kHz
N_SNAPS    = 20                                    # 200 ms window
SEED       = 42
FACTOR_RAW = 10                                    # samples per snapshot (raw, 1 channel)
FACTOR_IIR = 5                                     # samples per snapshot and channel (iir, 6 channels)
N_BOOT     = 500                                   # bootstrap replicates over holes (Freq LR)
N_DRAWS    = 500                                   # Laplace draws (Bayes LR)
PRIOR_SD   = 1.0                                   # N(0, 1) prior on coefficients and intercept
CS_GRID    = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000]
TOOLS      = [2, 3, 4, 5]
REP_ID     = {"raw": 0, "iir": 1}                  # part of the random-number seeds
MODELS     = ("freq", "bayes")
N_JOBS     = 4                                     # parallel tasks (representation x excluded tool)

dev   = ~reserved
folds = {g: {"tr":   np.flatnonzero(dev & (tool_id != g)),
             "te":   np.flatnonzero(dev & (tool_id == g)),
             "hold": np.flatnonzero(reserved & (tool_id == g))}
         for g in TOOLS}


# === Functions ===
def build_features(raw_ev, iir_ev):
    """Cumulative subsampling per snapshot, with the same indices for every event.
    Snapshot s keeps FACTOR_RAW*(s+1) raw samples and FACTOR_IIR*(s+1) samples of each IIR channel."""
    n_ev, n_ch = raw_ev.shape[0], iir_ev.shape[1]
    X_raw = np.full((N_SNAPS, n_ev, FACTOR_RAW * N_SNAPS),        np.nan, dtype=np.float32)
    X_iir = np.full((N_SNAPS, n_ev, FACTOR_IIR * N_SNAPS * n_ch), np.nan, dtype=np.float32)
    rng   = np.random.default_rng([SEED])
    idx_r = np.empty(0, dtype=np.int64)
    idx_i = np.empty(0, dtype=np.int64)
    for s in range(N_SNAPS):
        block = np.arange(s * SNAP_SAMP, (s + 1) * SNAP_SAMP)
        idx_r = np.concatenate([idx_r, np.sort(rng.choice(block, FACTOR_RAW, replace=False))])
        idx_i = np.concatenate([idx_i, np.sort(rng.choice(block, FACTOR_IIR, replace=False))])
        X_raw[s, :, :len(idx_r)]        = raw_ev[:, idx_r]
        X_iir[s, :, :len(idx_i) * n_ch] = iir_ev[:, :, idx_i].reshape(n_ev, -1)
    return X_raw, X_iir


def standardise(X_tr, X_te):
    """z-score with the training mean and standard deviation."""
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    return (X_tr - mu) / sd, (X_te - mu) / sd


def freq_fold(Xtr, Xte, y_tr, groups_cv, groups_boot, rng):
    """Freq LR: C by inner CV grouped by row position (log-loss); N_BOOT refits on bootstrap
    samples of holes with that C. Returns (mean, 2.5 and 97.5 percentiles, chosen C)."""
    cv = LogisticRegressionCV(
        Cs=CS_GRID, l1_ratios=(0,), scoring="neg_log_loss",
        cv=list(GroupKFold(n_splits=len(np.unique(groups_cv))).split(Xtr, y_tr, groups_cv)),
        solver="lbfgs", max_iter=1000, random_state=0,
    ).fit(Xtr, y_tr)
    C   = float(np.ravel(cv.C_)[0])
    clf = LogisticRegression(C=C, solver="lbfgs", l1_ratio=0.0, max_iter=500)

    ug    = np.unique(groups_boot)
    by_g  = {g: np.flatnonzero(groups_boot == g) for g in ug}
    draws = np.full((len(Xte), N_BOOT), np.nan, dtype=np.float32)
    for b in range(N_BOOT):
        idx = np.concatenate([by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y_tr[idx])) < 2:
            continue
        draws[:, b] = clf.fit(Xtr[idx], y_tr[idx]).predict_proba(Xte)[:, 1]
    return (np.nanmean(draws, axis=1), np.nanpercentile(draws, 2.5, axis=1),
            np.nanpercentile(draws, 97.5, axis=1), C)


def hdi(draws, prob=0.95):
    """Highest-density interval per event (shortest interval holding floor(prob*n) + 1 draws)."""
    d      = np.sort(draws, axis=1)
    n      = d.shape[1]
    n_incl = int(np.floor(prob * n))
    best   = np.argmin(d[:, n_incl:] - d[:, :n - n_incl], axis=1)
    rows   = np.arange(len(d))
    return d[rows, best], d[rows, best + n_incl]


def bayes_fold(sm, Xtr, Xte, y_tr, rng, stan_seed):
    """Bayes LR: Laplace approximation at the posterior mode (Stan), N(0, PRIOR_SD) priors.
    Returns (posterior mean of P(Al), 95 % HDI)."""
    dat  = {"N": len(y_tr), "D": Xtr.shape[1], "X": Xtr.tolist(), "y": y_tr.tolist(), "prior_sd": PRIOR_SD}
    opt  = sm.optimize(data=dat, jacobian=True, seed=stan_seed)
    lap  = sm.laplace_sample(data=dat, jacobian=True, mode=opt, draws=N_DRAWS, seed=stan_seed)
    drw  = lap.draws_pd()
    Beta  = drw[[c for c in drw if c.startswith("beta[")]].values
    Alpha = drw[[c for c in drw if c.startswith("alpha")]].values.ravel()
    valid = np.flatnonzero(np.isfinite(Beta).all(axis=1) & np.isfinite(Alpha))
    idx   = rng.choice(valid, size=N_DRAWS, replace=len(valid) < N_DRAWS)
    draws = special.expit(Xte @ Beta[idx].T + Alpha[idx]).astype(np.float32)
    lo, hi = hdi(draws)
    return draws.mean(axis=1), lo, hi


def run_task(rep, g, X_feat, n_per_snap):
    """All snapshots for one representation and one excluded tool (development + hold-out rows)."""
    cmdstanpy.disable_logging()                                # also inside each worker
    k   = REP_ID[rep]
    tr  = folds[g]["tr"]
    te  = np.concatenate([folds[g]["te"], folds[g]["hold"]])
    sm  = cmdstanpy.CmdStanModel(stan_file=STAN_FILE) if "bayes" in MODELS else None
    out = {f"{m}_{q}": np.full((N_SNAPS, len(te)), np.nan, dtype=np.float32)
           for m in MODELS for q in ("mean", "lo", "hi")}
    C   = np.full(N_SNAPS, np.nan)
    for s in range(N_SNAPS):
        n_f      = n_per_snap * (s + 1)
        Xtr, Xte = standardise(X_feat[s, tr, :n_f], X_feat[s, te, :n_f])
        if "freq" in MODELS:
            mn, lo, hi, C[s] = freq_fold(Xtr, Xte, y[tr], row_pos[tr], hole_uid[tr],
                                         rng=np.random.default_rng([SEED, s, g, 0, k]))
            out["freq_mean"][s], out["freq_lo"][s], out["freq_hi"][s] = mn, lo, hi
        if "bayes" in MODELS:
            mn, lo, hi = bayes_fold(sm, Xtr, Xte, y[tr], rng=np.random.default_rng([SEED, s, g, 1, k]),
                                    stan_seed=SEED * 10_000 + s * 100 + g * 10 + k)
            out["bayes_mean"][s], out["bayes_lo"][s], out["bayes_hi"][s] = mn, lo, hi
        print(f"  {rep} T{g} snap {s + 1:02d}/{N_SNAPS}  C_freq = {C[s]:g}", flush=True)
    return rep, g, te, out, C


# === Script ===
X_raw, X_iir = build_features(raw_ev, iir_ev)
REPS  = {"raw": (X_raw, FACTOR_RAW), "iir": (X_iir, FACTOR_IIR * iir_ev.shape[1])}
if "bayes" in MODELS:
    cmdstanpy.CmdStanModel(stan_file=STAN_FILE)    # compile once before the parallel tasks
tasks = Parallel(n_jobs=N_JOBS)(delayed(run_task)(rep, g, *REPS[rep]) for rep in REPS for g in TOOLS)


# === Results ===
os.makedirs(OUT_DIR, exist_ok=True)
P = {f"{m}_{rep}_{q}": np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
     for m in MODELS for rep in REPS for q in ("mean", "lo", "hi")}
C = {f"freq_{rep}_C": np.full((N_SNAPS, len(TOOLS)), np.nan) for rep in REPS}
for rep, g, te, out, c in tasks:
    for key, v in out.items():
        m, q = key.split("_")
        P[f"{m}_{rep}_{q}"][:, te] = v
    C[f"freq_{rep}_C"][:, TOOLS.index(g)] = c

meta = {k: E[k] for k in ("y", "tool", "hole", "ev", "plate", "row_uid", "row_pos", "reserved")}
meta["tools_order"] = np.array(TOOLS)
SETS = {"develop": dev, "holdout": reserved}
for name, sel in SETS.items():
    np.savez(os.path.join(OUT_DIR, f"results_lr_{name}.npz"),
             **{k: np.where(sel, v, np.nan).astype(np.float32) for k, v in P.items()}, **C, **meta)

print(f"\n{'model':10s} {'set':8s} {'Acc (%)':>8s} {'t (ms)':>8s} {'HM':>6s} {'Forced (%)':>11s}   (interval rule, tau = 0.95)")
for m in MODELS:
    for rep in REPS:
        for name, sel in SETS.items():
            D, pred, forced = helper.stop_rule(P[f"{m}_{rep}_mean"][:, sel], P[f"{m}_{rep}_lo"][:, sel],
                                               P[f"{m}_{rep}_hi"][:, sel], 0.95, rule="interval")
            a = helper.aggregate(helper.event_outcomes(D, pred, forced, y[sel]), N_SNAPS)
            print(f"{m + '_' + rep:10s} {name:8s} {100 * a['acc']:8.1f} {a['t_ms']:8.1f} {a['hm']:6.3f} "
                  f"{100 * a['forced']:11.1f}")