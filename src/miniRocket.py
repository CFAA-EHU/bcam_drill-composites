# === Imports ===
import os

# One BLAS thread per process: the parallelism is across tasks (see N_JOBS). Must be set before numpy.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.model_selection import GroupKFold

import helper

# Silence known, harmless warnings here and in the parallel workers (they inherit the environment):
# RuntimeWarning (nanpercentile on rows without data), UserWarning / DeprecationWarning (sklearn).
os.environ["PYTHONWARNINGS"] = "ignore::RuntimeWarning,ignore::UserWarning,ignore::DeprecationWarning"
warnings.simplefilter("ignore", (RuntimeWarning, UserWarning, DeprecationWarning))

# === Data ===
# events.npz: 200 ms windows from the detected instant t* (10 kHz) and their metadata.
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
EVENTS_FILE = os.path.join(ROOT, "events.npz")
OUT_DIR     = os.path.join(ROOT, "results")
TMP_DIR     = os.path.join(OUT_DIR, "minirocket_tasks")                     # one file per finished task

E        = np.load(EVENTS_FILE)
y        = E["y"].astype(int)
tool_id  = E["tool"].astype(int)
hole_id  = E["hole"].astype(int)
row_pos  = E["row_pos"].astype(int)
reserved = E["reserved"].astype(bool)
hole_uid = helper.hole_uid(tool_id, hole_id)       # bootstrap unit
n_all    = len(y)
TS       = {"raw": E["raw"][:, None, :].astype(np.float32),     # (events, channels, samples)
            "iir": E["iir"].astype(np.float32)}                 # all 6 channels

# === Constants & Setup ===
SNAP_SAMP = 100                                    # samples per snapshot at 10 kHz
N_SNAPS   = 20                                     # 200 ms window
SEED      = 42
N_BOOT    = 500                                    # bootstrap replicates over holes
CS_GRID   = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]   # same grid for all models
TOOLS     = [2, 3, 4, 5]
REP_ID    = {"raw": 0, "iir": 1}                   # part of the random-number seeds
N_JOBS    = 4                                      # parallel tasks (representation x excluded tool); <= physical cores

dev   = ~reserved
folds = {g: {"tr":   np.flatnonzero(dev & (tool_id != g)),
             "te":   np.flatnonzero(dev & (tool_id == g)),
             "hold": np.flatnonzero(reserved & (tool_id == g))}
         for g in TOOLS}


# === Functions ===
def mr_fold(Ztr, Zte, y_tr, groups_cv, groups_boot, rng):
    """LR on MiniRocket features (not standardised): C by inner CV grouped by row position (log-loss);
    N_BOOT refits on bootstrap samples of holes with that C. Returns (mean, 2.5 and 97.5 percentiles, C)."""
    cv = LogisticRegressionCV(
        Cs=CS_GRID, l1_ratios=(0,), scoring="neg_log_loss",
        cv=list(GroupKFold(n_splits=len(np.unique(groups_cv))).split(Ztr, y_tr, groups_cv)),
        solver="lbfgs", max_iter=1000,
    ).fit(Ztr, y_tr)
    C   = float(np.ravel(cv.C_)[0])
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=500)

    ug    = np.unique(groups_boot)
    by_g  = {g: np.flatnonzero(groups_boot == g) for g in ug}
    draws = np.full((len(Zte), N_BOOT), np.nan, dtype=np.float32)
    for b in range(N_BOOT):
        idx = np.concatenate([by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y_tr[idx])) < 2:
            continue
        draws[:, b] = clf.fit(Ztr[idx], y_tr[idx]).predict_proba(Zte)[:, 1]
    return (np.nanmean(draws, axis=1), np.nanpercentile(draws, 2.5, axis=1),
            np.nanpercentile(draws, 97.5, axis=1), C)


def run_task(rep, g):
    """All snapshots for one representation and one excluded tool (development + hold-out rows).
    The result is saved to TMP_DIR, so an interrupted run resumes from the unfinished tasks."""
    path = os.path.join(TMP_DIR, f"mr_{rep}_T{g}.npz")
    if os.path.exists(path):
        print(f"  {rep} T{g}: already done, skipped", flush=True)
        return path
    k   = REP_ID[rep]
    tr  = folds[g]["tr"]
    te  = np.concatenate([folds[g]["te"], folds[g]["hold"]])
    out = {q: np.full((N_SNAPS, len(te)), np.nan, dtype=np.float32) for q in ("mean", "lo", "hi")}
    C   = np.full(N_SNAPS, np.nan)
    t0  = time.time()
    for s in range(N_SNAPS):
        X        = TS[rep][:, :, :(s + 1) * SNAP_SAMP]
        mr       = MiniRocket(random_state=SEED).fit(X[tr])
        Ztr, Zte = mr.transform(X[tr]), mr.transform(X[te])
        ok       = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
        out["mean"][s], out["lo"][s], out["hi"][s], C[s] = mr_fold(
            Ztr[:, ok], Zte[:, ok], y[tr], row_pos[tr], hole_uid[tr],
            rng=np.random.default_rng([SEED, s, g, 2, k]))
        print(f"  {rep} T{g} snap {s + 1:02d}/{N_SNAPS}  C = {C[s]:g}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    np.savez(path, te=te, C=C, **out)
    return path


# === Script ===
os.makedirs(TMP_DIR, exist_ok=True)
paths = Parallel(n_jobs=N_JOBS)(delayed(run_task)(rep, g) for rep in TS for g in TOOLS)


# === Results ===
P = {f"mrocket_{rep}_{q}": np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
     for rep in TS for q in ("mean", "lo", "hi")}
C = {f"mrocket_{rep}_C": np.full((N_SNAPS, len(TOOLS)), np.nan) for rep in TS}
for rep in TS:
    for j, g in enumerate(TOOLS):
        r = np.load(os.path.join(TMP_DIR, f"mr_{rep}_T{g}.npz"))
        for q in ("mean", "lo", "hi"):
            P[f"mrocket_{rep}_{q}"][:, r["te"]] = r[q]
        C[f"mrocket_{rep}_C"][:, j] = r["C"]

meta = {k: E[k] for k in ("y", "tool", "hole", "ev", "plate", "row_uid", "row_pos", "reserved")}
meta["tools_order"] = np.array(TOOLS)
SETS = {"develop": dev, "holdout": reserved}
for name, sel in SETS.items():
    np.savez(os.path.join(OUT_DIR, f"results_mr_{name}.npz"),
             **{k: np.where(sel, v, np.nan).astype(np.float32) for k, v in P.items()}, **C, **meta)

print(f"\n{'model':12s} {'set':8s} {'Acc (%)':>8s} {'t (ms)':>8s} {'HM':>6s} {'Forced (%)':>11s}   (interval rule, tau = 0.95)")
for rep in TS:
    for name, sel in SETS.items():
        D, pred, forced = helper.stop_rule(P[f"mrocket_{rep}_mean"][:, sel], P[f"mrocket_{rep}_lo"][:, sel],
                                           P[f"mrocket_{rep}_hi"][:, sel], 0.95, rule="interval")
        a = helper.aggregate(helper.event_outcomes(D, pred, forced, y[sel]), N_SNAPS)
        print(f"{'mrocket_' + rep:12s} {name:8s} {100 * a['acc']:8.1f} {a['t_ms']:8.1f} {a['hm']:6.3f} "
              f"{100 * a['forced']:11.1f}")