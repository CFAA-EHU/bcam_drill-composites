#%%
import time
import numpy as np
from aeon.classification.early_classification import TEASER
from aeon.classification.interval_based import TimeSeriesForestClassifier
from sklearn.model_selection import GroupKFold

# ==== Load data ====

TOOLS       = [2, 3, 4, 5]
SNAP_SAMP   = 100
N_SNAPS     = 20
WIN_SAMP    = N_SNAPS * SNAP_SAMP
CLASS_PTS   = [(s + 1) * SNAP_SAMP for s in range(N_SNAPS)]
SEED        = 42
GRID_N_EST  = [25, 50, 100]   # ampliar si el máximo resulta elegido en la mayoría de folds
N_INNER     = 3               # folds internos agrupados por fila
RUN_HOLDOUT = False           # mismo interruptor que en ETSC.py

#%%
# ==== Functions ====
def hm_score(acc, snap):
    early = 1.0 - (snap + 1) / N_SNAPS
    d = acc + early
    return 2.0 * acc * early / d if d > 0 else 0.0


def teaser_fold(X_tr, X_te, y_tr, n_estimator, seed=SEED):

    n_te = X_te.shape[0]

    P = np.full((N_SNAPS, n_te), np.nan, dtype=np.float32)
    D = np.full(n_te, -1, dtype=np.int8)

    ok_tr = np.isfinite(X_tr).all(axis=(1, 2))
    ok_te = np.isfinite(X_te).all(axis=(1, 2))

    if ok_tr.sum() == 0:
        raise ValueError("No valid events on data")

    if len(np.unique(y_tr[ok_tr])) < 2:
        raise ValueError("Training set does not contain both classes")

    if ok_te.sum() == 0:
        raise ValueError("Test set does no contain both classes")

    te_idx = np.where(ok_te)[0]
    X_open = X_te[te_idx].copy()

    clf = TEASER(
        classification_points=CLASS_PTS, 
        estimator=TimeSeriesForestClassifier(
            n_estimators=n_estimator,
            random_state=seed
        ),
        random_state=seed
    )

    clf.fit(X_tr[ok_tr], y_tr[ok_tr])
    class1_idx = np.flatnonzero(clf.classes_ == 1)[0]
    clf.reset_state_info()

    # Index for valid data
    open_idx = np.arange(len(te_idx))

    locked_p = np.full(len(te_idx), np.nan, dtype=np.float32)
    decided = np.zeros(len(te_idx), dtype=bool)

    for s in range(N_SNAPS):

        n_samp = (s + 1) * SNAP_SAMP

        proba, decisions = clf.update_predict_proba(
            X_open[:, :, :n_samp]
        )

        p1 = proba[:, class1_idx].astype(np.float32)

        # Decisiones nuevas en el conjunto que sigue abierto
        newly = decisions

        global_idx = open_idx[newly]

        locked_p[global_idx] = p1[newly]
        D[te_idx[global_idx]] = s
        decided[global_idx] = True

        # For last snap complete results
        if s == N_SNAPS - 1 and len(open_idx) > 0:

            still = ~newly

            if np.any(still):
                remaining_idx = open_idx[still]

                locked_p[remaining_idx] = p1[still]
                D[te_idx[remaining_idx]] = s
                decided[remaining_idx] = True

        
        P[s, te_idx[decided]] = locked_p[decided]

        if s < N_SNAPS - 1:
            X_open, open_idx, _ = clf.split_indices_and_filter(
                X_open, open_idx, decisions
            )

        if len(open_idx) == 0:
            for future_s in range(s + 1, N_SNAPS):
                P[future_s, te_idx[decided]] = locked_p[decided]
            break

    return P, D

def eval_metric(P, D, y_te, eligible):

    valid = eligible & (D >= 0)

    # No filter undecided events
    if valid.sum() != eligible.sum():
        return 0.0

    if valid.sum() == 0:
        return 0.0

    idx = np.where(valid)[0]
    pred = (P[D[idx], idx] >= 0.5).astype(int)
    acc = np.mean(pred == y_te[idx])
    earliness = np.mean((D[idx] + 1) / N_SNAPS)
    early = 1.0 - earliness
    denom = acc + early

    return float(2 * acc * early / denom) if denom > 0 else 0.0

def select_n_est(X, tr, groups, grid, n_splits=N_INNER):
    splits = list(GroupKFold(n_splits=n_splits).split(tr, groups=groups[tr]))
    scores = {}
    for ne in grid:
        sc = []
        for itr, iva in splits:
            a, b     = tr[itr], tr[iva]
            P_v, D_v = teaser_fold(X[a], X[b], y[a], n_estimator=ne)
            eligible = np.isfinite(X[b]).all(axis=(1, 2))
            sc.append(eval_metric(P_v, D_v, y[b], eligible))
        scores[ne] = float(np.mean(sc))
    return max(scores, key=scores.get), scores

#%%
# ==== Load events ====
ev       = np.load("events.npz")
y        = ev["y"].astype(int)
tool_id  = ev["tool"].astype(int)
hole_id  = ev["hole"].astype(int)
row_pos  = ev["row_pos"].astype(int)
reserved = ev["reserved"].astype(bool)
n_all    = len(y)
print(f"Eventos: {n_all}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}  reservados:{reserved.sum()}")

raw_ev = ev["raw"][:, np.newaxis, :WIN_SAMP].astype(np.float32)
iir_ev = ev["iir"][:, :, :WIN_SAMP].astype(np.float32)
assert raw_ev.shape[-1] == WIN_SAMP and iir_ev.shape[-1] == WIN_SAMP, \
    "events.npz no tiene ventanas de 2000 muestras: vuelve a ejecutar ETSC.py con N_SNAPS = 20"

# ==== LOTO-4 sobre filas no reservadas (mismos folds que ETSC.py) ====
dev = ~reserved
folds = {g: {"tr":   np.where(dev & (tool_id != g))[0],
             "te":   np.where(dev & (tool_id == g))[0],
             "hold": np.where(reserved & (tool_id == g))[0]}
         for g in TOOLS}

#%%
# ==== LOTO-4 con selección interna de n_estimators ====
results = {}
for rep, X_all in [("raw", raw_ev), ("iir", iir_ev)]:
    name    = f"teaser_{rep}"
    P_TE    = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
    D_TE    = np.full(n_all, -1, dtype=np.int8)
    best_ne = {}
    print(f"\n── {name} ──")
    t0 = time.time()

    for g in TOOLS:
        tr = folds[g]["tr"]
        te = folds[g]["te"]
        if RUN_HOLDOUT:
            te = np.concatenate([te, folds[g]["hold"]])

        ne, sc     = select_n_est(X_all, tr, row_pos, GRID_N_EST)
        best_ne[g] = ne

        P_te, D_te = teaser_fold(X_all[tr], X_all[te], y[tr], n_estimator=ne, seed=SEED)
        P_TE[:, te] = P_te
        D_TE[te]    = D_te
        print(f"  fold tool {g}  n_est={ne}  HM interna={sc}  ({time.time()-t0:.1f}s)")

    results[f"{name}_mean"]  = P_TE
    results[f"{name}_D"]     = D_TE
    results[f"{name}_n_est"] = np.array([best_ne[g] for g in TOOLS], dtype=np.int32)

#%%
# ==== Guardado ====
out = "teaser_final.npz" if RUN_HOLDOUT else "teaser_loto4.npz"
np.savez(out, **results,
         y=y.astype(np.int8), tool=tool_id, hole=hole_id,
         row_pos=row_pos, reserved=reserved, tools_order=np.array(TOOLS))
print(f"\nGuardado: {out}")