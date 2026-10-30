#%%
import time
import json
import numpy as np
import helper
from aeon.classification.early_classification import TEASER
from aeon.classification.interval_based import TimeSeriesForestClassifier

TOOLS     = [2, 3, 4, 5]
TOOLS_DEV = [2, 3]
TOOL_HOLD = 5
SNAP_SAMP = 100
N_SNAPS   = 20
WIN_SAMP  = N_SNAPS * SNAP_SAMP
CLASS_PTS = [(s + 1) * SNAP_SAMP for s in range(N_SNAPS)]
SEED      = 42
GRID_N_EST  = GRID_N_EST = [3, 5, 8, 12, 25]
INNER_VAL   = TOOLS[2]    # Tool 4 como fold de validación interna
MAX_DELAY = 65

#%%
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
        raise ValueError("No hay eventos válidos de entrenamiento.")

    if len(np.unique(y_tr[ok_tr])) < 2:
        raise ValueError("El entrenamiento no contiene ambas clases.")

    if ok_te.sum() == 0:
        raise ValueError("No hay eventos válidos de test.")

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

    # Índices relativos al conjunto de test válido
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

        # En el último snapshot, completar los casos restantes
        if s == N_SNAPS - 1 and len(open_idx) > 0:

            still = ~newly

            if np.any(still):
                remaining_idx = open_idx[still]

                locked_p[remaining_idx] = p1[still]
                D[te_idx[remaining_idx]] = s
                decided[remaining_idx] = True

        # Guardar las probabilidades ya bloqueadas
        P[s, te_idx[decided]] = locked_p[decided]

        # Actualizar el conjunto de eventos pendientes
        if s < N_SNAPS - 1:
            X_open, open_idx, _ = clf.split_indices_and_filter(
                X_open, open_idx, decisions
            )

        if len(open_idx) == 0:
            # Mantener las probabilidades bloqueadas en snapshots futuros
            for future_s in range(s + 1, N_SNAPS):
                P[future_s, te_idx[decided]] = locked_p[decided]
            break

    return P, D

def eval_metric(P, D, y_te, eligible):

    valid = eligible & (D >= 0)

    # No permitir que se ignoren eventos elegibles sin decisión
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



#%%
# ── Data Loading ──────────────────────────────────────────────
ev      = np.load("events.npz")
y       = ev["y"].astype(int)
tool_id = ev["tool"].astype(int)
hole_id = ev["hole"].astype(int)
n_all   = len(y)
print(f"Eventos: {n_all}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}")

# raw empieza en t*            → primeras WIN_SAMP muestras + dim canal
raw_ev = ev["raw"][:, np.newaxis, :WIN_SAMP].astype(np.float32)  # (n_all, 1, 2000)

# iir empieza en t*-MAX_DELAY → saltar 65 muestras para alinear con raw
iir_ev = ev["iir"][:, :, MAX_DELAY : MAX_DELAY + WIN_SAMP].astype(np.float32)  # (n_all, 6, 2000)

# ── Índices ───────────────────────────────────────────────────
idx_dev  = np.where(tool_id != TOOL_HOLD)[0]
idx_hold = np.where(tool_id == TOOL_HOLD)[0]
y_dev    = y[idx_dev]

loto = {g: {
    "tr": np.where((tool_id != g) & (tool_id != TOOL_HOLD))[0],
    "te": np.where(tool_id == g)[0],
} for g in TOOLS_DEV}

inner_tr = np.where((tool_id != INNER_VAL) & (tool_id != TOOL_HOLD))[0]
inner_te = np.where(tool_id == INNER_VAL)[0]

#%%
print("=" * 60)
print(f"GRID SEARCH  (inner val = Tool {INNER_VAL},"
      f" tr={len(inner_tr)}, te={len(inner_te)})")
print("=" * 60)

best = {}   # preproc → best n_estimators

for preproc, X_all in [("Raw", raw_ev), ("IIR", iir_ev)]:
    print(f"\n── {preproc} ──")
    best_ne, best_sc = None, -1.0
    for ne in GRID_N_EST:
        t0 = time.time()
        P_v, D_v = teaser_fold(X_all[inner_tr], X_all[inner_te],
                                y[inner_tr], n_estimator=ne)
        
        eligible_inner = np.isfinite(X_all[inner_te]).all(axis=(1, 2))
        sc = eval_metric(P_v, D_v, y[inner_te], eligible_inner)
        dt = time.time() - t0
        print(f"  n_est={ne:4d}  mean_HM={sc:.4f}  ({dt:.1f}s)")
        if sc > best_sc:
            best_sc, best_ne = sc, ne
    print(f"  → MEJOR n_est={best_ne}  mean_HM={best_sc:.4f}")
    best[preproc] = best_ne


#%%
print("\n" + "=" * 60)
print("LOTO + HOLDOUT con mejores hiperparámetros")
print("=" * 60)

loto_arrays = {}    # acumula Raw e IIR antes de guardar
hold_arrays = {}

for preproc, X_all in [("Raw", raw_ev), ("IIR", iir_ev)]:
    ne     = best[preproc]
    suffix = "" if preproc == "Raw" else "_IRR"
    print(f"\n── TEASER-{preproc}  n_est={ne} ──")
    t0 = time.time()

    # ── LOTO ──────────────────────────────────────────────────
    P_TE = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)
    D_TE = np.full(n_all, -1,               dtype=np.int8)

    for g in TOOLS_DEV:
        tr, te      = loto[g]["tr"], loto[g]["te"]
        eligible_te = np.isfinite(X_all[te]).all(axis=(1, 2))
        print(f"  fold tool {g}  tr={len(tr)}  te={len(te)}"
              f"  eligible={eligible_te.sum()}", end="", flush=True)

        P_te, D_te = teaser_fold(X_all[tr], X_all[te], y[tr], n_estimator=ne)
        P_TE[:, te] = P_te
        D_TE[te]    = D_te

        decided_te = (D_te >= 0)[eligible_te]
        print(f"  decided={decided_te.sum()}/{eligible_te.sum()}"
              f"  ({time.time()-t0:.1f}s)")

    # ── Holdout ───────────────────────────────────────────────
    eligible_hold = np.isfinite(X_all[idx_hold]).all(axis=(1, 2))
    print(f"  holdout  tr={len(idx_dev)}  te={len(idx_hold)}"
          f"  eligible={eligible_hold.sum()}", end="", flush=True)

    P_hold, D_hold = teaser_fold(X_all[idx_dev], X_all[idx_hold],
                                  y_dev, n_estimator=ne)

    decided_hold = (D_hold >= 0)[eligible_hold]
    print(f"  decided={decided_hold.sum()}/{eligible_hold.sum()}"
          f"  ({time.time()-t0:.1f}s)")

    # ── Acumular ──────────────────────────────────────────────
    loto_arrays[f"P_TE{suffix}"]   = P_TE
    loto_arrays[f"D_TE{suffix}"]   = D_TE
    loto_arrays[f"n_est{suffix}"]  = np.int32(ne)

    hold_arrays[f"P_TE{suffix}_h"] = P_hold
    hold_arrays[f"D_TE{suffix}_h"] = D_hold
    hold_arrays[f"n_est{suffix}"]  = np.int32(ne)

# ── Guardar (2 archivos) ───────────────────────────────────────
np.savez("teaser_dev.npz",
         **loto_arrays,
         y=y, idx_dev=idx_dev, idx_hold=idx_hold)

np.savez("teaser_hold.npz",
         **hold_arrays,
         y=y, idx_hold=idx_hold)

print("\nGuardado: teaser_loto.npz  +  teaser_hold.npz")
print("Completado.")