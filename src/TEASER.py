#%%
# == Imports ====

import time
import json
import helper

import numpy as np
from pathlib import Path

from aeon.classification.early_classification import TEASER
from aeon.classification.interval_based import TimeSeriesForestClassifier

#%%
# == Constants ====
TOOLS     = [2, 3, 4, 5]
TOOLS_DEV = [2, 3, 4]
TOOL_HOLD = 5
SNAP_SAMP = 100
N_SNAPS   = 20
WIN_SAMP  = N_SNAPS * SNAP_SAMP          # 2000 muestras = 200 ms
MAX_DELAY = 65
CH_MR     = [0, 1, 2, 3, 4, 5]
CLASS_PTS = [(s + 1) * SNAP_SAMP for s in range(N_SNAPS)]   # [100,200,...,2000]
N_ESTIMATOR = 100

#%%

# === Functions ====
def teaser_fold(X_tr_full, X_te_full, y_tr, n_estimator=N_ESTIMATOR,
                n_snaps=N_SNAPS, snap_samp=SNAP_SAMP, class_pts=CLASS_PTS):

    ok_tr = np.isfinite(X_tr_full).all(axis=(1, 2))
    ok_te = np.isfinite(X_te_full).all(axis=(1, 2))

    P = np.full((n_snaps, X_te_full.shape[0]), np.nan, dtype=np.float32)

    if ok_tr.sum() == 0 or len(np.unique(y_tr[ok_tr])) < 2 or ok_te.sum() == 0:
        return P

    clf = TEASER(
        classification_points=class_pts,
        estimator=TimeSeriesForestClassifier(n_estimators=n_estimator),
    )
    try:
        clf.fit(X_tr_full[ok_tr], y_tr[ok_tr])
    except Exception as e:
        print(f"  [TEASER] fit error: {e}")
        return P

    te_ok_idx = np.where(ok_te)[0]   # posiciones locales válidas en te

    for s in range(n_snaps):
        n_samp = (s + 1) * snap_samp
        try:
            proba = clf.predict_proba(X_te_full[te_ok_idx, :, :n_samp])
            P[s, te_ok_idx] = proba[:, 1].astype(np.float32)
        except Exception as e:
            print(f"  [TEASER] snap {(s+1)*10}ms: {e}")

    return P

# Build events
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
    return (np.array(y_l,  dtype=np.int8),
            np.array(tl_l, dtype=np.int8),
            np.array(hl_l, dtype=np.int16),
            np.array(el_l, dtype=np.int8),
            np.array(ts_l, dtype=np.int32))



#%%
# === Data Load ====

tools = np.array(TOOLS)

data_tools = {}
for tool in tools:
    files     = helper.get_files('Kistler', tool)
    data, dt  = helper.clean_data(files, ['Fz'])
    data      = data[:, 0, :]
    data     -= data[:, :5000].mean(axis=1, keepdims=True)
    data_tools[tool] = data

features_tools = helper.get_features(
    {k: data_tools[k] for k in tools}, dt
)   # {tool: (n_holes, 6, n_ts)}

entry_material = helper.entry_material_

with open('contact_points.json') as f:
    cp = json.load(f)
cp.pop('_meta', None)

t_star1 = {int(k): np.array(v['t1']) for k, v in cp.items()}
t_star2 = {int(k): np.array(v['t2']) for k, v in cp.items()}


y, tool_id, hole_id, ev_id, tstar = build_events(
    t_star1, t_star2, entry_material, TOOLS
)
n_all = len(y)
print(f"Eventos: {n_all}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}")

#%%
# Data matrix
raw_ev = np.full((n_all, 1, WIN_SAMP), np.nan, dtype=np.float32)

for i in range(n_all):
    tool = int(tool_id[i]);  h = int(hole_id[i])
    ts_r = int(tstar[i])                              # sin corrección de delay
    sig  = data_tools[tool][h]                        # (n_ts,)
    if ts_r < 0 or ts_r + WIN_SAMP > sig.shape[0]:
        continue
    raw_ev[i, 0] = sig[ts_r : ts_r + WIN_SAMP]

print(f"raw_ev shape: {raw_ev.shape}  "
      f"válidos: {np.isfinite(raw_ev[:, 0, 0]).sum()}/{n_all}")


idx_dev  = np.where(tool_id != TOOL_HOLD)[0]
idx_hold = np.where(tool_id == TOOL_HOLD)[0]
y_dev    = y[idx_dev]
y_hold   = y[idx_hold]
n_hold   = len(idx_hold)

loto = {g: {"tr": np.where((tool_id != g) & (tool_id != TOOL_HOLD))[0],
             "te": np.where(tool_id == g)[0]}
        for g in TOOLS_DEV}


# LOTO
print("\n── TEASER LOTO ──")
t0 = time.time()

P_TE = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)

for g in TOOLS_DEV:
    tr, te = loto[g]["tr"], loto[g]["te"]
    print(f"\n  fold tool {g}  tr={len(tr)}  te={len(te)}")

    P_te = teaser_fold(raw_ev[tr], raw_ev[te], y[tr], n_estimator=N_ESTIMATOR)
    P_TE[:, te] = P_te

    ok = np.isfinite(P_TE[0, te]).sum()
    print(f"  → done  predicciones válidas snap=1: {ok}/{len(te)}  "
          f"({time.time()-t0:.1f}s acum)")

# Añadir P_TE al npz existente
dev = np.load("probs_dev.npz")
np.savez("probs_dev.npz",
         P_Fr=dev["P_Fr"], P_Fr_lo=dev["P_Fr_lo"], P_Fr_hi=dev["P_Fr_hi"],
         P_A=dev["P_A"],   P_A_lo=dev["P_A_lo"],   P_A_hi=dev["P_A_hi"],
         P_Bp=dev["P_Bp"], P_Bp_lo=dev["P_Bp_lo"], P_Bp_hi=dev["P_Bp_hi"],
         P_MR=dev["P_MR"], P_TE=P_TE,
         y=dev["y"], idx_dev=dev["idx_dev"], idx_hold=dev["idx_hold"])
print(f"\nprobs_dev.npz actualizado con P_TE  ({time.time()-t0:.1f}s total)")

# Holdout: Tool 5
print("\n── TEASER Holdout Tool 5 ──")
t0_h = time.time()

P_TE_h = np.full((N_SNAPS, n_hold), np.nan, dtype=np.float32)

P_hold = teaser_fold(raw_ev[idx_dev], raw_ev[idx_hold], y_dev, n_estimator=N_ESTIMATOR)
P_TE_h = P_hold   # shape ya es (N_SNAPS, n_hold)

hold = np.load("probs_hold.npz")
np.savez("probs_hold.npz",
         P_Fr=hold["P_Fr"], P_A=hold["P_A"], P_Bp=hold["P_Bp"],
         P_MR=hold["P_MR"], P_TE=P_TE_h,
         y=hold["y"], idx_hold=hold["idx_hold"])
print(f"probs_hold.npz actualizado con P_TE  ({time.time()-t0_h:.1f}s)")


#%%

# === Load pre-built events ====
ev = np.load("events.npz")

y       = ev["y"].astype(np.int8)
tool_id = ev["tool"].astype(np.int8)
iir_ev  = ev["iir"].astype(np.float32)   # (n_all, 6, 2000)

n_all = len(y)
print(f"Eventos: {n_all}  Al:{(y==1).sum()}  CFRP:{(y==0).sum()}")
print(f"iir_ev : {iir_ev.shape}  "
      f"válidos: {np.isfinite(iir_ev[:, 0, 0]).sum()}/{n_all}")

# === Índices LOTO ====
idx_dev  = np.where(tool_id != TOOL_HOLD)[0]
idx_hold = np.where(tool_id == TOOL_HOLD)[0]
y_dev    = y[idx_dev]
y_hold   = y[idx_hold]
n_hold   = len(idx_hold)

loto = {g: {"tr": np.where((tool_id != g) & (tool_id != TOOL_HOLD))[0],
             "te": np.where(tool_id == g)[0]}
        for g in TOOLS_DEV}

#%%
# === TEASER LOTO ====
N_ESTIMATOR = 25

print("\n── TEASER-IIR LOTO ──")
t0 = time.time()

P_TE = np.full((N_SNAPS, n_all), np.nan, dtype=np.float32)

for g in TOOLS_DEV:
    tr, te = loto[g]["tr"], loto[g]["te"]
    print(f"\n  fold tool {g}  tr={len(tr)}  te={len(te)}")

    P_te = teaser_fold(iir_ev[tr], iir_ev[te], y[tr], n_estimator=N_ESTIMATOR)
    P_TE[:, te] = P_te

    ok = np.isfinite(P_TE[0, te]).sum()
    print(f"  → done  válidos snap=1: {ok}/{len(te)}  "
          f"({time.time()-t0:.1f}s acum)")

print(f"\nLOTO completo  ({time.time()-t0:.1f}s)")

#%%
# === TEASER Holdout Tool 5 ====
print("\n── TEASER-IIR Holdout Tool 5 ──")
t0_h = time.time()

P_TE_h = teaser_fold(iir_ev[idx_dev], iir_ev[idx_hold], y_dev, n_estimator=N_ESTIMATOR)

print(f"Holdout completo  ({time.time()-t0_h:.1f}s)")

#%%
# === Guardar resultados ====
np.savez("teaser_output_IIR.npz",
         P_TE_IRR   = P_TE,
         P_TE_IRR_h = P_TE_h,
         N_SNAPS = N_SNAPS)
print("teaser_output_IIR.npz guardado")

