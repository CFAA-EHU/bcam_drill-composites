# === Imports ===
import os
import json
import numpy as np
import pandas as pd

import helper

# === Data ===
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
CP_FILE     = os.path.join(ROOT, "contact_points.json")
EVENTS_FILE = os.path.join(ROOT, "events.npz")
os.chdir(ROOT)                                     # helper reads data/raw and data/preprocessed relative to the root

# === Constants & Setup ===
TOOLS        = [2, 3, 4, 5]
WIN_SAMP     = 2000                                # 200 ms window from t* (10 kHz)
RESERVED_POS = [0, 6]                              # hold-out row positions

# Contact detection (t1): level of the low-pass force above the idle baseline
IDLE_N       = 2000                                # first 200 ms: reference mean squared derivative (air)
K_DERIV1     = 50.0                                # threshold = K_DERIV1 * mean squared derivative in air
MIN_T        = 13000                               # search from 1.3 s (ignore earlier transients)

# Material transition (t2): squared derivative of the low-pass force
K_DERIV2     = 8.0                                 # threshold = K_DERIV2 * mean squared derivative in the stable zone
PERSIST_N    = 60                                  # consecutive samples above the threshold
END_GUARD    = 2000                                # do not search in the last 200 ms
LOOKBACK = 1000                                    # max. 100 ms back when the condition already holds at the search start



# === Functions ===
def detect_t1(lp):
    """First run of PERSIST_N samples after MIN_T whose squared derivative exceeds K_DERIV1 times its mean
    in the first IDLE_N samples (drill in air). If the run is already active at MIN_T, go back to its start."""
    d2     = np.gradient(lp, axis=1) ** 2
    end    = lp.shape[1] - END_GUARD
    t1     = np.full(len(lp), -1, dtype=int)
    n_back = 0
    for h in range(len(lp)):
        noise = d2[h, :IDLE_N].mean()
        if noise == 0:
            continue
        above = d2[h] > K_DERIV1 * noise
        run   = np.convolve(above[MIN_T:end].astype(np.int8), np.ones(PERSIST_N, dtype=np.int8), mode="valid")
        hits  = np.flatnonzero(run >= PERSIST_N)
        if not len(hits):
            continue
        i = hits[0] + MIN_T
        if i == MIN_T and above[MIN_T - 1]:
            n_back += 1
            while i > MIN_T - LOOKBACK and above[i - 1]:
                i -= 1
        t1[h] = i
    print(f"    t1: {n_back} holes with the run already active at MIN_T, earliest t1 = {t1[t1 >= 0].min() / 1e4:.3f} s")
    return t1

def detect_t2(lp, tool):
    """First run of PERSIST_N samples whose squared derivative exceeds K_DERIV2 times its mean in the stable
    zone of the first material. If the run is already active at the end of that zone, go back to its start."""
    m0, m1 = helper.cuts_[(tool, helper.entry_material_[tool])]
    d2     = np.gradient(lp, axis=1) ** 2
    end    = lp.shape[1] - END_GUARD
    t2     = np.full(len(lp), -1, dtype=int)
    n_back = 0
    for h in range(len(lp)):
        noise = d2[h, m0:m1].mean()
        if m1 >= end or noise == 0:
            continue
        above = d2[h] > K_DERIV2 * noise
        run   = np.convolve(above[m1:end].astype(np.int8), np.ones(PERSIST_N, dtype=np.int8), mode="valid")
        hits  = np.flatnonzero(run >= PERSIST_N)
        if not len(hits):
            continue
        i = hits[0] + m1
        if i == m1 and above[m1 - 1]:
            n_back += 1
            while i > max(m0, m1 - LOOKBACK) and above[i - 1]:
                i -= 1
        t2[h] = i
    print(f"    t2: {n_back} holes with the run already active at the end of the stable zone")
    return t2


# === Script ===
raw, iir, meta, t_star = {}, {}, {}, {}
for tool in TOOLS:
    data, dt, m = helper.clean_data(helper.get_files("Kistler", tool), ["Fz"], return_meta=True)
    data        = data[:, 0] - data[:, 0, :5000].mean(axis=1, keepdims=True)   # remove the sensor offset
    iir[tool]   = helper.get_features({tool: data}, dt)[tool]                   # (holes, 6, samples)
    raw[tool]   = helper.align_raw({tool: data})[tool]                          # raw aligned with the filter bank
    m["row_pos"] = pd.factorize(m["file"])[0]                                   # row position in drilling order
    meta[tool]  = m
    lp          = iir[tool][:, 0, :]                                            # channel 0: low-pass force
    t_star[tool] = (detect_t1(lp), detect_t2(lp, tool))
    print(f"T{tool}: {len(lp)} holes, t1 not found {int((t_star[tool][0] < 0).sum())}, "
          f"t2 not found {int((t_star[tool][1] < 0).sum())}", flush=True)

# Events: event 1 = contact with the first layer, event 2 = transition to the second layer
label = {"a": 1, "c": 0}                                                        # 1 = Al, 0 = CFRP
rows  = []
for tool in TOOLS:
    mat1 = helper.entry_material_[tool]
    mat2 = "a" if mat1 == "c" else "c"
    for h in range(len(meta[tool])):
        for ev, (ts, mat) in enumerate(((t_star[tool][0][h], mat1), (t_star[tool][1][h], mat2)), start=1):
            if ts >= 0:
                rows.append((tool, h, ev, int(ts), label[mat]))
tool_id, hole_id, ev_id, tstar, y = (np.array(c) for c in zip(*rows))
n_ev = len(y)

raw_ev = np.full((n_ev, WIN_SAMP), np.nan, dtype=np.float32)
iir_ev = np.full((n_ev, 6, WIN_SAMP), np.nan, dtype=np.float32)
for i, (tool, h, ts) in enumerate(zip(tool_id, hole_id, tstar)):
    if ts + WIN_SAMP <= iir[tool].shape[2]:
        raw_ev[i] = raw[tool][h, ts:ts + WIN_SAMP]
        iir_ev[i] = iir[tool][h, :, ts:ts + WIN_SAMP]

col      = lambda c: np.array([meta[t].iloc[h][c] for t, h in zip(tool_id, hole_id)])
row_id   = col("row").astype(np.int16)
row_pos  = col("row_pos").astype(np.int8)


# === Results ===
contact_points = {int(t): {"t1": t_star[t][0].tolist(), "t2": t_star[t][1].tolist()} for t in TOOLS}
contact_points["_meta"] = {
    "fs": 10_000, "entry_material": helper.entry_material_,
    "cuts": {f"{t},{m}": list(v) for (t, m), v in helper.cuts_.items()},
    "IDLE_N": IDLE_N, "MIN_T": MIN_T, "LOOKBACK": LOOKBACK,
    "K_DERIV1": K_DERIV1, "K_DERIV2": K_DERIV2, "PERSIST_N": PERSIST_N,
}
with open(CP_FILE, "w") as f:
    json.dump(contact_points, f, indent=2)

np.savez(EVENTS_FILE,
         raw=raw_ev, iir=iir_ev,
         y=y.astype(np.int8), tool=tool_id.astype(np.int8), hole=hole_id.astype(np.int16),
         ev=ev_id.astype(np.int8), tstar=tstar.astype(np.int32),
         plate=col("plate").astype(np.int8), row=row_id,
         row_uid=(tool_id.astype(np.int16) * 100 + row_id),                    # rows C10-C17 exist in T2 and T5
         row_pos=row_pos, hole_in_row=col("hole_in_row").astype(np.int8),
         reserved=np.isin(row_pos, RESERVED_POS))
print(f"Saved {CP_FILE} and {EVENTS_FILE}: {n_ev} events (Al {int((y == 1).sum())}, CFRP {int((y == 0).sum())}), "
      f"hold-out {int(np.isin(row_pos, RESERVED_POS).sum())}")