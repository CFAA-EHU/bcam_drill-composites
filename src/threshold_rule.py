
# === Imports ===
import os
import numpy as np
from sklearn.model_selection import GroupKFold

import helper


# === Data ===
# events.npz: 200 ms windows from the detected instant t* (10 kHz) and their metadata.
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
EVENTS_FILE = os.path.join(ROOT, "events.npz")
OUT_DIR     = os.path.join(ROOT, "results")

E        = np.load(EVENTS_FILE)
y        = E["y"].astype(int)
tool     = E["tool"].astype(int)
hole     = E["hole"].astype(int)
ev       = E["ev"].astype(int)
row_pos  = E["row_pos"].astype(int)
reserved = E["reserved"].astype(bool)
SIGNALS  = {"raw": E["raw"], "iir": E["iir"][:, 0, :]}      # iir channel 0 = low-pass Fz

# === Constants & Setup ===
# Operator rule: the same thresholds for both events (the stacking order is unknown).
N_SNAPS = 20                  # 20 snapshots of 10 ms (200 ms window)
SNAP    = 100                 # samples per snapshot at 10 kHz
FRAC    = 0.05                # fraction of the other class allowed beyond each threshold
TAU     = 0.95                # confidence level: maximum inner error of the rule = 1 - TAU
V       = 2                   # persistence (same as the machine learning models)
TOOLS   = [2, 3, 4, 5]
DELTAS  = np.array([0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200])   # margin grid (N)



# === Functions ===
def prefix_change(signal):
    """Mean force of the prefix up to each snapshot minus the force at t*. Shape (N_SNAPS, n_events).
    Subtracting F(t*) removes the force level of the first layer at the transition (event 2)."""
    x    = np.asarray(signal, dtype=np.float64)
    ends = np.arange(1, N_SNAPS + 1) * SNAP
    mean = np.cumsum(x, axis=1)[:, ends - 1] / ends
    return (mean - x[:, [0]]).T


def fit_thresholds(X, y, idx):
    """Per-snapshot thresholds from the training events idx.
    u: CFRP exceeds it in FRAC of cases; l: Al falls below it in FRAC of cases.
    valid: the rule assumes Al above CFRP; snapshots where the training means are reversed
    do not decide (this happens in the first snapshots of some inner folds with the low-pass signal)."""
    xa, xc = X[:, idx[y[idx] == 1]], X[:, idx[y[idx] == 0]]
    u     = np.quantile(xc, 1 - FRAC, axis=1, method="linear")
    l     = np.quantile(xa, FRAC, axis=1, method="linear")
    valid = xa.mean(axis=1) > xc.mean(axis=1)
    return u, l, valid


def apply_rule(X, th, idx, delta):
    """Al if X >= u + delta, CFRP if X <= l - delta, wait otherwise; forced at 200 ms at the midpoint.
    The conditions are passed to helper.stop_rule as 0/1 bounds, so the stopping rule
    (persistence V, irreversible, forced at the last snapshot) is the same as for the models."""
    u, l, valid = th
    x    = X[:, idx]
    lo   = ((x >= (u + delta)[:, None]) & valid[:, None]).astype(float)         # 1 -> Al condition met
    hi   = 1.0 - ((x <= (l - delta)[:, None]) & valid[:, None]).astype(float)   # 0 -> CFRP condition met
    mid  = (u[-1] + l[-1]) / 2
    mean = np.zeros_like(x)
    mean[-1] = (x[-1] >= mid) if valid[-1] else (x[-1] < mid)                    # forced decision at the midpoint
    return helper.stop_rule(mean, lo, hi, TAU, rule="interval", v=V)


def select_delta(X, y, tr, groups):
    """Inner CV (GroupKFold by row position) of the complete rule for each delta.
    Smallest delta with inner error <= 1 - TAU; if none, smallest delta with the minimum error."""
    folds  = GroupKFold(n_splits=len(np.unique(groups[tr]))).split(tr, groups=groups[tr])
    wrong  = np.zeros(len(DELTAS))
    for a, b in folds:
        th = fit_thresholds(X, y, tr[a])                           # thresholds do not depend on delta
        for j, d in enumerate(DELTAS):
            _, pred, _ = apply_rule(X, th, tr[b], d)
            wrong[j] += (pred != y[tr[b]]).sum()
    err = wrong / len(tr)
    ok  = np.flatnonzero(err <= 1 - TAU)
    j   = ok[0] if len(ok) else int(np.argmin(err))
    return DELTAS[j], err, len(ok) > 0


def run_loto(X):
    """Leave-one-tool-out: thresholds and delta from the development rows of the 3 training tools;
    prediction of the development and hold-out rows of the excluded tool."""
    n   = len(y)
    out = {"D": np.full(n, -1), "pred": np.full(n, -1), "forced": np.zeros(n, bool),
           "delta": np.zeros(len(TOOLS)), "delta_met": np.zeros(len(TOOLS), bool),
           "u": np.zeros((N_SNAPS, len(TOOLS))), "l": np.zeros((N_SNAPS, len(TOOLS))),
           "inner_err": np.zeros((len(DELTAS), len(TOOLS)))}
    for k, g in enumerate(TOOLS):
        tr = np.flatnonzero(~reserved & (tool != g))
        te = np.flatnonzero(tool == g)
        d, err, met = select_delta(X, y, tr, row_pos)
        th = fit_thresholds(X, y, tr)
        out["D"][te], out["pred"][te], out["forced"][te] = apply_rule(X, th, te, d)
        out["delta"][k], out["delta_met"][k], out["inner_err"][:, k] = d, met, err
        out["u"][:, k], out["l"][:, k] = th[0], th[1]
    return out



# === Script ===
res = {rep: run_loto(prefix_change(sig)) for rep, sig in SIGNALS.items()}



# === Results ===
os.makedirs(OUT_DIR, exist_ok=True)
SETS = {"develop": ~reserved, "holdout": reserved}

for name, sel in SETS.items():
    out = {"y": y[sel], "tool": tool[sel], "hole": hole[sel], "ev": ev[sel], "row_pos": row_pos[sel],
           "reserved": reserved[sel], "event_index": np.flatnonzero(sel),
           "tools_order": np.array(TOOLS), "deltas_grid": DELTAS,
           "frac": FRAC, "tau": TAU, "v": V}
    for rep, r in res.items():
        out.update({f"thr_{rep}_{k}": (v[sel] if k in ("D", "pred", "forced") else v) for k, v in r.items()})
    np.savez(os.path.join(OUT_DIR, f"results_thr_{name}.npz"), **out)

print(f"{'signal':6s} {'set':8s} {'Acc (%)':>8s} {'t (ms)':>8s} {'HM':>6s} {'Forced (%)':>11s}   delta per fold (N)")
for rep, r in res.items():
    for name, sel in SETS.items():
        o = helper.event_outcomes(r["D"][sel], r["pred"][sel], r["forced"][sel], y[sel])
        a = helper.aggregate(o, N_SNAPS)
        print(f"{rep:6s} {name:8s} {100 * a['acc']:8.1f} {a['t_ms']:8.1f} {a['hm']:6.3f} {100 * a['forced']:11.1f}   "
              + ", ".join(f"T{g}: {d:g}{'' if m else '*'}" for g, d, m in zip(TOOLS, r["delta"], r["delta_met"])))
print("* no delta met the inner error <= 1 - TAU; the delta with the minimum inner error was used.")