# === Imports ===
import os
import warnings

import numpy as np
import aeon.classification.early_classification._teaser as teaser_module
from aeon.classification.base import BaseClassifier
from aeon.classification.early_classification import TEASER
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold

import helper

# Silence known, harmless warnings (sklearn: l1_ratio unused with l2; float(C_) on a 1-element array).
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning,ignore::DeprecationWarning,ignore::FutureWarning"
warnings.simplefilter("ignore", (UserWarning, DeprecationWarning, FutureWarning))

# === Data ===
# events.npz: 200 ms windows from the detected instant t* (10 kHz) and their metadata.
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
EVENTS_FILE = os.path.join(ROOT, "events.npz")
OUT_DIR     = os.path.join(ROOT, "results")

E        = np.load(EVENTS_FILE)
y        = E["y"].astype(int)
tool_id  = E["tool"].astype(int)
row_pos  = E["row_pos"].astype(int)
reserved = E["reserved"].astype(bool)
n_all    = len(y)
TS       = {"raw": E["raw"][:, None, :].astype(np.float32),     # (events, channels, samples)
            "iir": E["iir"].astype(np.float32)}

# === Constants & Setup ===
# TEASER-LR: TEASER (aeon) with the Freq LR classifier as its estimator (one fit per classification
# point, no bootstrap), to isolate the effect of the stopping rule.
SNAP_SAMP  = 100                                   # samples per snapshot at 10 kHz
N_SNAPS    = 20                                    # 200 ms window
CLASS_PTS  = [(s + 1) * SNAP_SAMP for s in range(N_SNAPS)]
SEED       = 42
FACTOR_RAW = 10                                    # samples per snapshot (raw), as in linear_models.py
FACTOR_IIR = 5                                     # samples per snapshot and channel (iir), as in linear_models.py
CS_GRID    = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000]  # must be the same grid as in linear_models.py
TOOLS      = [2, 3, 4, 5]
N_JOBS     = -1                                    # TEASER internal jobs (results do not depend on it)

dev   = ~reserved
folds = {g: {"tr":   np.flatnonzero(dev & (tool_id != g)),
             "te":   np.flatnonzero(dev & (tool_id == g)),
             "hold": np.flatnonzero(reserved & (tool_id == g))}
         for g in TOOLS}


# === Functions ===
def snap_positions():
    """Sample positions of each snapshot: same seed and drawing order as build_features in linear_models.py."""
    rng   = np.random.default_rng([SEED])
    idx_r = np.empty(0, dtype=np.int64)
    idx_i = np.empty(0, dtype=np.int64)
    pos   = {"raw": [], "iir": []}
    for s in range(N_SNAPS):
        block = np.arange(s * SNAP_SAMP, (s + 1) * SNAP_SAMP)
        idx_r = np.concatenate([idx_r, np.sort(rng.choice(block, FACTOR_RAW, replace=False))])
        idx_i = np.concatenate([idx_i, np.sort(rng.choice(block, FACTOR_IIR, replace=False))])
        pos["raw"].append(idx_r.copy())
        pos["iir"].append(idx_i.copy())
    return pos


POS = snap_positions()


def feats(X, rep):
    """(events, channels, L) -> features of snapshot L/100, in the order of build_features."""
    s = X.shape[-1] // SNAP_SAMP - 1
    return X[:, :, POS[rep][s]].reshape(len(X), -1)


def fit_lr(Z, y, C):
    """Standardise with the training data and fit the ridge LR (same settings as Freq LR)."""
    mu, sd = Z.mean(0), Z.std(0) + 1e-8
    clf = LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", max_iter=500).fit((Z - mu) / sd, y)
    return mu, sd, clf


def choose_C(Z, y, groups):
    """Inner CV of Freq LR: GroupKFold by row position, log-loss."""
    Zz = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    cv = LogisticRegressionCV(
        Cs=CS_GRID, l1_ratios=(0,), scoring="neg_log_loss",
        cv=list(GroupKFold(n_splits=len(np.unique(groups))).split(Zz, y, groups)),
        solver="lbfgs", max_iter=1000, random_state=0,
    )
    return float(np.ravel(cv.fit(Zz, y).C_)[0])


class PrefixRidgeLR(BaseClassifier):
    """Freq LR as the TEASER estimator: one fit per classification point (prefix length L).
    The out-of-fold training probabilities used by TEASER's one-class SVM come from a
    GroupKFold by row position on the correct prefix (not from the full series)."""
    _tags = {"capability:multivariate": True, "algorithm_type": "feature"}

    def __init__(self, rep="raw", C_by_len=None, groups=None):
        self.rep, self.C_by_len, self.groups = rep, C_by_len, groups
        self._save_train_predictions = True        # TEASER then calls _get_train_probs
        super().__init__()

    def _fit(self, X, y):
        self._L = X.shape[-1]
        self._mu, self._sd, self._clf = fit_lr(feats(X, self.rep), y, self.C_by_len[self._L])
        return self

    def _predict_proba(self, X):
        Z = feats(X[:, :, :self._L], self.rep)
        return self._clf.predict_proba((Z - self._mu) / self._sd)

    def _predict(self, X):
        return self.classes_[self._predict_proba(X).argmax(1)]

    def _get_train_probs(self, X, y):
        X, y = X[:, :, :self._L], np.asarray(y)
        P = np.zeros((len(y), len(self.classes_)))
        for a, b in GroupKFold(n_splits=len(np.unique(self.groups))).split(X, y, self.groups):
            mu, sd, clf = fit_lr(feats(X[a], self.rep), y[a], self.C_by_len[self._L])
            P[b] = clf.predict_proba((feats(X[b], self.rep) - mu) / sd)
        return P


def teaser_fold(X_tr, X_te, y_tr, estimator):
    """Fit TEASER and predict in streaming mode. Returns the probability locked at the decision
    (P, NaN before it), the decision snapshot D and whether the decision was forced (F)."""
    # TEASER adds the full length as an extra classification point: trim to the last requested point
    X_tr, X_te = X_tr[:, :, :CLASS_PTS[-1]], X_te[:, :, :CLASS_PTS[-1]]
    n_te   = len(X_te)
    P      = np.full((N_SNAPS, n_te), np.nan, dtype=np.float32)
    D      = np.full(n_te, -1, dtype=np.int8)
    F      = np.zeros(n_te, dtype=bool)
    clf    = TEASER(classification_points=CLASS_PTS, estimator=estimator, random_state=SEED, n_jobs=N_JOBS)
    clf.fit(X_tr, y_tr)
    c1     = np.flatnonzero(clf.classes_ == 1)[0]
    clf.reset_state_info()

    X_open   = X_te.copy()
    open_idx = np.arange(n_te)
    locked   = np.full(n_te, np.nan, dtype=np.float32)
    decided  = np.zeros(n_te, dtype=bool)
    for s in range(N_SNAPS):
        proba, decisions = clf.update_predict_proba(X_open[:, :, :CLASS_PTS[s]])
        p1  = proba[:, c1].astype(np.float32)
        new = open_idx[decisions]
        locked[new], D[new], decided[new] = p1[decisions], s, True
        if s == N_SNAPS - 1 and np.any(~decisions):                  # forced decision at 200 ms
            rest = open_idx[~decisions]
            locked[rest], D[rest], decided[rest], F[rest] = p1[~decisions], s, True, True
        P[s, decided] = locked[decided]
        if s < N_SNAPS - 1:
            X_open, open_idx, _ = clf.split_indices_and_filter(X_open, open_idx, decisions)
        if len(open_idx) == 0:
            P[s + 1:, decided] = locked[decided]
            break
    return P, D, F


# Safety check: with this estimator TEASER must never call cross_val_predict (it would use the full series).
_cvp_calls = []
_cvp_orig  = teaser_module.cross_val_predict
teaser_module.cross_val_predict = lambda *a, **k: (_cvp_calls.append(1), _cvp_orig(*a, **k))[1]


# === Script ===
res = {rep: {"mean": np.full((N_SNAPS, n_all), np.nan, dtype=np.float32),
             "D": np.full(n_all, -1, dtype=np.int8), "forced": np.zeros(n_all, dtype=bool),
             "C": np.full((N_SNAPS, len(TOOLS)), np.nan)}
       for rep in TS}

for rep, X_all in TS.items():
    for j, g in enumerate(TOOLS):
        tr, te = folds[g]["tr"], np.concatenate([folds[g]["te"], folds[g]["hold"]])
        # C per classification point: same inner CV as Freq LR on the same training rows
        C_by_len = {L: choose_C(feats(X_all[tr, :, :L], rep), y[tr], row_pos[tr]) for L in CLASS_PTS}
        P, D, F  = teaser_fold(X_all[tr], X_all[te], y[tr], PrefixRidgeLR(rep, C_by_len, row_pos[tr]))
        res[rep]["mean"][:, te], res[rep]["D"][te], res[rep]["forced"][te] = P, D, F
        res[rep]["C"][:, j] = [C_by_len[L] for L in CLASS_PTS]
        print(f"  {rep} T{g}: done (C = {sorted(set(C_by_len.values()))})", flush=True)

assert not _cvp_calls, "TEASER used cross_val_predict on the full series"


# === Results ===
os.makedirs(OUT_DIR, exist_ok=True)
meta = {k: E[k] for k in ("y", "tool", "hole", "ev", "plate", "row_uid", "row_pos", "reserved")}
meta["tools_order"] = np.array(TOOLS)
SETS = {"develop": dev, "holdout": reserved}
for name, sel in SETS.items():
    out = {}
    for rep, r in res.items():
        out[f"teaser_{rep}_mean"]   = np.where(sel, r["mean"], np.nan).astype(np.float32)
        out[f"teaser_{rep}_D"]      = np.where(sel, r["D"], -1).astype(np.int8)
        out[f"teaser_{rep}_forced"] = r["forced"] & sel
        out[f"teaser_{rep}_C"]      = r["C"]
    np.savez(os.path.join(OUT_DIR, f"results_teaser_{name}.npz"), **out, **meta)

print(f"\n{'model':11s} {'set':8s} {'Acc (%)':>8s} {'t (ms)':>8s} {'HM':>6s} {'Forced (%)':>11s}   (TEASER rule)")
for rep, r in res.items():
    for name, sel in SETS.items():
        D, pred, _ = helper.teaser_decisions(r["mean"][:, sel], r["D"][sel])
        a = helper.aggregate(helper.event_outcomes(D, pred, r["forced"][sel], y[sel]), N_SNAPS)
        print(f"{'teaser_' + rep:11s} {name:8s} {100 * a['acc']:8.1f} {a['t_ms']:8.1f} {a['hm']:6.3f} "
              f"{100 * a['forced']:11.1f}")