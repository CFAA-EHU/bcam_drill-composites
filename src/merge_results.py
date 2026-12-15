# === Imports ===
import os
import glob
import numpy as np

# === Data ===
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (parent of src/)
RES_DIR = os.path.join(ROOT, "results")

# === Constants & Setup ===
N_SNAPS   = 20
SETS      = ("develop", "holdout")
OUT_NAME  = "results_all_{}.npz"                                        # merged output (excluded from the inputs)
META_KEYS = ("y", "tool", "hole", "ev", "plate", "row_uid", "row_pos", "reserved", "tools_order")
EXPECTED  = ("lr", "mr", "teaser", "thr")                               # scripts whose results must be present


# === Functions ===
def to_full(part, n_all):
    """Files saved for the evaluated events only (they carry 'event_index', e.g. the threshold rule)
    are expanded to all events, as the model files: -1 / False / NaN outside the evaluated set."""
    idx = part.pop("event_index")
    out = {}
    for k, v in part.items():
        if k in META_KEYS or v.ndim == 0 or v.shape[0] != len(idx):
            out[k] = v                                      # metadata of the subset or per-fold settings
            continue
        fill = False if v.dtype == bool else (-1 if np.issubdtype(v.dtype, np.integer) else np.nan)
        full = np.full((n_all,) + v.shape[1:], fill, dtype=v.dtype)
        full[idx] = v
        out[k] = full
    return out, idx


def merge(kind):
    """Merge every results_<script>_<kind>.npz in RES_DIR, checking metadata and repeated keys."""
    files = sorted(f for f in glob.glob(os.path.join(RES_DIR, f"results_*_{kind}.npz"))
                   if os.path.basename(f) != OUT_NAME.format(kind))
    names = [os.path.basename(f)[len("results_"):-len(f"_{kind}.npz")] for f in files]
    missing = [s for s in EXPECTED if s not in names]
    assert not missing, f"{kind}: missing results of {missing}"

    full = [(n, dict(np.load(f))) for n, f in zip(names, files) if "event_index" not in np.load(f).files]
    sub  = [(n, dict(np.load(f))) for n, f in zip(names, files) if "event_index" in np.load(f).files]
    r    = {}
    for name, part in full:
        for k in META_KEYS:
            if k in r and k in part:
                assert np.array_equal(r[k], part[k]), f"{kind}: metadata '{k}' differs in {name}"
        repeated = (set(r) & set(part)) - set(META_KEYS)
        assert not repeated, f"{kind}: keys repeated in {name}: {sorted(repeated)}"
        r.update(part)
    for name, part in sub:
        part, idx = to_full(part, len(r["y"]))
        for k in ("y", "tool", "hole"):
            assert np.array_equal(r[k][idx], part.pop(k)), f"{kind}: {name} not aligned with the model files"
        for k in META_KEYS:
            part.pop(k, None)                               # keep the full-length metadata of the model files
        repeated = set(r) & set(part)
        assert not repeated, f"{kind}: keys repeated in {name}: {sorted(repeated)}"
        r.update(part)
    print(f"  {kind}: merged {names}")
    return r


def check(r, kind):
    """Every model has results exactly on the evaluated set; report the C values used."""
    res = r["reserved"].astype(bool)
    sel = res if kind == "holdout" else ~res
    for k, v in r.items():
        if k.endswith(("_mean", "_lo", "_hi")) and v.shape == (N_SNAPS, len(sel)):
            if k.startswith("teaser_"):                     # locked probability: NaN before the decision
                assert np.isnan(v[:, ~sel]).all(), f"{k}: values outside the evaluated set"
            else:
                assert np.isfinite(v[:, sel]).all() and np.isnan(v[:, ~sel]).all(), f"{k}: wrong set"
        if k.endswith("_D") and v.shape == sel.shape:
            assert (v[sel] >= 0).all() and (v[~sel] == -1).all(), f"{k}: decisions outside the set"
        if k.endswith("_forced") and v.shape == sel.shape:
            assert not v[~sel].any(), f"{k}: forced decisions outside the set"
    grid = sorted(set().union(*(np.unique(v[np.isfinite(v)]).tolist() for k, v in r.items() if k.endswith("_C"))))
    print(f"  {kind}: C values used (Freq LR, MiniRocket, TEASER-LR) = {grid}")


# === Script ===
for kind in SETS:
    r = merge(kind)
    check(r, kind)
    np.savez(os.path.join(RES_DIR, OUT_NAME.format(kind)), **r)
    print(f"  saved {OUT_NAME.format(kind)} ({len(r)} arrays)")