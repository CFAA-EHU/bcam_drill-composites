#!/usr/bin/env python3

# ==== Import packages ====
import os
import re
import json

import pandas as pd
import numpy as np

import scipy
from scipy import stats
from statsmodels.stats.multitest import multipletests

ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<tool>\d+)_P(?P<p>\d+)_C(?P<col>\d+)_L1')

folder = os.path.join('data', 'raw')
def get_files(sensor:str, tool:int, col:int = None):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == sensor]
    file = [f for f in file if ptrn.match(f).group('tool') == str(tool)]
       
    if col is not None:
        file = [f for f in file if ptrn.match(f).group('col') == str(col)]
    else:
        file = sorted(file, key = lambda f: (
            int(ptrn.match(f).group('p')),
            int(ptrn.match(f).group('col'))
        ))
    return file


def clean_data(
        files : str|list[str],
        features: list[str],
        return_meta: bool = False
    ):
    if isinstance(files, str):
        files = [files]
        files = sorted(files, key = lambda f: int(ptrn.match(f).group('col')))

    # Get metadata in data/preprocessed/segmentation.json
    segs_dir = os.path.join('data', 'preprocessed')
    with open(os.path.join(segs_dir, 'segmentation.json'), 'r') as sf:
        segs = json.load(sf)

    f = files[0]
    df = pd.read_csv(os.path.join(folder, f))
    df = df[['t', features[0]]]
    dt = df.loc[1, 't'] - df.loc[0, 't']
    segs_f = segs[f]
    Ii = segs_f['init_times'][0], segs_f['end_times'][0]
    ns = df.loc[(df['t']>Ii[0]) & (df['t']<Ii[1])].shape[0]

    data = []
    meta = []                                   # una sola vez, para todos los archivos
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        segs_f = segs[f]
        m = ptrn.match(f)                       # metadatos del nombre del archivo

        holes = []
        for j, ti in enumerate(segs_f['init_times']):
            seg = df.loc[df['t']>ti, features].values[:ns]
            if len(seg) != ns:
                raise ValueError(
                    f'{f}: segmento {j} tiene {len(seg)} muestras, se esperaban {ns}')
            holes.append(seg)
            meta.append({'file': f,
                         'tool': int(m.group('tool')),
                         'plate': int(m.group('p')),
                         'row': int(m.group('col')),
                         'hole_in_row': j,
                         't_init': ti})
        holes = np.array(holes)
        data.append(holes)
    data = np.concatenate(data, axis=0)

    data = np.transpose(data, (0, 2, 1))

    if return_meta:
        return data, dt, pd.DataFrame(meta)
    return data, dt


filt_pmts_ = [
    {'wp': 10, 'ws': 40, 'ftype': 'cheby1'},
    {'wp': [35, 45], 'ws': [30, 50], 'ftype': 'ellip'},
    {'wp': [136, 145], 'ws': [125, 149], 'ftype': 'ellip'},
    {'wp': [155, 165], 'ws': [151, 175], 'ftype': 'ellip'},
    {'wp': [282, 302], 'ws': [272, 312], 'ftype': 'ellip'},
    {'wp': [590, 610], 'ws': [580, 620], 'ftype': 'ellip'},
]
delays_ = [
    0,
    1310 // (5*4), # 40 Hz
    344 // (5*4), # 145 Hz
    327 // (5*4), # 155 Hz
    168 // (5*4), # 300 Hz
    84 // (5*4), # 600 Hz
]

max_delay_ = max(delays_) 

def get_features(
        data:dict[int, np.ndarray],
        dt:float
    ):
    max_delay = max_delay_

    features_tools = {}
    for tool, data_tool in data.items():
        n_h, n_ts = data_tool.shape
        features = np.zeros((n_h, len(filt_pmts_), n_ts - max_delay), dtype=float)
        for i, pmt in enumerate(filt_pmts_):
            system = scipy.signal.iirdesign(
                gpass=1,
                gstop=30,
                analog=False,
                output='sos',
                fs=1/dt,
                **pmt,
            )
            fdata = scipy.signal.sosfilt(
                system, data_tool, axis=-1)
            if i > 0:
                fdata = fdata[..., max_delay:] + 1j*fdata[..., max_delay-delays_[i]:-delays_[i]]
                fdata = np.abs(fdata)
            else:
                fdata = fdata[..., max_delay:]
            features[:, i, :] = fdata
        features_tools[tool] = features
    
    return features_tools

def align_raw(data: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {tool: d[..., max_delay_:] for tool, d in data.items()}



entry_material_ = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
cuts_ = {
    (2, 'a'): (int(36e3), int(42e3)),
    (2, 'c'): (int(24e3), int(30e3)),
    (3, 'a'): (int(19e3), int(25e3)),
    (3, 'c'): (int(31e3), int(37e3)),
    (4, 'a'): (int(19e3), int(25e3)),
    (4, 'c'): (int(31e3), int(37e3)),
    (5, 'a'): (int(36e3), int(42e3)),
    (5, 'c'): (int(24e3), int(30e3)),
}

# ==== Model evaluation ====

SNAP_MS = 10        


def hole_uid(tool, hole):
    return np.asarray(tool, dtype=int) * 1000 + np.asarray(hole, dtype=int)


def stop_rule(mean, lo, hi, tau, rule="interval", v=2):
    mean = np.asarray(mean)
    n_snaps, n = mean.shape
    if rule == "interval":
        ok_al, ok_cf = np.asarray(lo) >= tau, np.asarray(hi) <= 1 - tau
    elif rule == "mean":
        ok_al, ok_cf = mean >= tau, mean <= 1 - tau
    else:
        raise ValueError(f"Unknown rule: {rule}")

    D      = np.full(n, n_snaps - 1, dtype=int)
    pred   = (mean[n_snaps - 1] >= 0.5).astype(int)
    forced = np.ones(n, dtype=bool)
    run_al = np.zeros(n, dtype=int)
    run_cf = np.zeros(n, dtype=int)
    for s in range(n_snaps):
        run_al = np.where(ok_al[s], run_al + 1, 0)
        run_cf = np.where(ok_cf[s], run_cf + 1, 0)
        new = forced & ((run_al >= v) | (run_cf >= v))
        D[new]      = s
        pred[new]   = (run_al[new] >= v).astype(int)
        forced[new] = False
    return D, pred, forced


def teaser_decisions(P_locked, D):
    P_locked = np.asarray(P_locked)
    D        = np.asarray(D, dtype=int)
    n_snaps  = P_locked.shape[0]
    pred     = (P_locked[D, np.arange(len(D))] >= 0.5).astype(int)
    forced   = D == n_snaps - 1
    return D, pred, forced


def event_outcomes(D, pred, forced, y, snap_ms=SNAP_MS):
    D = np.asarray(D, dtype=int)
    return {"correct": (np.asarray(pred) == np.asarray(y)).astype(float),
            "t_ms":    (D + 1) * float(snap_ms),
            "forced":  np.asarray(forced, dtype=bool),
            "D":       D}


def aggregate(out, n_snaps, snap_ms=SNAP_MS, idx=None):
    sel = slice(None) if idx is None else idx
    acc = out["correct"][sel].mean()
    t   = out["t_ms"][sel].mean()
    E   = t / (n_snaps * snap_ms)
    hm  = 0.0 if acc + 1 - E == 0 else 2 * acc * (1 - E) / (acc + 1 - E)
    return {"acc": acc, "t_ms": t, "hm": hm, "forced": out["forced"][sel].mean()}


def boot_indices(groups, n_boot=2000, seed=0):
    groups = np.asarray(groups)
    rng    = np.random.default_rng(seed)
    ug     = np.unique(groups)
    by     = {g: np.where(groups == g)[0] for g in ug}
    return [np.concatenate([by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
            for _ in range(n_boot)]


def boot_ci(out, boots, n_snaps, snap_ms=SNAP_MS, level=0.95):
    vals = np.array([[aggregate(out, n_snaps, snap_ms, b)[k] for k in ("acc", "t_ms", "hm")]
                     for b in boots])
    q = 100 * (1 - level) / 2
    lo, hi = np.percentile(vals, [q, 100 - q], axis=0)
    return {k: (lo[j], hi[j]) for j, k in enumerate(("acc", "t_ms", "hm"))}


def time_curves(out, n_snaps):
    D, correct = out["D"], out["correct"]
    acc_cum  = np.full(n_snaps, np.nan)
    coverage = np.zeros(n_snaps)
    for s in range(n_snaps):
        dec = D <= s
        coverage[s] = dec.mean()
        if dec.any():
            acc_cum[s] = correct[dec].mean()
    return acc_cum, coverage


def per_hole_matrix(outs, groups, n_snaps, snap_ms=SNAP_MS):
    groups = np.asarray(groups)
    holes  = np.unique(groups)
    k      = len(outs)
    ACC, TMS, HM = (np.zeros((len(holes), k)) for _ in range(3))
    for i, h in enumerate(holes):
        sel = np.where(groups == h)[0]
        for j, out in enumerate(outs):
            m = aggregate(out, n_snaps, snap_ms, sel)
            ACC[i, j], TMS[i, j], HM[i, j] = m["acc"], m["t_ms"], m["hm"]
    return holes, np.round(ACC, 12), np.round(TMS, 12), np.round(HM, 12)


def friedman(X):
    X = np.asarray(X)
    n, k = X.shape
    chi2, p = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
    return {"chi2": chi2, "df": k - 1, "p": p, "W": chi2 / (n * (k - 1)), "n": n}


def posthoc_wilcoxon(X, names, pairs):
    X = np.asarray(X)
    rows = []
    for a, b in pairs:
        xa, xb = X[:, names.index(a)], X[:, names.index(b)]
        d = xa - xb
        d = d[d != 0]                         # remove hole without differences
        n_diff = len(d)
        if n_diff == 0:                       # no differences: report nan
            stat, p = np.nan, 1.0
        else:
            r = stats.wilcoxon(d)
            stat, p = r.statistic, r.pvalue
        rows.append({"A": a, "B": b, "mean_A": xa.mean(), "mean_B": xb.mean(),
                     "n_diff": n_diff, "W_stat": stat, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df["p"].values, method="holm")[1]
    df["sig"]    = df["p_holm"] < 0.05
    return df