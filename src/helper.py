#!/usr/bin/env python3

# ==== Import packages ====
import os
import re
import json

import pandas as pd
import numpy as np
import scipy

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
        features: list[str]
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
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        segs_f = segs[f]

        holes = []
        for ti in segs_f['init_times']:
            seg = df.loc[df['t']>ti, features].values[:ns]
            holes.append(seg)
        holes = np.array(holes)
        data.append(holes)
    data = np.concatenate(data, axis=0)

    data = np.transpose(data, (0, 2, 1))

  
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
def get_features(
        data:dict[int, np.ndarray],
        dt:float
    ):
    max_delay = max(delays_)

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
            else:
                fdata = fdata[..., max_delay:]
            fdata = np.abs(fdata)
            features[:, i, :] = fdata
        features_tools[tool] = features
    
    return features_tools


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
def get_stable_features(
        features:dict[int, np.ndarray],
        frac_holes:float = 1.,
        frac_times:float = 1.,
        seed=None
    ):
    rng = np.random.default_rng(seed)
    children = rng.spawn(len(features))

    X_tools, y_tools = {}, {}
    for i, (tool, ft_data) in enumerate(features.items()):
        nh = ft_data.shape[0]
        if frac_holes < 1.:
            idx_t = children[i].choice(
                nh, size=int(frac_holes * nh), replace=False)
        else:
            idx_t = np.arange(nh)
        # Pick distinct time samples per selected tool in [n_ai, n_af).
        if frac_times < 1.:
            cut = cuts_[(tool, entry_material_[tool])]
            nt = cut[1] - cut[0]
            ts_train = int(frac_times * nt)
            idx_m = np.vstack([
                children[i].choice(np.arange(cut[0], cut[1]), size=ts_train, replace=False)
                for _ in idx_t
            ])
            x = np.take_along_axis(ft_data[idx_t], idx_m[:, None, :], axis=2)
        else:
            x = ft_data[idx_t]

        # Reshape x to (n_samples, n_features)
        n_samples = x.shape[0] * x.shape[2]
        n_features = x.shape[1]
        x = x.transpose(0, 2, 1).reshape(n_samples, n_features)
        # Labels: 0 is aluminum, 1 is CPRF
        if entry_material_[tool] == 'a':
            y = np.zeros(x.shape[0], dtype=int)
        else:
            y = np.ones(x.shape[0], dtype=int)
        X_tools[tool] = x
        y_tools[tool] = y

    return X_tools, y_tools
