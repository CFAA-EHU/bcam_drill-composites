#!/usr/bin/env python3

# ==== Import packages ====
import os
import re
import json

from xgboost import XGBClassifier

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import scipy
from scipy.stats import randint, uniform, loguniform

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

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
                fdata = np.abs(fdata)
            else:
                fdata = fdata[..., max_delay:]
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
# Optimize machine learning algorithms: lr, rf, xgb, svc

def optimize_classifier(
    model_name,
    X,
    y,
    groups,
    n_iter=40,
    splits=3,
    random_state=123,
    n_jobs=-1,
):

    cv = StratifiedGroupKFold(
        n_splits=splits,
        shuffle=True,
        random_state=random_state
    )
    
    # Models   
    if model_name == "lr":

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                solver="saga",
                penalty="elasticnet",
                max_iter=3000,
                random_state=random_state,
            ))
        ])

        param_dist = {
            "model__C": loguniform(1e-4, 1e4),
            "model__l1_ratio": uniform(0, 1),
        }

    elif model_name == "svc_linear":

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="linear",
                probability=True,
                random_state=random_state,
            ))
        ])

        param_dist = {
            "model__C": loguniform(1e-4, 1e4),
        }

    elif model_name == "svc_rbf":

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                probability=True,
                random_state=random_state,
            ))
        ])

        param_dist = {
            "model__C": loguniform(1e-3, 1e4),
            "model__gamma": loguniform(1e-4, 10),
        }

    elif model_name == "rf":

        pipeline = Pipeline([
            ("model", RandomForestClassifier(
                random_state=random_state,
                n_jobs=1,
            ))
        ])

        param_dist = {
            "model__n_estimators": randint(200, 800),
            "model__max_depth": [None, 5, 10, 20, 30],
            "model__min_samples_split": randint(2, 15),
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", "log2", None],
            "model__class_weight": [
                None,
                "balanced",
                "balanced_subsample",
            ],
        }

    elif model_name == "xgb":

        pipeline = Pipeline([
            ("model", XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                device="cpu",
                random_state=random_state,
                n_jobs=1,
            ))
        ])

        param_dist = {
            "model__n_estimators": randint(100, 800),
            "model__learning_rate": loguniform(1e-3, 0.2),
            "model__max_depth": randint(2, 8),
            "model__min_child_weight": loguniform(0.5, 20),
            "model__gamma": loguniform(1e-4, 10),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_alpha": loguniform(1e-5, 10),
            "model__reg_lambda": loguniform(1e-2, 100),
        }

    else:
        raise ValueError(f"Unknown model: {model_name}")

    
    # Randomized search
    
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="neg_log_loss",
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )

    search.fit(X, y, groups=groups)

    
    # Results
    idx = search.best_index_

    return {
        "best_model": search.best_estimator_,
        "best_params": search.best_params_,
        "best_score": search.best_score_,
        "best_std": search.cv_results_[
            "std_test_score"
        ][idx],
        "cv_results": search.cv_results_,
    }

# Stratified sampling of windows for each class

def stratified_sample_windows(
    X_windows,
    y_windows,
    percentage,
    random_state=123,
):

    if not 0 < percentage <= 1:
        raise ValueError(
            "percentage debe estar entre 0 y 1"
        )

    rng = np.random.default_rng(random_state)

    X_sampled = []
    y_sampled = []

    for X, y in zip(X_windows, y_windows):

        indices_selected = []

        # Muestrear cada clase por separado
        for cls in np.unique(y):

            indices_cls = np.flatnonzero(y == cls)

            n_cls = len(indices_cls)

            n_sample = max(
                1,
                int(np.round(n_cls * percentage))
            )

            selected = rng.choice(
                indices_cls,
                size=n_sample,
                replace=False
            )

            indices_selected.extend(selected)

        # Mezclar las clases
        indices_selected = np.array(
            indices_selected,
            dtype=int
        )

        rng.shuffle(indices_selected)

        X_sampled.append(
            X[indices_selected]
        )

        y_sampled.append(
            y[indices_selected]
        )

    return X_sampled, y_sampled

# Fit frequentist classifiers for each window

def build_classifier(model_name, params, random_state=123):

    if model_name == "lr":
        model = LogisticRegression(
            solver="saga",
            penalty="elasticnet",
            max_iter=5000,
            random_state=random_state,
            **params,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    elif model_name == "svc_linear":
        model = SVC(
            kernel="linear",
            probability=True,
            random_state=random_state,
            **params,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    elif model_name == "svc_rbf":
        model = SVC(
            kernel="rbf",
            probability=True,
            random_state=random_state,
            **params,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    elif model_name == "rf":
        return RandomForestClassifier(
            random_state=random_state,
            n_jobs=1,
            **params,
        )

    elif model_name == "xgb":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            random_state=random_state,
            n_jobs=1,
            **params,
        )

    raise ValueError(f"Unknown model: {model_name}")