#!/usr/bin/env python3

# ==== Import packages ====
import os
import re
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import scipy
from scipy.stats import randint, uniform, loguniform

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from xgboost import XGBClassifier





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
def get_stable_features(
        features:dict[int, np.ndarray],
        frac_holes:float = 1.,
        frac_times:float = 1.,
        seed=None,
        flatten: bool = True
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
        # (holes, features, time) -> (holes, time, features)
        x = np.transpose(x, (0, 2, 1))
        
        if flatten:
        
            # Frecuentistas
            n_samples = x.shape[0] * x.shape[1]
            n_features = x.shape[2]
        
            X = x.reshape(n_samples, n_features)
        
            if entry_material_[tool] == 'a':
                y = np.zeros(n_samples, dtype=int)
            else:
                y = np.ones(n_samples, dtype=int)
        
        else:
        
            # Modelo secuencial
            X = x
        
            if entry_material_[tool] == 'a':
                y = np.zeros((x.shape[0], x.shape[1]), dtype=int)
            else:
                y = np.ones((x.shape[0], x.shape[1]), dtype=int)

        X_tools[tool] = X
        y_tools[tool] = y
    return X_tools, y_tools


# Train boostrap models

def train_bootstrap_models(
    model_class,
    model_params: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups,
    B: int,
    total_size=None,
    random_state=None
):
    # Random state and Scaling data
    rng = np.random.default_rng(random_state) # Revisar la semilla con funcion spawn
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Get tool ids for balancing
    unique_tools = np.unique(groups)
    n_tools = len(unique_tools)
    
    # Sample size per tool and class
    if total_size is None:
        total_size = X.shape[0]
    
    # Samples per tools 
    samples_per_tool = total_size // n_tools
    remainder = total_size % n_tools  # if not exact the first tools get 1 more obs
    
    models = []
    
    for b in range(B):
        indices_boot = []
        for i, tool in enumerate(unique_tools):
            # Index per tool
            mask_tool = groups == tool
            idx_tool = np.where(mask_tool)[0]
            y_tool = y[mask_tool]
            
            # Split index per class
            idx_class0 = idx_tool[y_tool == 0]
            idx_class1 = idx_tool[y_tool == 1]
            
            # Number of samples for this tools in this replic
            n_tool = samples_per_tool + (1 if i < remainder else 0)
            
            # Balance classes into the tool
            n_per_class = n_tool // 2
            # Adjust if its odd
            n0 = n_per_class
            n1 = n_tool - n0
            
            # If a class does not have a enough samples use all data
            n0 = min(n0, len(idx_class0))
            n1 = min(n1, len(idx_class1))
            
            # Resampling with replace
            boot0 = rng.choice(idx_class0, size=n0, replace=True)
            boot1 = rng.choice(idx_class1, size=n1, replace=True)
            
            indices_boot.append(np.concatenate([boot0, boot1]))
        
        # Mix all indexes
        idx_boot = np.concatenate(indices_boot)
        rng.shuffle(idx_boot)
        
        # Create bootstrap sample
        X_boot = X_scaled[idx_boot]
        y_boot = y[idx_boot]
        
        # Instanciar y entrenar modelo
        if 'random_state' in model_params:
            # Some models has random state
            params = model_params.copy()
            params['random_state'] = b if random_state is None else random_state + b
        else:
            params = model_params
        
        model = model_class(**params)
        model.fit(X_boot, y_boot)
        models.append(model)
        
        if (b+1) % 20 == 0 or b == 0:
            print(f"Bootstrap réplica {b+1}/{B}")
    
    return scaler, models


def predict_bootstrap_proba(models, X, scaler=None):
      
    if scaler is not None:
        X = scaler.transform(X)
 
    probas = np.column_stack([model.predict_proba(X)[:, 1] for model in models])
    return probas


def _bootstrap_stats(proba_matrix):
    mean = np.mean(proba_matrix, axis=1)
    ci_low = np.percentile(proba_matrix, 2.5, axis=1)
    ci_high = np.percentile(proba_matrix, 97.5, axis=1)
    return mean, ci_low, ci_high


# Get probs and IC for models

def report_data(
    models,
    scaler,
    features_tool,
    X_stable,
    dt,
    delta,
    list_delays,
    subsample_factor=1,
    holes=None
):

    n_holes = features_tool.shape[0]
    n_time = features_tool.shape[2]

    subsample_factor = int(subsample_factor)

    # Transition index
    fc = (np.diff(features_tool[:, 0, :], axis=-1) / dt) ** 2
    id_change = np.argmax(fc > delta, axis=-1)

    # Stable zone
    probas_stable = predict_bootstrap_proba(models, X_stable, scaler=scaler)
    stable_mean, stable_ci_low, stable_ci_high = _bootstrap_stats(probas_stable)

    # Transition probabilities
    transition_probas = {}
    transition_mean = {}
    transition_ci_low = {}
    transition_ci_high = {}

    for delay in list_delays:

        idx = id_change[:, None, None] + delay

        X_trans = np.take_along_axis(
            features_tool[:, :, :],
            idx,
            axis=-1
        )[..., 0]

        probas_trans = predict_bootstrap_proba(
            models,
            X_trans,
            scaler=scaler
        )

        mean, low, high = _bootstrap_stats(probas_trans)

        transition_probas[delay] = probas_trans
        transition_mean[delay] = mean
        transition_ci_low[delay] = low
        transition_ci_high[delay] = high

    # Temporal evolution
    if holes is None:
        holes = range(n_holes)

    time_idx = np.arange(0, n_time, subsample_factor)
    time_axis = time_idx * dt

    time_probas = []
    time_mean = []
    time_ci_low = []
    time_ci_high = []
    hole_data = []

    for h in holes:

        X_time = features_tool[h, :, :].T

        probas_time = predict_bootstrap_proba(
            models,
            X_time,
            scaler=scaler
        )

        mean, low, high = _bootstrap_stats(probas_time)

        time_probas.append(probas_time[time_idx])
        time_mean.append(mean[time_idx])
        time_ci_low.append(low[time_idx])
        time_ci_high.append(high[time_idx])
        hole_data.append(features_tool[h, 0, time_idx])

    precalc = {
        "stable_mean": stable_mean,
        "stable_ci_low": stable_ci_low,
        "stable_ci_high": stable_ci_high,
        "transition_probas": transition_probas,
        "transition_mean": transition_mean,
        "transition_ci_low": transition_ci_low,
        "transition_ci_high": transition_ci_high,
        "time_probas": time_probas,
        "time_mean": time_mean,
        "time_ci_low": time_ci_low,
        "time_ci_high": time_ci_high,
        "hole_data": hole_data,
        "time_axis": time_axis,
        "id_change": id_change,
        "dt": dt,
        "holes": list(holes)
    }

    return precalc


# Report per hole

def plot_model_report(
    precalc,
    hole,
    delay,
    material,
    model_name,
    figsize=(10, 8)
):
    # 1. Localizar la posición del agujero en las listas precalculadas
    if 'holes' in precalc and precalc['holes'] is not None:
        try:
            hole_pos = precalc['holes'].index(hole)
        except ValueError:
            raise ValueError(f"El agujero {hole} no está en la lista de agujeros precalculados: {precalc['holes']}")
    else:
        hole_pos = hole

    # 2. Extraer las estadísticas necesarias
    stable_mean = precalc['stable_mean']
    trans_mean  = precalc['transition_mean'][delay]
    time_mean   = precalc['time_mean'][hole_pos]
    time_ci_low = precalc['time_ci_low'][hole_pos]
    time_ci_high = precalc['time_ci_high'][hole_pos]
    hole_data   = precalc['hole_data'][hole_pos]
    time_axis   = precalc['time_axis']
    id_change_h = precalc['id_change'][hole]   # id_change es array completo, se indexa con el número original
    dt          = precalc['dt']
    delay_ms    = delay * dt * 1000

    # 3. Crear figura
    fig, axs = plt.subplots(2, 2, figsize=figsize)

    # Panel (0,0): Estable
    axs[0, 0].hist(stable_mean, bins=40, color='C0', edgecolor='white')
    axs[0, 0].set_title(f"Stable zone - {material}")
    axs[0, 0].set_xlabel("Probability of CFRP")
    axs[0, 0].set_ylabel("Frequency")
    axs[0, 0].set_yscale('log')

    # Panel (1,0): Transición
    axs[1, 0].hist(trans_mean, bins=40, color='C0', edgecolor='white')
    axs[1, 0].set_title(f"{delay_ms:.0f} ms into transition - {material}")
    axs[1, 0].set_xlabel("Probability of CFRP")

    # Panel (0,1): Evolución temporal completa
    ax_twin0 = axs[0, 1].twinx()
    axs[0, 1].plot(time_axis, time_mean, color='C0', label=f'{model_name} mean')
    axs[0, 1].fill_between(time_axis, time_ci_low, time_ci_high,
                           alpha=0.25, color='C0', label='95% CI')
    ax_twin0.plot(time_axis, hole_data, color='black', alpha=0.5, linewidth=0.8)
    axs[0, 1].set_title(f"Probability in time: hole {hole}")
    axs[0, 1].set_xlabel("Time (s)")
    axs[0, 1].set_ylabel("Probability of CFRP")
    axs[0, 1].set_ylim(0, 1.05)
    ax_twin0.set_yticks([])

    # Panel (1,1): Zoom
    ax_twin1 = axs[1, 1].twinx()
    axs[1, 1].plot(time_axis, time_mean, color='C0')
    axs[1, 1].fill_between(time_axis, time_ci_low, time_ci_high,
                           alpha=0.25, color='C0')
    ax_twin1.plot(time_axis, hole_data, color='black', alpha=0.5, linewidth=0.8)

    t_change = id_change_h * dt
    t_detect = (id_change_h + delay) * dt
    axs[1, 1].axvline(t_change, color='red', linestyle='--', label='Transition')
    axs[1, 1].axvline(t_detect, color='magenta', linestyle='--', label='Detection')

    margin = 0.2
    xlim_left = max(0, t_change - margin)
    xlim_right = t_detect + margin
    axs[1, 1].set_xlim(xlim_left, xlim_right)
    axs[1, 1].set_ylim(0, 1.05)
    axs[1, 1].set_title(f"Zoom to transition: hole {hole}")
    axs[1, 1].set_xlabel("Time (s)")
    axs[1, 1].set_ylabel("Probability of CFRP")
    axs[1, 1].legend(loc='upper left')
    ax_twin1.set_yticks([])

    fig.suptitle(f"Model: {model_name} | Tool {precalc.get('tool_id', '')}",
                 fontsize=13, y=1.02)
    fig.subplots_adjust(wspace=0.3, hspace=0.4)
    plt.show()


# Time detection

def detection_report(
    precalc,
    hole,
    thresholds=(0.75, 0.85, 0.95, 0.99),
    m=5,
    ci=95
):

    try:
        hole_pos = precalc["holes"].index(hole)
    except ValueError:
        raise ValueError(f"Hole {hole} was not precalculated.")

    proba_matrix = precalc["time_probas"][hole_pos]
    id_change = precalc["id_change"][hole]
    dt = precalc["dt"]

    alpha = (100 - ci) / 2
    lower = np.percentile(proba_matrix, alpha, axis=1)

    results = {}

    for threshold in thresholds:

        detected = False

        for start in range(id_change, len(lower) - m + 1):

            if np.all(lower[start:start+m] >= threshold):

                end = start + m - 1
                sample_delay = start - id_change

                results[threshold] = {
                    "detected": True,
                    "threshold": threshold,
                    "id_change": id_change,
                    "id_detection_start": start,
                    "id_detection_end": end,
                    "sample_delay": sample_delay,
                    "time_delay": sample_delay * dt,
                    "time_delay_ms": sample_delay * dt * 1000,
                    "lower_probability": lower[start]
                }

                detected = True
                break

        if not detected:

            results[threshold] = {
                "detected": False,
                "threshold": threshold,
                "id_change": id_change,
                "id_detection_start": None,
                "id_detection_end": None,
                "sample_delay": None,
                "time_delay": np.nan,
                "time_delay_ms": np.nan,
                "lower_probability": np.nan
            }

    return results

# Define for variable selection

def pls_vip(pls):

    T = pls.x_scores_
    W = pls.x_weights_
    Q = pls.y_loadings_

    p = W.shape[0]
    h = W.shape[1]

    s = np.diag(T.T @ T @ Q.T @ Q)

    total_s = np.sum(s)

    vip_scores = np.zeros(p)

    for j in range(p):

        weight = np.array([
            (W[j, a]**2) / np.sum(W[:, a]**2)
            for a in range(h)
        ])

        vip_scores[j] = np.sqrt(
            p * np.sum(s * weight) / total_s
        )

    return vip_scores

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

    cv = GroupKFold(n_splits=splits)

    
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


def optimize_windows(
    X_windows,
    y_windows,
    groups_windows,
    models=("lr", "svc_linear", "svc_rbf", "rf", "xgb"),
    n_iter=40,
    splits=3,
    random_state=123,
    n_jobs=-1,
):

    results = {}

    for w, (X, y, groups) in enumerate(
        zip(X_windows, y_windows, groups_windows)
    ):

        print("\n" + "=" * 60)
        print(f"WINDOW {w}")
        print(f"N = {len(y)}")
        print(f"Tools = {np.unique(groups)}")
        print("=" * 60)

        results[w] = {}

        for model_name in models:

            print(f"\n>>> Optimizing {model_name}")

            results[w][model_name] = optimize_classifier(
                model_name=model_name,
                X=X,
                y=y,
                groups=groups,
                n_iter=n_iter,
                splits=splits,
                random_state=random_state,
                n_jobs=n_jobs,
            )

            result = results[w][model_name]

            print(
                f"Best log-loss: "
                f"{-result['best_score']:.5f}"
            )

            print(
                f"Best params: "
                f"{result['best_params']}"
            )

    return results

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

