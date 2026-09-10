# %%
# ==== Import packages ====
import os
import sys
from pathlib import Path
import joblib

import pandas as pd
import numpy as np

import helper

#%%
# ==== Import test tool =====
entry_material = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
tools = np.array([2])

data_tools = {}

for tool in tools:
    data_file = helper.get_files('Kistler', tool)
    features = ['Fz']
    data, dt = helper.clean_data(data_file, features)
    data = data[:, 0]
    data = data - np.mean(data[..., :5000], axis=-1, keepdims=True)
    data_tools[tool] = data
del data

# ==== Extract features ====
features_tools = helper.get_features(
    {k: data_tools[k] for k in tools},
    dt
)

# ==== Load models =====
models_bootstrap = joblib.load('models_bootstrap.joblib')

holes = np.arange(0, 160, step = 10)
test_tool = 2
models = ['lr', 'svc_linear', 'svc_rbf', 'rf', 'xgb']
threshold = 1.

windows_ms = [
    (0, 25),
    (25, 60),
    (60, 130),
    (130, 290),
]


#%%
# ==== Preditions for test tool ====

def predict_test_hole(
    models_bootstrap,
    features_tools,
    test_tool,
    hole,
    windows_ms,
    model_name,
    dt,
    threshold=1.0,
):

    features = features_tools[test_tool]

    X = features[hole].T
    signal = features[hole, 0]

    n_time = len(signal)

    # Detect drilling start
    fc = (np.diff(signal))**2 / dt
    cut = np.argmax(fc > threshold)

    # Only predict from cut onward
    X_cut = X[cut:]

    n_predict = len(X_cut)

    # Time relative to cut
    rel = np.arange(n_predict)

    # Window boundaries in samples
    bounds = np.array([
        int(start / (1000 * dt))
        for start, _ in windows_ms
    ])

    window_id = np.searchsorted(
        bounds,
        rel,
        side="right"
    ) - 1

    window_id = np.clip(
        window_id,
        0,
        len(windows_ms) - 1
    )

    n_boot = len(models_bootstrap[0])

    proba = np.empty(
        (n_predict, n_boot)
    )

    # Predict only after cut
    for w in range(len(windows_ms)):

        idx = np.flatnonzero(
            window_id == w
        )

        if idx.size == 0:
            continue

        X_w = X_cut[idx]

        proba[idx] = np.column_stack([
            models_bootstrap[w][b][model_name]
            .predict_proba(X_w)[:, 1]
            for b in range(n_boot)
        ])

    return {
        "proba": proba,
        "mean": proba.mean(axis=1),
        "median": np.median(proba, axis=1),
        "low": np.percentile(proba, 2.5, axis=1),
        "high": np.percentile(proba, 97.5, axis=1),

        # Signal completo, para poder graficarlo
        "signal": signal,

        # Tiempo relativo al inicio del corte
        "time": np.arange(n_predict) * dt,

        "cut": cut,
        "cut_time": cut * dt,

        # Window assigned to each predicted sample
        "window_id": window_id,
    }

#%%
# ==== Prediction for several confidence level ====

# %%
# ==== Predictions for test tool ====

def predict_test_hole(
    models_bootstrap,
    features_tools,
    test_tool,
    holes,
    windows_ms,
    model_name,
    dt,
    y_test,
    threshold=1.0,
):
    features = features_tools[test_tool]   # (n_holes, n_features, n_time)
    n_boot   = len(models_bootstrap[0])

    # Window boundaries in samples
    bounds = np.array([
        int(start / (1000 * dt))
        for start, _ in windows_ms
    ])

    reports = {}

    for hole in holes:

        signal = features[hole, 0]   # (n_time,)
        X      = features[hole].T    # (n_time, n_features)

        # Detect cut 
        fc         = np.diff(signal) ** 2 / dt
        crossings  = np.flatnonzero(fc > threshold)

        if crossings.size == 0:
            reports[hole] = None
            continue

        cut     = crossings[0]
        X_cut   = X[cut:]
        n_pred  = len(X_cut)

        # Assign each sample to a window
        rel       = np.arange(n_pred)
        window_id = np.clip(
            np.searchsorted(bounds, rel, side="right") - 1,
            0,
            len(windows_ms) - 1,
        )

        # Bootstrap predictions
        proba = np.full((n_pred, n_boot), np.nan)

        for w in range(len(windows_ms)):
            idx = np.flatnonzero(window_id == w)
            if idx.size == 0:
                continue
            X_w = X_cut[idx]
            proba[idx] = np.column_stack([
                models_bootstrap[w][b][model_name]
                .predict_proba(X_w)[:, 1]
                for b in range(n_boot)
            ])

        # Orient to entry material: P(entry material) always increasing at detection
        if y_test == 0:
            proba = 1 - proba

        reports[hole] = {
            "proba":     proba,
            "mean":      np.nanmean(proba, axis=1),
            "median":    np.nanmedian(proba, axis=1),
            "low":       np.nanpercentile(proba, 2.5, axis=1),
            "high":      np.nanpercentile(proba, 97.5, axis=1),
            "signal":    signal,
            "time":      np.arange(n_pred) * dt,
            "cut":       cut,
            "cut_time":  cut * dt * 1000,   # ms
            "window_id": window_id,
        }

    return reports


# ==== Run predictions ====

y_test  = 1 if entry_material[test_tool] == 'c' else 0

reports = {}

for model in models:
    print(f"\nModel: {model}")
    reports[model] = predict_test_hole(
        models_bootstrap=models_bootstrap,
        features_tools=features_tools,
        test_tool=test_tool,
        holes=holes,
        windows_ms=windows_ms,
        model_name=model,
        dt=dt,
        y_test=y_test,
        threshold=threshold,
    )


# %%
# ==== Detection time table ====

def build_detection_table(
    reports,
    models,
    holes,
    probabilities,
    m=100,
    use="low",
):
    rows = []

    for model in models:
        for hole in holes:

            report = reports[model][hole]
            row    = {"model": model, "hole": hole}

            # Hole with no detected cut
            if report is None:
                for p in probabilities:
                    row[f"t_{p}"] = np.nan
                rows.append(row)
                continue

            p_series = report[use]   # (n_pred,)

            for p in probabilities:

                above = p_series >= p

                if m == 1:
                    idx = np.flatnonzero(above)
                else:
                    consecutive = np.convolve(
                        above.astype(np.int8),
                        np.ones(m, dtype=np.int8),
                        mode="valid",
                    )
                    idx = np.flatnonzero(consecutive == m) + m - 1

                row[f"t_{p}"] = (
                    report["time"][idx[0]] * 1000   # s → ms
                    if idx.size > 0
                    else np.nan
                )

            rows.append(row)

    return pd.DataFrame(rows)


#%%
# ==== Run ====

probability_levels = [0.90, 0.95, 0.99, 0.999]
m = 500

detection_df = build_detection_table(
    reports=reports,
    models=models,
    holes=holes,
    probabilities=probability_levels,
    m=m,
    use="low",
)

# ==== Summary ====

summary_df = (
    detection_df
    .melt(
        id_vars=["model", "hole"],
        value_vars=[f"t_{p}" for p in probability_levels],
        var_name="probability",
        value_name="detection_time_ms",
    )
    .assign(probability=lambda df: df["probability"].str.replace("t_", "").astype(float))
    .groupby(["model", "probability"])["detection_time_ms"]
    .agg(mean_ms="mean", std_ms="std", n="count")
    .reset_index()
)


# %%
