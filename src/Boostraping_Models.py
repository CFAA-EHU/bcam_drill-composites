# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


import cmdstanpy
import helper
import matplotlib


from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
import matplotlib.pyplot as plt


matplotlib.use("TkAgg")
def _configure_cmdstan_from_env() -> None:
    """Ensure cmdstanpy can find CmdStan installed inside the active env."""
    if os.environ.get('CMDSTAN'):
        return

    cmdstan_candidate = Path(sys.executable).resolve().parent / 'cmdstan'
    if cmdstan_candidate.exists():
        cmdstanpy.set_cmdstan_path(str(cmdstan_candidate))


_configure_cmdstan_from_env()

#%%
# ==== Load data ====

entry_material = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
tools = np.array([2, 3, 4, 5])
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
#%%
# ==== Data for training ====
tools_train = np.array([3, 4, 5])
test_tool = np.setdiff1d(tools, tools_train)[0]

windows_ms = [
    (0, 25),
    (25, 60),
    (60, 130),
    (130, 290),
]

sample_frac = 0.10
seed = 123
threshold = 1.

X_tools, y_tools = {}, {}

for tool, features in features_tools.items():

    # Detect start drilling
    cut = np.diff(features[:, 0, :], n=1, axis=-1)**2 / dt
    cut = np.argmax(cut > threshold, axis=-1)

    n_holes = features.shape[0]
    n_features = features.shape[1]

    X_windows = {}

    for start_ms, end_ms in windows_ms:

        start_samples = int(start_ms / (1000 * dt))
        end_samples   = int(end_ms   / (1000 * dt))

        sample_idx = (
            cut[:, None]
            + np.arange(start_samples, end_samples)[None, :]
        )

        n_window_samples = end_samples - start_samples

        sample_idx = np.broadcast_to(
            sample_idx[:, None, :],
            (n_holes, n_features, n_window_samples)
        )

        x = np.take_along_axis(
            features,
            sample_idx,
            axis=-1
        )

        # (holes, features, time) -> (holes, time, features)
        x = np.transpose(x, (0, 2, 1))

        # (holes*time, features)
        #x = x.reshape(-1, n_features)

        X_windows[(start_ms, end_ms)] = x

    if entry_material[tool] == 'a':
        y = 0
    else:
        y = 1

    X_tools[tool] = X_windows
    y_tools[tool] = y

#%%
def sample_holes_windows(
    X_tools,
    y_tools,
    tools,
    windows_ms,
    hole_fraction=1.0,
    time_fraction=0.01,
    random_state=123,
):

    if not 0 < hole_fraction <= 1:
        raise ValueError("hole_fraction debe estar entre 0 y 1")
    if not 0 < time_fraction <= 1:
        raise ValueError("time_fraction debe estar entre 0 y 1")

    rng = np.random.default_rng(random_state)

    X_windows = []
    y_windows = []
    groups_windows = []

    for window in windows_ms:

        X_w, y_w, groups_w = [], [], []

        for tool in tools:

            X = X_tools[tool][window]
            y = y_tools[tool]

            n_holes, n_times, n_features = X.shape

            # Seleccionar agujeros
            n_holes_sample = max(
                1,
                int(round(n_holes * hole_fraction))
            )

            hole_idx = rng.choice(
                n_holes,
                size=n_holes_sample,
                replace=False
            )

            # Seleccionar tiempos dentro de cada agujero
            n_time_sample = max(
                1,
                int(round(n_times * time_fraction))
            )

            X_sample = []
            groups_sample = []

            for h in hole_idx:

                time_idx = rng.choice(
                    n_times,
                    size=n_time_sample,
                    replace=False
                )

                X_sample.append(X[h, time_idx, :])

                # Grupo único = herramienta + agujero
                groups_sample.extend(
                    [tool * 1000 + h] * n_time_sample
                )

            X_sample = np.vstack(X_sample)

            y_sample = np.full(
                X_sample.shape[0],
                y,
                dtype=int
            )

            X_w.append(X_sample)
            y_w.append(y_sample)
            groups_w.append(
                np.asarray(groups_sample, dtype=int)
            )

        X_windows.append(np.vstack(X_w))
        y_windows.append(np.concatenate(y_w))
        groups_windows.append(np.concatenate(groups_w))

    return X_windows, y_windows, groups_windows

X_windows, y_windows, groups_windows = sample_holes_windows(
    X_tools=X_tools,
    y_tools=y_tools,
    tools=tools_train,
    windows_ms=windows_ms,
    hole_fraction=1.0,
    time_fraction=0.025,
    random_state=123,
)


#%%
def bootstrap_windows(
    X_windows,
    y_windows,
    groups_windows,
    n_bootstrap=100,
    random_state=123,
):

    rng = np.random.default_rng(random_state)
    bootstrap_samples = []

    for w, (X, y, groups) in enumerate(
        zip(X_windows, y_windows, groups_windows)
    ):

        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        samples_w = []

        for b in range(n_bootstrap):

            # Agujeros seleccionados con reemplazo
            selected_groups = rng.choice(
                unique_groups,
                size=n_groups,
                replace=True
            )

            indices = np.concatenate([
                np.flatnonzero(groups == g)
                for g in selected_groups
            ])

            samples_w.append({
                "X": X[indices],
                "y": y[indices],
                "groups": groups[indices],
            })

        bootstrap_samples.append(samples_w)

    return bootstrap_samples



# %%

boost_samples = bootstrap_windows(
    X_windows=X_windows,
    y_windows=y_windows,
    groups_windows=groups_windows,
    n_bootstrap=50,
    random_state=123,
)

def train_bootstrap_models(
    bootstrap_data,
    best_params,
    random_state=123,
):

    models = {}

    for w, bootstrap_list in enumerate(bootstrap_data):

        models[w] = {}

        for b, data in enumerate(bootstrap_list):

            X = data["X"]
            y = data["y"]

            models[w][b] = {}

            for model_name, params in best_params[w].items():

                print(
                    f"Window {w} | Bootstrap {b + 1}/{len(bootstrap_list)} "
                    f"| Training {model_name}...",
                    flush=True
                )

                model = helper.build_classifier(
                    model_name=model_name,
                    params=params,
                    random_state=random_state + b,
                )

                model.fit(X, y)

                models[w][b][model_name] = model

    return models


from model_optimize import model_params

models_bootstrap = train_bootstrap_models(
    bootstrap_data=boost_samples,
    best_params=model_params,
    random_state=123)



# %%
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

    # Señal completa del agujero
    X = features[hole].T
    signal = features[hole, 0]

    n_time = len(signal)

    # Detectar inicio
    fc = np.diff(signal)**2 / dt
    cut = np.argmax(fc > threshold)

    # Tiempo relativo al inicio
    rel = np.arange(n_time) - cut

    # Límites de las ventanas en muestras
    bounds = np.array([
        int(start / (1000 * dt))
        for start, _ in windows_ms
    ])

    # Asignar modelo a cada instante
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
    proba = np.empty((n_time, n_boot))

    # Predecir usando SIEMPRE la señal real
    for w in range(len(windows_ms)):

        idx = np.flatnonzero(window_id == w)

        if len(idx) == 0:
            continue

        X_w = X[idx]

        models = [
            models_bootstrap[w][b][model_name]
            for b in range(n_boot)
        ]

        proba[idx] = np.column_stack([
            model.predict_proba(X_w)[:, 1]
            for model in models
        ])

        return {
        "proba": proba,
        "mean": proba.mean(axis=1),
        "median": np.median(proba, axis=1),
        "low": np.percentile(proba, 2.5, axis=1),
        "high": np.percentile(proba, 97.5, axis=1),
        "signal": signal,
        "time": np.arange(n_time) * dt,
        "cut": cut,
        "cut_time": cut * dt,
        "window_id": window_id,
        }

report = predict_test_hole(
    models_bootstrap=models_bootstrap,
    features_tools=features_tools,
    test_tool=test_tool,
    hole=140,
    windows_ms=windows_ms,
    model_name="lr",
    dt=dt,
    threshold=threshold,
)

# %%
def plot_test_hole(report, model_name, figsize=(12, 6)):

    time = report["time"]
    signal = report["signal"]

    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    ax1.plot(
        time,
        signal,
        linewidth=0.8,
        alpha=0.6,
        label="Feature 0"
    )

    ax2.plot(
        time,
        report["mean"],
        linewidth=1.5,
        label="Probability",
        color= "red"
    )

    ax2.fill_between(
        time,
        report["low"],
        report["high"],
        alpha=0.2,
        label="95% CI"
    )

    ax1.axvline(
        report["cut_time"],
        linestyle="--",
        alpha=0.7,
        label="Transition"
    )

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Feature 0")
    ax2.set_ylabel("Probability of CFRP")
    ax2.set_ylim(0, 1.05)

    ax1.set_title(
        f"Test tool {model_name} | Hole"
    )

    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


model_names = [
    "lr",
    "svc_linear",
    "svc_rbf",
    "rf",
    "xgb",
]


plot_test_hole(report, model_name= model_names[4], figsize=(12, 6))



x   # %%
