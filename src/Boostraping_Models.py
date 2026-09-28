#%%
# ==== Import packages ====
import os
import sys
import json
import joblib

from pathlib import Path
import numpy as np

import helper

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

sample_frac = 0.1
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
# ==== Export for Colab ====
np.savez(
    "data_bootstrap.npz",
    **{
        f"X_{tool}_{s}_{e}": X_tools[tool][(s, e)]
        for tool in tools_train
        for s, e in windows_ms
    },
)

config_bootstrap = {
    "windows_ms":   windows_ms,
    "tools_train":  [int(t) for t in tools_train],
    "y_tools":      {str(t): int(y_tools[t]) for t in tools_train},
    "time_fraction": 0.1,
    "n_bootstrap":  50,
    "seed":         seed,
}

with open("config_bootstrap.json", "w") as f:
    json.dump(config_bootstrap, f, indent=4)



#%%
# ==== Boostrapping samples for frequentist model train ====
def bootstrap_windows(
    X_tools,
    y_tools,
    tools,
    windows_ms,
    time_fraction=0.05,
    n_bootstrap=100,
    random_state=123,
):
    rng = np.random.default_rng(random_state)
    bootstrap_samples = []

    for window in windows_ms:
        samples_w = []

        for b in range(n_bootstrap):
            X_b, y_b, groups_b = [], [], []

            for tool in tools:
                X = X_tools[tool][window]       # (n_holes, n_times, n_features)
                n_holes, n_times, n_features = X.shape
                n_time_sample = max(1, int(round(n_times * time_fraction)))

                # Resample holes with replacement
                hole_idx = rng.choice(n_holes, size=n_holes, replace=True)

                X_sample, groups_sample = [], []

                for h in hole_idx:
                    # Resample time points without replacement
                    time_idx = rng.choice(n_times, size=n_time_sample, replace=False)
                    X_sample.append(X[h, time_idx, :])
                    groups_sample.extend([tool * 1000 + h] * n_time_sample)

                X_sample = np.vstack(X_sample)
                y_sample = np.full(X_sample.shape[0], y_tools[tool], dtype=int)

                X_b.append(X_sample)
                y_b.append(y_sample)
                groups_b.extend(groups_sample)


            samples_w.append({
                "X": np.vstack(X_b),
                "y": np.concatenate(y_b),
                "groups": np.array(groups_b, dtype=int),
            })

        bootstrap_samples.append(samples_w)

    return bootstrap_samples


boost_samples = bootstrap_windows(
    X_tools=X_tools,
    y_tools=y_tools,
    tools=tools_train,
    windows_ms=windows_ms,
    time_fraction=0.05,
    n_bootstrap=50,
    random_state=123,
)



# %%
# ==== Training models with boostrapped samples ====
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


with open("model_params.json", "r") as f:
    model_params = json.load(f)

model_params = {
    int(w): params
    for w, params in model_params.items()
}

models_bootstrap = train_bootstrap_models(
    bootstrap_data=boost_samples,
    best_params=model_params,
    random_state=123)

# Save models 
#joblib.dump(
#    models_bootstrap,
#    "models_bootstrap.joblib"
#)
