#%%
# ==== Import packages ====
import os
import sys
import json
from pathlib import Path


import numpy as np


import cmdstanpy
import helper

import matplotlib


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
# ==== Stratified Sampling =====

def sample_holes_windows(
    X_tools,
    y_tools,
    tools,
    windows_ms,
    hole_fraction=1.0,
    time_fraction=0.15,
    random_state=123,
):

    if not 0 < hole_fraction <= 1:
        raise ValueError("hole fraction must be within 0 and 1")
    if not 0 < time_fraction <= 1:
        raise ValueError("time fraction must be within 0 and 1")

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

            # Select holes
            n_holes_sample = max(
                1,
                int(round(n_holes * hole_fraction))
            )

            hole_idx = rng.choice(
                n_holes,
                size=n_holes_sample,
                replace=False
            )

            # Select time stamps for selected holes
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

                # Gruping by tool and id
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
    time_fraction=0.15,
    random_state=123,
)

# ==== Equalizar ventanas ====
min_size = min(min(len(y) for y in y_windows), 5000)  
rng_eq   = np.random.default_rng(123)

for w in range(len(X_windows)):
    idx               = rng_eq.choice(len(y_windows[w]), size=min_size, replace=False)
    X_windows[w]      = X_windows[w][idx]
    y_windows[w]      = y_windows[w][idx]
    groups_windows[w] = groups_windows[w][idx]


#%%
# ==== Export data for Colab ====
np.savez(
    "data_optimize.npz",
    **{f"X_{w}": X_windows[w] for w in range(len(X_windows))},
    **{f"y_{w}": y_windows[w] for w in range(len(y_windows))},
    **{f"groups_{w}": groups_windows[w] for w in range(len(groups_windows))},
)

model_names = [
    "lr",
    "svc_linear",
    "svc_rbf",
    "rf",
    "xgb",
]

config_optimize = {
    "windows_ms": windows_ms,
    "n_windows":  len(windows_ms),
    "n_iter":     30,
    "splits":     5,
    "seed":       seed,
    "model_names": model_names,
}

#with open("config_optimize.json", "w") as f:
#    json.dump(config_optimize, f, indent=4)



#%%
# ==== Optimize models ====

model_names = [
    "lr",
    "svc_linear",
    "svc_rbf",
    "rf",
    "xgb",
]

optimized_models = {}

for w in range(len(X_windows)):

    print(f"\n{'='*60}")
    print(f"WINDOW {windows_ms[w]}")
    print(f"{'='*60}")

    optimized_models[w] = {}

    for model_name in model_names:

        print(f"\n>>> {model_name}")

        result = helper.optimize_classifier(
            model_name=model_name,
            X=X_windows[w],
            y=y_windows[w],
            groups=groups_windows[w],
            n_iter=30,
            splits=5,
            random_state=seed,
            n_jobs=-1,
        )

        optimized_models[w][model_name] = result

        print(
            f"log-loss = {-result['best_score']:.5f} "
            f"+/- {result['best_std']:.5f}"
        )
        print(f"params = {result['best_params']}")

# %%
# ==== Best parameters ====
model_params = {
    w: {
        model: {
            key.replace("model__", ""): value
            for key, value in result["best_params"].items()
        }
        for model, result in optimized_models[w].items()
    }
    for w in optimized_models
}

with open("model_params.json", "w") as f:
    json.dump(model_params, f, indent=4)

# %%
