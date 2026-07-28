#%%
# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from sklearn.preprocessing import StandardScaler
import cmdstanpy

import matplotlib
import matplotlib.pyplot as plt

import helper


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
X_tools, y_tools = helper.get_stable_features(
    features_tools,
    frac_holes=1.,
    frac_times=0.01,
    seed=1234,
)

#%%
# === Data for training ===
tools_train = [2, 3, 5]
X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
sc = StandardScaler()
X = sc.fit_transform(X[:,:4])


#%%
from sklearn.ensemble import RandomForestClassifier

# === Boostrap Random Forest ===
B = 100

rng = np.random.default_rng(123)

rf_models = []

for b in range(B):

    # Bootstrap del conjunto de entrenamiento
    idx = rng.choice(
        X.shape[0],
        size=X.shape[0],
        replace=True
    )

    X_boot = X[idx]
    y_boot = y[idx]

    rf = RandomForestClassifier(
        n_estimators=500,
        bootstrap=True,
        max_depth=None,
        min_samples_leaf=5,
        random_state=b,      # distinta semilla en cada RF
        n_jobs=-1
    )
    print(f"Fitting RF model {b+1}/{B}...")
    rf.fit(X_boot, y_boot)
    rf_models.append(rf)


#%%
# === Test on tool 4 ===

# Bootstrap probability draws
# =====================================================

B = len(rf_models)
rf_draws = {}

test_tool = np.setdiff1d(tools, tools_train)[0]

# -----------------------------
# Stable zone
# -----------------------------

X_stable = X_tools[test_tool][:, :4]
X_stable = sc.transform(X_stable)

rf_draws["stable"] = np.stack(
    [
        model.predict_proba(X_stable)[:,1]
        for model in rf_models
    ],
    axis=1
)

# -----------------------------
# Transition
# -----------------------------

fdata = features_tools[test_tool]

fc = (
    np.diff(fdata[:,0,:], axis=-1) / dt) ** 2

delta = 1e5

id_change = np.argmax(
    fc > delta,
    axis=-1
)

delay = 1000

idx = id_change[:,None,None] + delay

X_transition = np.take_along_axis(
    fdata[:,:4,:],
    idx,
    axis=-1
).squeeze(-1)


X_transition = sc.transform(
    X_transition
)

rf_draws["transition"] = np.stack(
    [
        model.predict_proba(X_transition)[:,1]
        for model in rf_models
    ],
    axis=1
)

# -----------------------------
# Complete time evolution
# -----------------------------

hole = 120

hole_data = features_tools[test_tool][hole]

X_time = hole_data[:4,:].T


X_time = sc.transform(
    X_time
)

rf_draws["time"] = np.stack(
    [
        model.predict_proba(X_time)[:,1]
        for model in rf_models
    ],
    axis=1
)


#%%
# ==========================================
# Plot test of Random Forest model
# ==========================================



fig, axs = plt.subplots(
    ncols=2,
    nrows=2,
    figsize=(10,8)
)

material = entry_material[test_tool]

B = len(rf_models)

# =====================================================
# Stable zone
# =====================================================

X_test = X_tools[test_tool][:,:4]
X_test = sc.transform(X_test)

p_mean = rf_draws['stable'].mean(axis=1)
ci_low = np.percentile(rf_draws['stable'],2.5,axis=1)
ci_high = np.percentile(rf_draws['stable'],97.5,axis=1)

axs[0,0].set_title(f"Stable zone - {material}")

axs[0,0].hist(
    p_mean,
    bins=40,
    label=material
)

axs[0,0].set_yscale("log")
axs[0,0].legend()
axs[0,0].set_xlabel("Probability of CFRP")

# =====================================================
# Transition
# =====================================================

fdata = features_tools[test_tool]

fc = (
    np.diff(
        fdata[:,0,:],
        axis=-1
    ) / dt
) ** 2

delta = 1e5

id_change = np.argmax(
    fc > delta,
    axis=-1
)

delay = 1000

idx = id_change[:,None,None] + delay

X_test = np.take_along_axis(
    fdata[:,:4,:],
    idx,
    axis=-1
).squeeze(-1)

X_test = sc.transform(X_test)

p_mean = rf_draws['transition'].mean(axis=1)

axs[1,0].set_title(
    f"{delay*dt*1000:.0f} ms into transition - {material}"
)

axs[1,0].hist(
    p_mean,
    bins=40
)

axs[1,0].set_xlabel(
    "Probability of CFRP"
)

# =====================================================
# Probability in time
# =====================================================

hole = 120
hole_data = features_tools[test_tool][hole]
nt = hole_data.shape[1]
X_time = hole_data[:4,:].T


X_time = sc.transform(X_time)
p_mean = rf_draws['time'].mean(axis=1)

ci_low = np.percentile(
    rf_draws['time'],
    2.5,
    axis=1
)

ci_high = np.percentile(
    rf_draws['time'],
    97.5,
    axis=1
)

time = np.arange(nt) * dt

axt = axs[0,1].twinx()

axs[0,1].set_title(
    f"Probability in time: hole {hole}"
)

axs[0,1].plot(
    time,
    p_mean,
    color="C0"
)

axs[0,1].fill_between(
    time,
    ci_low,
    ci_high,
    alpha=0.25,
    color="C0",
    label="95% CI"
)

axt.plot(
    time,
    hole_data[0],
    color="k",
    alpha=0.5
)

axs[0,1].set_ylabel(
    "Probability of CFRP"
)

axs[0,1].set_xlabel(
    "Time (s)"
)

axs[0,1].set_ylim(0,1)

axt.set_yticks([])

# =====================================================
# Zoom
# =====================================================

axt = axs[1,1].twinx()

axs[1,1].set_title(
    f"Zoom to transition: hole {hole}"
)

axs[1,1].plot(
    time,
    p_mean,
    color="C0"
)

axs[1,1].fill_between(
    time,
    ci_low,
    ci_high,
    alpha=0.25,
    color="C0"
)

axt.plot(
    time,
    hole_data[0],
    color="k",
    alpha=0.5
)

axs[1,1].axvline(
    id_change[hole]*dt,
    color="r",
    linestyle="--",
    label="Transition"
)

axs[1,1].axvline(
    (id_change[hole]+delay)*dt,
    color="m",
    linestyle="--",
    label="Detection"
)

axs[1,1].set_xlim(
    1.35,
    1.75
)

axs[1,1].set_ylim(0,1)

axs[1,1].set_xlabel(
    "Time (s)"
)

axs[1,1].set_ylabel(
    "Probability of CFRP"
)

axs[1,1].legend()

axt.set_yticks([])

fig.subplots_adjust(
    wspace=0.2,
    hspace=0.3
)

plt.show()

# %%
def get_stable_features_2(
    features: dict[int, np.ndarray],
    frac_holes: float = 1.0,
    frac_times: float = 1.0,
    seed: int | None = None,
):

    rng = np.random.default_rng(seed)

    hole_selection = {}
    time_selection = {}

    N = 0
    K = None

    for tool, ft_data in features.items():

        n_holes, n_features, n_times = ft_data.shape

        if K is None:
            K = n_features

        # Selección de agujeros
        if frac_holes < 1:
            holes = rng.choice(
                n_holes,
                size=int(np.ceil(frac_holes * n_holes)),
                replace=False,
            )
        else:
            holes = np.arange(n_holes)

        hole_selection[tool] = holes

        if frac_times < 1:

            cut0, cut1 = cuts_[(tool, entry_material_[tool])]
            time_range = np.arange(cut0, cut1)
            n_keep = max(1, int(np.ceil(frac_times * len(time_range))))
            time_selection[tool] = (time_range, n_keep)
            N += len(holes) * n_keep

        else:

            time_selection[tool] = None
            N += len(holes) * n_times

    

    X = np.empty((N, K), dtype=np.float32)
    y = np.empty(N, dtype=np.int8)

    tool_idx = np.empty(N, dtype=np.int16)
    hole_idx = np.empty(N, dtype=np.int32)
    time_idx = np.empty(N, dtype=np.int32)

    
    pos = 0
    hole_counter = 0

    for tool, ft_data in features.items():

        holes = hole_selection[tool]
        time_info = time_selection[tool]

        label = 0 if entry_material_[tool] == "a" else 1

        for hole in holes:
            signal = ft_data[hole]

            if time_info is None:
                t_idx = np.arange(signal.shape[1])

            else:
                time_range, n_keep = time_info
                t_idx = rng.choice(
                    time_range,
                    size=n_keep,
                    replace=False,
                )

                t_idx.sort()

            signal = signal[:, t_idx].T
            n = signal.shape[0]
            end = pos + n

            X[pos:end] = signal
            y[pos:end] = label
            tool_idx[pos:end] = tool
            hole_idx[pos:end] = hole_counter
            time_idx[pos:end] = t_idx
            pos = end
            hole_counter += 1

    return X, y, tool_idx, hole_idx, time_idx



#%%

# ==== Lasso Feature Selection for non-linear model ====

import numpy as np
import pandas as pd

from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegressionCV


def lasso_selection(
    X,
    y,
    feature_names,
    degree=2,
    interaction_only=False,
    cv=5,
    random_state=123,
):
    """
    LASSO logistic regression with automatic lambda selection by cross-validation.
    """

    poly = PolynomialFeatures(
        degree=degree,
        interaction_only=interaction_only,
        include_bias=False,
    )

    X_poly = poly.fit_transform(X)
    poly_names = poly.get_feature_names_out(feature_names)

    scaler = StandardScaler()
    X_poly = scaler.fit_transform(X_poly)

    clf = LogisticRegressionCV(
        penalty="l1",
        solver="saga",
        scoring="neg_log_loss",
        Cs=np.logspace(-4, 4, 40),
        cv=cv,
        max_iter=10000,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )

    clf.fit(X_poly, y)

    coef = clf.coef_.ravel()

    results = pd.DataFrame({
        "feature": poly_names,
        "coefficient": coef,
    })

    results["abs_coef"] = np.abs(results["coefficient"])
    results["selected"] = results["coefficient"] != 0
    results = results.sort_values(
        "abs_coef",
        ascending=False,
        ignore_index=True,
    )

    selected = results.loc[
        results.selected,
        "feature"
    ].tolist()

    return {
        "model": clf,
        "poly": poly,
        "scaler": scaler,
        "results": results,
        "selected_features": selected,
        "C": clf.C_[0],
        "lambda": 1 / clf.C_[0],
    }