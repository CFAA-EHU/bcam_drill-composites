#%%
# ==== Import packages ====
import os
import sys
from pathlib import Path


import numpy as np
import pandas as pd


import cmdstanpy
import helper
import scipy
import matplotlib


from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression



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

# %%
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
# ==== Data for training ====
tools_train = [2, 3, 4, 5]

X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
feat_names = ['X0', 'X1', 'X2', 'X3', 'X4', 'X5']
groups = np.hstack([[tool]*len(X_tools[tool]) for tool in tools_train])

lasso_ = lasso_selection(
    X= X,
    y = y,
    feature_names= feat_names,
    degree= 2,
    interaction_only= True,
    cv= 5,
    random_state= 123
)


# %%
# ==== Results ====
tools_train = [2, 3, 4, 5]
X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
groups = np.hstack([[tool]*len(X_tools[tool]) for tool in tools_train])

poly = PolynomialFeatures(
    degree= 2,
    interaction_only=False,
    include_bias= False
) 

X_poly = poly.fit_transform(X)
names_ = poly.get_feature_names_out(feat_names)

#%%
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
cum_explained = np.cumsum(explained)

plt.figure(figsize=(6,4))
plt.plot(
    np.arange(1, len(explained)+1),
    cum_explained,
    marker="o"
)
plt.xlabel("Principal component")
plt.ylabel("Cumulative explained variance")
plt.grid(True)
plt.show()

# 3 componentes has 90% variability of X

#%%

model_params = {
'n_components': 3,
'scale': True
}

pls_scaler, pls_models = helper.train_bootstrap_models(
    model_class=PLSRegression,
    model_params=model_params,
    X=X_poly,
    y=y,
    groups=groups,
    B=200
)


# %%
# Calcular VIP de cada modelo bootstrap
vip_matrix = np.vstack([
    helper.pls_vip(model)
    for model in pls_models
])

# Estadísticas bootstrap
vip_mean = np.mean(vip_matrix, axis=0)
vip_std = np.std(vip_matrix, axis=0)

vip_ci_low = np.percentile(vip_matrix, 2.5, axis=0)
vip_ci_high = np.percentile(vip_matrix, 97.5, axis=0)

# Frecuencia de selección (VIP > 1)
vip_freq = np.mean(vip_matrix > 1.0, axis=0)

# Resumen
vip_results = {
    "vip_matrix": vip_matrix,
    "mean": vip_mean,
    "std": vip_std,
    "ci_low": vip_ci_low,
    "ci_high": vip_ci_high,
    "frequency": vip_freq,
}

# %%
from sklearn.linear_model import LogisticRegression

lasso_params = {
    "penalty": "l1",
    "solver": "saga",
    "C": 100,              # probar 100, 10, 1...
    "max_iter": 5000,
    "tol": 1e-4,
    "random_state": 123
}

lasso_models, lasso_scaler = helper.train_bootstrap_models(
    X=X_poly,
    y=y,
    groups=groups,
    model_class=LogisticRegression,
    model_params=lasso_params,
    B=200,
)
# %%

lasso_mod = lasso_scaler
lasso_sc = lasso_models


coef_matrix = np.vstack([
    model.coef_.ravel()
    for model in lasso_mod
])



selection_freq = np.mean(coef_matrix != 0, axis=0)

coef_mean = coef_matrix.mean(axis=0)
coef_low = np.percentile(coef_matrix, 2.5, axis=0)
coef_high = np.percentile(coef_matrix, 97.5, axis=0)


h = coef_low * coef_high
# %%
