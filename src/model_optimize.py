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

# Variables originales
X0 = X[:, 0]
X1 = X[:, 1]
X2 = X[:, 2]
X3 = X[:, 3]
X5 = X[:, 5]

# Design matrix - features selected by VIP score
X_ = np.column_stack([
    X0,
    X1,
    X2,
    X3,
    X5])

# %%
# ==== Model Optimizing =====

# ==== Logistic Regression ====
opt_lr = helper.optimize_classifier(
    model_name= 'lr',
    X = X_,
    y = y,
    scoring = 'neg_log_loss',
    n_iter= 100,
    splits= 10,
    n_jobs=-1
)

# ==== Random Forest ====
opt_rf = helper.optimize_classifier(
    model_name= 'rf',
    X = X_,
    y = y,
    scoring = 'neg_log_loss',
    splits = 10,
    n_iter= 100,
    n_jobs=-1  
)

# ==== XGB ====
opt_xgb = helper.optimize_classifier(
    model_name = 'xgb',
    X = X_,
    y = y,
    scoring = 'neg_log_loss',
    splits = 10,
    n_iter = 100,
    n_jobs = -1
)


# ==== SVC Linear ====
opt_svcl = helper.optimize_classifier(
    model_name = 'svc_linear',
    X = X_,
    y = y,
    scoring = 'neg_log_loss',
    splits = 10,
    n_iter = 100,
    n_jobs = -1
)

# ==== SVC Radial =====
opt_svcr = helper.optimize_classifier(
    model_name = 'svc_rbf',
    X = X_,
    y = y,
    scoring = 'roc_auc',
    splits = 10,
    n_iter = 50,
    n_jobs = -1
)
