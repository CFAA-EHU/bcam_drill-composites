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

from sklearn.ensemble import RandomForestClassifier 
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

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
tools_train = [4, 3, 5]

X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])

# groups for balancing
groups = np.hstack([[tool]*len(X_tools[tool]) for tool in tools_train])


#%%

# ==== Model parameters =====
lr_params = {
'fit_intercept': True,
'solver': 'lbfgs',
'random_state': 123,
'C': 1
}

rf_params = {
    'n_estimators': 100,        # número de árboles por modelo
    'max_depth': None,          # sin límite de profundidad
    'min_samples_leaf': 5,      # regularización en hojas
    'bootstrap': True,          # aunque el bootstrap externo ya está, esto añade diversidad interna
    'random_state': 123,        # la función lo cambiará por réplica
    'n_jobs': -1                # paralelizar construcción de árboles
}

xgb_params = {
    'n_estimators': 300,
    'learning_rate': 0.05,
    'max_depth': 3,
    'min_child_weight': 10,
    'gamma': 1.0,
    'subsample': 1.0,          
    'colsample_bytree': 1.0,   
    'reg_alpha': 0.0,
    'reg_lambda': 1.0,
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'random_state': 123,
    'n_jobs': -1
}

svc_params = {
    'estimator': SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=123      # se mantendrá fijo, pero es aceptable
    ),
    'method': 'sigmoid',     # calibración Platt (rápida)
    'ensemble': False,       # exactamente como pide el FutureWarning
    'cv': 5                  # pliegues internos para calibrar; si tus muestras bootstrap son pequeñas, reduce este número o usa 'prefit' con cuidado
}


#%%
# ==== Train 200 lr_models ====
lr_scaler, lr_models = helper.train_bootstrap_models(
    model_class= LogisticRegression,
    model_params= lr_params,
    X = X[:,:4],
    y =y,
    groups= groups,
    B = 200
)

# ==== Train 200 rf_models ====
rf_scaler, rf_models = helper.train_bootstrap_models(
    model_class = RandomForestClassifier,
    model_params= rf_params,
    X = X[:, :4],
    y= y,
    groups= groups,
    B = 200
)

# ===== Train 200 gb_models =====
xgb_scaler, xgb_models = helper.train_bootstrap_models(
    model_class= XGBClassifier,
    model_params= xgb_params,
    X = X[:, :4],
    y = y,
    groups= groups,
    B = 200    
)

# ==== Train 200 Linear SVC_Models ====
svc_scaler, svc_models = helper.train_bootstrap_models(
    model_class= CalibratedClassifierCV,
    model_params= svc_params,
    X= X[:, :4],
    y = y,
    groups= groups,
    B = 200
)

# %%

# ==== Get predictions and reporting ====

# Input data
test_tool = np.setdiff1d(tools, tools_train)[0]
material =  entry_material[test_tool]

fdata = features_tools[test_tool]
delta = 1e5

dt = dt
figsize = (10, 8)
X_stable = X_tools[test_tool][:, :4]

# Test holes
holes = [1, 32, 83, 120, 151]

#%%
# ==== Logistic Regression ====

prob_data_lr = helper.report_data(
    models = lr_models,
    scaler = lr_scaler,
    features_tool= features_tools[test_tool][:,:4,:],
    X_stable= X_stable,
    dt = dt,
    delta= delta,
    list_delays= [10, 100, 500, 1000, 1500, 2000],
    subsample_factor= 1,
    holes= holes
)

#%%
# ==== Logistic Regression Report ====

helper.plot_model_report(
    precalc= prob_data_lr,
    hole = 151,  # use idxs
    delay = 2000,
    material= material,
    model_name= 'Logistic Regression',
    figsize= (10, 8)
)


#%%
# ==== Random Forest =====
prob_data_rf = helper.report_data(
    models= rf_models,
    scaler= rf_scaler,
    features_tool= features_tools[test_tool][:,:4,:],
    X_stable= X_stable,
    dt = dt,
    delta= delta,
    list_delays= [10, 100, 500, 1000, 1500, 2000],
    subsample_factor= 1,
    holes= holes
)


# %%
# ==== Report for Random Forest ====
helper.plot_model_report(
    precalc= prob_data_rf,
    hole = 32,  # use idxs
    delay = 1500,
    material= material,
    model_name= 'Random Forest',
    figsize= (10, 8)
)
# %%
# ==== XGradient Boosting =====
prob_data_xgb = helper.report_data(
    models= xgb_models,
    scaler= xgb_scaler,
    features_tool= features_tools[test_tool][:,:4,:],
    X_stable= X_stable,
    dt = dt,
    delta= delta,
    list_delays= [10, 100, 500, 1000, 1500, 2000],
    subsample_factor= 1,
    holes= holes
)

# %%
# ==== Report for Gradient Boosting ====
helper.plot_model_report(
    precalc= prob_data_xgb,
    hole = 151,  
    delay = 2000,
    material= material,
    model_name= 'XGradient Boosting',
    figsize= (10, 8)
)

# %%
# ==== SVC =====
prob_data_svc = helper.report_data(
    models= svc_models,
    scaler= svc_scaler,
    features_tool= features_tools[test_tool][:,:4,:],
    X_stable= X_stable,
    dt = dt,
    delta= delta,
    list_delays= [10, 100, 500, 1000, 1500, 2000],
    subsample_factor= 1,
    holes= holes
)


# %%
# ==== Report for SVC ====
helper.plot_model_report(
    precalc= prob_data_svc,
    hole = 151,   
    delay = 1500,
    material= material,
    model_name= 'Support Vector Machines',
    figsize= (10, 8)
)

# %%

# Detection time

lr_times = helper.detection_report(
    precalc= prob_data_lr,
    hole = 151,
    thresholds= [0.65, 0.75, 0.85, 0.95, 0.99 ],
    m = 1000,
    ci = 99
)

rf_times = helper.detection_report(
    precalc= prob_data_rf,
    hole = 151,
    thresholds= [0.65, 0.75, 0.85, 0.95, 0.99 ],
    m = 1000,
    ci = 99 
)

xgb_times = helper.detection_report(
    precalc= prob_data_xgb,
    hole = 151,
    thresholds= [0.65, 0.75, 0.85, 0.95, 0.99 ],
    m = 1000,
    ci = 99 
)

svc_times = helper.detection_report(
    precalc= prob_data_svc,
    hole = 151,
    thresholds= [0.65, 0.75, 0.85, 0.95, 0.99 ],
    m = 1000,
    ci = 99 
)

