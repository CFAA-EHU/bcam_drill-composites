# %%
# ==== Import packages ====
import os
import sys
from pathlib import Path

import numpy as np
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

DIR = os.path.join('images', '2026-06-23_Report')
os.makedirs(DIR, exist_ok=True)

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

# %%
# === Plot in time =====
fig, axs = plt.subplots(ncols=2, figsize=(9, 3.5))

holes = np.arange(0, 152, 50)
for ax, tool in zip(axs, [2, 4]):
    ax.set_title(f'Tool {tool}')
    ax.plot(
        np.arange(data_tools[tool].shape[1])*dt,
        data_tools[tool][holes].T,
        label=holes)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Fz')
    ax.legend(loc='upper right', title='Hole')

axs[0].set_xlim(1.5, 6.)
axs[1].set_xlim(.5, 5)

fname = os.path.join(DIR, f'Fz_Time.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )
plt.show()

# %%
# ==== Plot in frequency ====
tool = 4
holes = np.arange(0, 152, 50)
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(10, 5))
fig.suptitle(f'Tool {tool}')

ni, nf = helper.cuts_[(tool, 'a')]
axs[0].set_title('Aluminum')
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][holes, ni:nf], axis=1)).T,
    label=holes,
)

axs[1].set_title('CPRF')
ni, nf = helper.cuts_[(tool, 'c')]
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][holes, ni:nf], axis=1)).T,
    label=holes,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].legend()
axs[1].legend()
axs[1].set_xlim(0, 0.8)
axs[0].set_ylim(0, 125e3)

fname = os.path.join(DIR, f'Fz_Frequency.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )
plt.show()

# %%
# === Plot features in time ===
tool = 4
h = 1
labels = [
    '0.04 kHz', '0.15- kHz', '0.15+ kHz', '0.3 kHz', '0.6 kHz'
]

fig, axs = plt.subplots(
    ncols=3, sharex=True, figsize=(12, 3))

nt = features_tools[tool].shape[2]
for i, ax in enumerate(axs):
    label = labels[i]
    axst = ax.twinx()
    ax.set_title('Peak ' + label)
    ax.plot(
        np.arange(nt)*dt,
        features_tools[tool][h, i+1], label=label, color='r')
    axst.plot(
        np.arange(nt)*dt,
        features_tools[tool][h, 0], label='low-pass', color='b')
    ax.set_ylabel(label, color='r')
    ax.set_xlabel('Time (s)')
    if i == 2:
        axst.set_ylabel('low-pass', color='b')
    else:
        axst.set_yticks([])
axs[0].set_xlim(1.5, 6.)
# Increase horizontal space between subplots
fig.subplots_adjust(wspace=0.3)

fname = os.path.join(DIR, f'Features_time_low.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )

fig, axs = plt.subplots(
    ncols=2, sharex=True, figsize=(8, 3))

for i, ax in enumerate(axs):
    label = labels[3+i]
    axst = ax.twinx()
    ax.set_title('Peak ' + label)
    ax.plot(
        np.arange(nt)*dt,
        features_tools[tool][h, i+4], label=label, color='r')
    axst.plot(
        np.arange(nt)*dt,
        features_tools[tool][h, 0], label='low-pass', color='b')
    ax.set_ylabel(label, color='r')
    ax.set_xlabel('Time (s)')
    if i == 1:
        axst.set_ylabel('low-pass', color='b')
    else:
        axst.set_yticks([])
axs[0].set_xlim(1.5, 6.)
fig.subplots_adjust(wspace=0.3)

fname = os.path.join(DIR, f'Features_time_high.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )
plt.show()

# %%
# === Fit model: logistic regression ===
tools_train = [2, 3, 5]

X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
sc = StandardScaler()
X = sc.fit_transform(X[:,:4])

data = {
    'N': X.shape[0],
    'K': X.shape[1],
    'X': X,
    'y': y,
}

fmodel = os.path.join('src', 'logit.stan')
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

mode_fit = stan_model.optimize(
    data=data,
    jacobian=True,
)
fit_model = stan_model.laplace_sample(
    data=data,
    mode=mode_fit,
    draws=500,
    jacobian=True,
)

# %%
# === Plot posterior mode (training set) ===
beta = mode_fit.stan_variable('beta')
bias = mode_fit.stan_variable('bias')

X_proj = beta@X.T + bias
sigmoid = scipy.special.expit
fig, axs = plt.subplots(ncols=1)

# Plot histogram of projections for each class
axs.hist(X_proj[y == 0], bins=40, label='Aluminium')
axs.hist(X_proj[y == 1], bins=40, label='CPRF')
axs.legend()
axs.set_xlabel('Projection onto SVM coefficients')

print('Coefficients:', beta/np.linalg.norm(beta))

fname = os.path.join(DIR, f'Training_mode.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )
plt.show()

# %%
# === Plot test of model ===
draws = fit_model.draws_xr().drop_vars('trans')
beta = draws['beta'].to_numpy()
bias = draws['bias'].to_numpy()
del draws

test_tool = np.setdiff1d(tools, tools_train)[0]
fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(10, 8))

# Plot probability at stable zone
# -------------------------------
X_test = sc.transform(X_tools[test_tool][:, :4])
sigmoid = scipy.special.expit
X_proj = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1,
)

material = entry_material[test_tool]

axs[0, 0].set_title('Stable zone - ' + material)
# Plot histogram of projections for each class
axs[0, 0].hist(X_proj, bins=40, label=material)
# Plot y-axis in log scale
axs[0, 0].set_yscale('log')
axs[0, 0].legend()
axs[0, 0].set_xlabel('Probability of CPRF')


# Plot probability at transition
# ------------------------------
fdata = features_tools[test_tool]
fc = (np.diff(fdata[:, 0, :], n=1, axis=-1)/dt)**2
delta = 1e5

# Find first index where fc > delta
id_change = np.argmax(fc > delta, axis=-1)
delay = 1000
X_test = np.take_along_axis(fdata[:,:4,:], id_change[:, None, None] + delay, axis=-1)[..., 0]
X_test = sc.transform(X_test)
y_pred = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1
)

axs[1, 0].set_title('100 ms into the transition - ' + material)
axs[1, 0].hist(y_pred, bins=40)
axs[1, 0].set_xlabel('Probability of CPRF')


# Plot probability in time
# ------------------------
hole = 83
fdata = features_tools[test_tool][hole]
nf, nt = fdata[:4, :].shape
fdata = sc.transform(fdata[:4, :].T)
y_pred = np.mean(
    sigmoid(fdata @ beta.T + bias[None, :]),
    axis=1
)
axt = axs[0, 1].twinx()

axs[0, 1].set_title(f'Probability in time: hole {hole}')
axs[0, 1].plot(
    np.arange(nt)*dt,
    y_pred,
)
axt.plot(
    np.arange(nt)*dt,
    features_tools[test_tool][hole, 0],
    color='k',
    alpha=0.5,
)
axs[0, 1].set_ylabel('Probability of CPRF')
axs[0, 1].set_xlabel('Time (s)')
axt.set_yticks([])

# Zoom in on transition
# ---------------------
axt = axs[1, 1].twinx()

axs[1, 1].set_title(f'Zoom to transition: hole {hole}')
axs[1, 1].plot(
    np.arange(nt)*dt,
    y_pred,
)
axt.plot(
    np.arange(nt)*dt,
    features_tools[test_tool][hole, 0],
    color='k',
    alpha=0.5,
)
axs[1, 1].set_xlabel('Time (s)')
axs[1, 1].set_ylabel('Probability of CPRF')
axs[1, 1].set_xlim(1.35, 1.75)
# Draw vertical lines at transition and detection
axs[1, 1].axvline(id_change[hole]*dt, color='r', linestyle='--')
axs[1, 1].axvline((id_change[hole]+1000)*dt, color='m', linestyle='--')
axt.set_yticks([])

# Increase space between subplots
fig.subplots_adjust(wspace=0.2, hspace=0.3)

fname = os.path.join(DIR, f'Test_model.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )
plt.show()

# %%
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

# PLS Exploration

X = np.vstack(list(X_tools.values()))
y = np.hstack(list(y_tools.values())).astype(float)
y2 = pd.get_dummies(y, drop_first=False)
y2 = y2.astype(int)


scaler = StandardScaler()
X_scal = scaler.fit_transform(X)
pls = PLSRegression(n_components=6)
pls.fit(X_scal, y2)

# Scores y loadings
T = pls.x_scores_[:, :2]      # Scores
P = pls.x_loadings_[:, :2]    # loadings X
Q = pls.y_loadings_[:, :2]    # loadings Y

# Scaling
scale_factor = np.max(np.abs(T)) / np.max(np.abs(P))
P_scaled = P * scale_factor
Q_scaled = Q * scale_factor

fig, ax = plt.subplots(figsize=(10, 8))


# Classes
for cls in np.unique(y):
    mask = (y == cls)
    ax.scatter(
        T[mask, 0], T[mask, 1],
        alpha=0.1, s=30,
        label=f"material={cls}"
    )

x_vars_ = ['feat_0', 'feat_1', 'feat_2', 'feat_3', 'feat_4', 'feat_5']

# X variables
for i,var in enumerate(x_vars_):
    ax.arrow(
        0, 0,
        P_scaled[i, 0], P_scaled[i, 1],
        color="red",
        alpha=0.8,
        head_width=0.08,
        length_includes_head=True
    )
    ax.text(
        P_scaled[i, 0] * 1.08,
        P_scaled[i, 1] * 1.08,
        var,
        color="red",
        fontsize=10
    )

# Y variables 
y_labels = ['Aluminum', 'CPRF']   

for j, lab in enumerate(y_labels):
    ax.arrow(
        0, 0,
        Q_scaled[j, 0], Q_scaled[j, 1],
        color="blue",
        alpha=0.9,
        linewidth=2,
        head_width=0.10,
        length_includes_head=True
    )
    ax.text(
        Q_scaled[j, 0] * 1.08,
        Q_scaled[j, 1] * 1.08,
        str(lab),
        color="blue",
        fontsize=12
    )


ax.axhline(0, color="black", linewidth=0.6)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_xlabel("Component 1")
ax.set_ylabel("Component 2")
ax.set_title("PLS Biplot")
ax.grid(alpha=0.3)

fig.subplots_adjust(wspace=0.2, hspace=0.3)

#fname = os.path.join(DIR, f'PLS_Exploration.png')
#fig.savefig(
#    fname, dpi=300, bbox_inches='tight', format='png',
#)
plt.show()

#%%

# VIP
# Variable Importance in Projection (VIP) Score Calculation
def vip(pls):
    T = pls.x_scores_
    W = pls.x_weights_
    Q = pls.y_loadings_

    p, A = W.shape

    SSY = np.sum(T**2, axis=0) * np.sum(Q**2, axis=0)

    vip_scores = np.zeros(p)

    for j in range(p):
        weight = np.array([
            (W[j, a] / np.linalg.norm(W[:, a]))**2
            for a in range(A)
        ])

        vip_scores[j] = np.sqrt(
            p * np.sum(SSY * weight) / np.sum(SSY)
        )

    return vip_scores


vip_scores = vip(pls)



#%%
# Train 100 models

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression


N_ITER = 100
TEST_SIZE = 0.2

results = []

X = np.vstack(list(X_tools.values()))
y = np.hstack(list(y_tools.values())).astype(float)

# Loop for train models and get metrics
for i in range(N_ITER):
    rng = np.random.default_rng(seed = i)
    idx_ = rng.choice(X.shape[0], size = 10000, replace = False)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X[idx_], y[idx_],
        test_size=TEST_SIZE,
        random_state=i
    )

    scaler = StandardScaler()

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    
    # Models
    models = {}

    # Gradient Boosting 
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=i
    )
    gb.fit(X_train_s, y_train)
    models["GB"] = gb.predict_proba(X_test_s)[:, 1]

    # Random Forest 
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=i
    )
    rf.fit(X_train_s, y_train)
    models["RF"] = rf.predict_proba(X_test_s)[:, 1]

    # SVM lineal 
    svm = SVC(
        kernel="linear",
        probability=True,
        random_state=i
    )
    svm.fit(X_train_s, y_train)
    models["SVM"] = svm.predict_proba(X_test_s)[:, 1]

    # LDA 
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train_s, y_train)
    models["LDA"] = lda.predict_proba(X_test_s)[:, 1]

    # PLS-DA 
    pls = PLSRegression(n_components=6)
    pls.fit(X_train_s, y_train)
    y_prob_pls = pls.predict(X_test_s).ravel()

    models["PLS"] = y_prob_pls

    # Logistic Regression
    logreg = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=i
    )
    logreg.fit(X_train_s, y_train)
    models["LOGREG"] = logreg.predict_proba(X_test_s)[:, 1]

    # Metrics
    for name, y_prob in models.items():

        y_pred = (y_prob > 0.5).astype(int)

        results.append({
            "iter": i,
            "model": name,
            "auc": roc_auc_score(y_test, y_prob, average= 'weighted'),
            "acc": accuracy_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred)
        })

#%%
# Generate data frame for ploting 
import pandas as pd
from statsmodels.stats.multicomp import pairwise_tukeyhsd

df_metrics = pd.DataFrame(results, columns=["iter","model","auc","acc","f1", "recall"])

tukey = pairwise_tukeyhsd(
    endog=df_metrics["f1"],      
    groups=df_metrics["model"],   
    alpha=0.05
)


tukey.plot_simultaneous(figsize=(10,8), xlabel= 'F1-Score')
#fname = os.path.join(DIR, f'Tukey_Comparison.png')
#plt.savefig(fname, dpi=300, bbox_inches="tight")
#plt.close()


