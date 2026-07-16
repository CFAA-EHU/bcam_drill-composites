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
tool = 5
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
tool = 5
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


#X_int = np.column_stack([
#        X[:, 0],
#        X[:, 0]**2,
#        X[:, 1],
#        X[:, 1]**2,
#        X[:, 2],
#        X[:, 3],
#        X[:, 4],
#        X[:, 0] * X[:, 4],
#        X[:, 1] * X[:, 3],
#        X[:, 1] * X[:, 2], 
#])

sc = StandardScaler()
X_ = sc.fit_transform(X)

data = {
    'N': X.shape[0],
    'K': X_[:,:4].shape[1],
    #'K': X_int.shape[1],
    'X': X_[:,:4],
    #'X': X_,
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
    draws=100,
    jacobian=True,
)


#%%

def build_features(X):

    return np.column_stack([
        X[:, 0],
        X[:, 0]**2,
        X[:, 1],
        X[:, 1]**2,
        X[:, 2],
        X[:, 3],
        X[:, 4],
        X[:, 0] * X[:, 4],
        X[:, 1] * X[:, 3],
        X[:, 1] * X[:, 2],
    ])


# === Plot test of model ===
draws = fit_model.draws_xr().drop_vars('trans')
beta = draws['beta'].to_numpy()
bias = draws['bias'].to_numpy()
del draws

sigmoid = scipy.special.expit

test_tool = np.setdiff1d(tools, tools_train)[0]

fig, axs = plt.subplots(
    ncols=2,
    nrows=2,
    figsize=(10, 8)
)

material = entry_material[test_tool]

# =====================================================
# Stable zone
# =====================================================

X_test = build_features(
    X_tools[test_tool][:, :5]
)

X_test = sc.transform(X_test)

X_proj = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1
)

axs[0, 0].set_title(f'Stable zone - {material}')
axs[0, 0].hist(
    X_proj,
    bins=40,
    label=material
)

axs[0, 0].set_yscale('log')
axs[0, 0].legend()
axs[0, 0].set_xlabel('Probability of CPRF')

# =====================================================
# Transition
# =====================================================

fdata = features_tools[test_tool]

fc = (
    np.diff(
        fdata[:, 0, :],
        axis=-1
    ) / dt
) ** 2

delta = 1e5

id_change = np.argmax(
    fc > delta,
    axis=-1
)

delay = 1000

idx = id_change[:, None, None] + delay

X_test = np.take_along_axis(
    fdata[:, :5, :],
    idx,
    axis=-1
).squeeze(-1)

X_test = build_features(X_test)

X_test = sc.transform(X_test)

y_pred = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1
)

axs[1, 0].set_title(
    f'{delay*dt*1000:.0f} ms into transition - {material}'
)

axs[1, 0].hist(
    y_pred,
    bins=40
)

axs[1, 0].set_xlabel(
    'Probability of CPRF'
)

# =====================================================
# Probability in time
# =====================================================

hole = 83
hole_data = features_tools[test_tool][hole]

nt = hole_data.shape[1]

X_time = hole_data[:5, :].T
X_time = build_features(X_time)
X_time = sc.transform(X_time)

y_pred = np.mean(
    sigmoid(
        X_time @ beta.T +
        bias[None, :]
    ),
    axis=1
)

axt = axs[0, 1].twinx()

axs[0, 1].set_title(
    f'Probability in time: hole {hole}'
)

axs[0, 1].plot(
    np.arange(nt) * dt,
    y_pred
)

axt.plot(
    np.arange(nt) * dt,
    hole_data[0],
    color='k',
    alpha=0.5
)

axs[0, 1].set_ylabel(
    'Probability of CPRF'
)

axs[0, 1].set_xlabel(
    'Time (s)'
)

axt.set_yticks([])

# =====================================================
# Zoom
# =====================================================

axt = axs[1, 1].twinx()

axs[1, 1].set_title(
    f'Zoom to transition: hole {hole}'
)

axs[1, 1].plot(
    np.arange(nt) * dt,
    y_pred
)

axt.plot(
    np.arange(nt) * dt,
    hole_data[0],
    color='k',
    alpha=0.5
)

axs[1, 1].axvline(
    id_change[hole] * dt,
    color='r',
    linestyle='--',
    label='Transition'
)

axs[1, 1].axvline(
    (id_change[hole] + delay) * dt,
    color='m',
    linestyle='--',
    label='Detection'
)

axs[1, 1].set_xlim(
    1.35,
    1.75
)

axs[1, 1].set_xlabel(
    'Time (s)'
)

axs[1, 1].set_ylabel(
    'Probability of CPRF'
)

axt.set_yticks([])

fig.subplots_adjust(
    wspace=0.2,
    hspace=0.3
)

plt.show()

    # %%
# === Plot posterior mode (training set) ===
beta = mode_fit.stan_variable('beta')
bias = mode_fit.stan_variable('bias')

X_proj = beta@X[:,:4].T + bias
#X_proj = beta@X_int.T + bias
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
X_test = sc.fit_transform(X_tools[test_tool][:,:4])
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
delta = 1e5 # Threshold 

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
hole = 10
fdata = features_tools[test_tool][hole]
nf, nt = fdata[:4, :].shape
fdata = sc.fit_transform(fdata[:4,:].T)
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
axs[1, 1].axvline((id_change[hole]+delay)*dt, color='m', linestyle='--')
axt.set_yticks([])

# Increase space between subplots
fig.subplots_adjust(wspace=0.2, hspace=0.3)

fname = os.path.join(DIR, f'Test_model.png')
# fig.savefig(
#     fname, dpi=300, bbox_inches='tight', format='png',
# )
plt.show()


#%%
#%%
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.cross_decomposition import PLSRegression

scaler = StandardScaler()

def vip(pls):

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

# Create interaction features


poly = PolynomialFeatures(
    degree=2,
    interaction_only=False,
    include_bias=False
)

X_int_tools = {}

for tool in X_tools:

    X_int_tools[tool] = poly.fit_transform(
        X_tools[tool]
    )


feature_names = poly.get_feature_names_out(
    [f"feat_{i}" for i in range(X_tools[tool].shape[1])]
)

X_full = np.vstack(
    [X_int_tools[t] for t in X_int_tools]
)

y_full = np.hstack(
    [y_tools[t] for t in y_tools]
)

Y_full = pd.get_dummies(
    y_full,
    drop_first=False
).astype(int)

scaler = StandardScaler()

X_full = scaler.fit_transform(X_full)

n_comp = 3

pls = PLSRegression(
    n_components=n_comp
)

pls.fit(X_full, Y_full)

vip_full = vip(pls)

# Stratified Boostrap for VIP scores
rng = np.random.default_rng(123)

B = 200

n_features = len(feature_names)

vip_boot = np.zeros(
    (B, n_features)
)

unique_tools = list(X_int_tools.keys())

for b in range(B):

    Xb = []
    yb = []

    for tool in unique_tools:

        Xt = X_int_tools[tool]
        yt = y_tools[tool]

        idx = rng.choice(
            len(yt),
            size=len(yt),
            replace=True
        )

        Xb.append(Xt[idx])
        yb.append(yt[idx])

    Xb = np.vstack(Xb)
    yb = np.hstack(yb)

    Yb = pd.get_dummies(
        yb,
        drop_first=False
    ).astype(int)

    scaler = StandardScaler()

    Xb = scaler.fit_transform(Xb)

    pls = PLSRegression(
        n_components=n_comp
    )

    pls.fit(Xb, Yb)

    vip_boot[b] = vip(pls)

# Estimate IC for VIP scores

vip_mean = vip_boot.mean(axis=0)

ci_low = np.percentile(
    vip_boot,
    2.5,
    axis=0
)

ci_high = np.percentile(
    vip_boot,
    97.5,
    axis=0
)


order = np.argsort(vip_mean)[::-1]

vip_mean = vip_mean[order]
ci_low = ci_low[order]
ci_high = ci_high[order]

feature_names = np.array(
    feature_names
)[order]
#%%

# Plot Boostrap IC for VIP scores

plt.figure(figsize=(12,6))

plt.errorbar(
    np.arange(len(feature_names)),
    vip_mean,
    yerr=[
        vip_mean - ci_low,
        ci_high - vip_mean
    ],
    fmt='o',
    capsize=4,
)

plt.axhline(
    1,
    color='red',
    linestyle='--',
    label='VIP = 1'
)

plt.xticks(
    np.arange(len(feature_names)),
    feature_names,
    rotation=90
)

plt.ylabel("VIP")
plt.xlabel("Variable")
plt.title(
    "VIP scores with 95% stratified bootstrap intervals"
)
plt.legend()
plt.tight_layout()
plt.show()

# %%
