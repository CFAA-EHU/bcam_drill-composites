# Data exploration for a single drilled column
# %%
# ==== Import packages ====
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
    import os
    if os.environ.get('CMDSTAN'):
        return

    cmdstan_candidate = Path(sys.executable).resolve().parent / 'cmdstan'
    if cmdstan_candidate.exists():
        cmdstanpy.set_cmdstan_path(str(cmdstan_candidate))


_configure_cmdstan_from_env()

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
# %%
threshold = 1.
T = 50 # ms

X_tools, y_tools = {}, {}
for tool, features in features_tools.items():
    cut = np.diff(features[:, 0, :], n=1, axis=-1)**2/dt
    cut = np.argmax(cut > threshold, axis=-1)

    n_holes = features.shape[0]
    n_features = features.shape[1]
    n_samples = int(T/(1000*dt))
    sample_idx = cut[:, None] + np.arange(n_samples)[None, :]
    sample_idx = np.broadcast_to(sample_idx[:, None, :], (n_holes, n_features, n_samples))
    x = np.take_along_axis(features, sample_idx, axis=-1)

    # Reshape x to (n_samples, n_features)
    # (holes, features, time) -> (holes, time, features)
    x = np.transpose(x, (0, 2, 1))
    x = x.reshape(-1, n_features)

    if entry_material[tool] == 'a':
        y = np.zeros(x.shape[0], dtype=int)
    else:
        y = np.ones(x.shape[0], dtype=int)

    X_tools[tool] = x
    y_tools[tool] = y

# %%
# === Fit model: logistic regression ===
tools_train = [3, 4, 5]

X = np.vstack([X_tools[tool] for tool in tools_train])
y = np.hstack([y_tools[tool] for tool in tools_train])
sc = StandardScaler()
X = sc.fit_transform(X)

data = {
    'N': X.shape[0],
    'K': X.shape[1],
    'X': X,
    'y': y,
}

fmodel = Path('src/logit.stan')
stan_model = cmdstanpy.CmdStanModel(stan_file=fmodel)

#mode_fit = stan_model.optimize(
#    data=data,
#    jacobian=True,
#)
fit_model = stan_model.sample(
    data=data,
    chains = 2,
    iter_warmup = 500,
    iter_sampling = 1000,
    #mode=mode_fit,
    #draws=500,
    #jacobian=True,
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
axs.hist(X_proj[y == 1], bins=40, label='CPRF', alpha=0.5)
axs.legend()
axs.set_xlabel('Projection onto SVM coefficients')

print('Coefficients:', beta/np.linalg.norm(beta))

plt.show()

# %%
# === Plot test of model ===
draws = fit_model.draws_xr().drop_vars('trans')
beta = draws['beta'].to_numpy()
bias = draws['bias'].to_numpy()
del draws

test_tool = np.setdiff1d(tools, tools_train)[0]
fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(10, 8))

# Plot probability at transition
# -------------------------------
X_test = sc.transform(X_tools[test_tool])
sigmoid = scipy.special.expit
X_proj = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1,
)

material = entry_material[test_tool]

axs[0, 0].set_title('Transition - ' + material)
# Plot histogram of projections for each class
axs[0, 0].hist(X_proj, bins=40, label=material)
# Plot y-axis in log scale
# axs[0, 0].set_yscale('log')
axs[0, 0].legend()
axs[0, 0].set_xlabel('Probability of CPRF')


# Plot probability at transition
# ------------------------------
fdata = features_tools[test_tool]
fc = (np.diff(fdata[:, 0, :], n=1, axis=-1))**2/dt

# Find first index where fc > delta
id_change = np.argmax(fc > threshold, axis=-1)
delay = int(10/(1000*dt)) # 50 ms delay
X_test = np.take_along_axis(fdata[:,:,:], id_change[:, None, None] + delay, axis=-1)[..., 0]
X_test = sc.transform(X_test)
y_pred = np.mean(
    sigmoid(X_test @ beta.T + bias[None, :]),
    axis=1
)

axs[1, 0].set_title('50 ms into the transition - ' + material)
axs[1, 0].hist(y_pred, bins=40)
axs[1, 0].set_xlabel('Probability of CPRF')


# Plot probability in time
# ------------------------
hole = 83
start, end = id_change[hole], id_change[hole]+int(210/(1000*dt))
fdata = features_tools[test_tool][hole, :, start:end]
nf, nt = fdata[:, :].shape
fdata = sc.transform(fdata[:, :].T)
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
    features_tools[test_tool][hole, 0, start:end],
    color='k',
    alpha=0.5,
)
axs[0, 1].set_ylabel('Probability of CPRF')
axs[0, 1].set_xlabel('Time (s)')
axt.set_yticks([])

# Increase space between subplots
fig.subplots_adjust(wspace=0.2, hspace=0.3)

fig.show()


# %%
fig, axs = plt.subplots()
for hole in range(5, data_tools[5].shape[0], 10):
    start = cut[hole]
    end = start + int(T/(1000*dt))
    line_data, = axs.plot(
        np.arange(int(T/(1000*dt))) * dt,
        data_tools[5][hole, start:end],
        linestyle='-',
        # label=f'Hole {hole}',
        alpha=0.1
    )
    axs.plot(
        np.arange(int(T/(1000*dt))-1) * dt,
        np.diff(features_tools[5][hole, 0, start:end], n=1)**2/dt,
        color=line_data.get_color(),
        linestyle='--',
        label=f'Hole {hole}'
    )
axs.legend()

fig.show()

# %%
fig, axs = plt.subplots()

hole = 0
max_delay = 1310 // (5*4)
ns = data_tools[3].shape[-1]
axs.plot(
    np.arange(ns-max_delay) * dt,
    data_tools[3][hole, max_delay:])
axs.plot(
    np.arange(ns-max_delay) * dt,
    features_tools[3][hole, 0, :])
axs.plot(
    np.arange(ns-max_delay-1) * dt,
    np.diff(features_tools[3][hole, 0, :], n=1)**2/dt)

cut = np.diff(features_tools[3][hole, 0, :], n=1)**2/dt
cut = np.argmax(cut > 1.)

# Draw vertical line at cut
axs.axvline(cut*dt, color='k', linestyle='--', linewidth=1.2, label='cut')

fig.show()

# %%




## Old easy test
# %%
# ==== Synthetic 2D dataset (balanced, easy linear separation) ====
def make_gaussian_mixture_2d(
    n_per_class: int = 600,
    random_state: int = 1234,
):
    """Generate two balanced 2D classes from multiple Gaussian centers.

    Returns:
        X: shape (2*n_per_class, 2)
        y: shape (2*n_per_class,) with labels {0, 1}
    """
    rng = np.random.default_rng(random_state)

    # Centers are split by x=0, making the classes linearly separable.
    centers_0 = np.array([
        [-3.0, -2.0],
        [-2.5,  1.8],
        [-1.5, -0.2],
    ])
    centers_1 = np.array([
        [1.6, -1.7],
        [2.6,  2.0],
        [3.1,  0.1],
    ])

    std_0 = np.array([0.35, 0.40, 0.30])
    std_1 = np.array([0.35, 0.40, 0.30])

    k0 = centers_0.shape[0]
    k1 = centers_1.shape[0]
    n0 = np.full(k0, n_per_class // k0)
    n1 = np.full(k1, n_per_class // k1)
    n0[:n_per_class % k0] += 1
    n1[:n_per_class % k1] += 1

    X0 = np.vstack([
        rng.normal(loc=mu, scale=s, size=(n, 2))
        for mu, s, n in zip(centers_0, std_0, n0)
    ])
    X1 = np.vstack([
        rng.normal(loc=mu, scale=s, size=(n, 2))
        for mu, s, n in zip(centers_1, std_1, n1)
    ])

    y0 = np.zeros(X0.shape[0], dtype=int)
    y1 = np.ones(X1.shape[0], dtype=int)

    X = np.vstack([X0, X1])
    y = np.concatenate([y0, y1])

    perm = rng.permutation(X.shape[0])
    X = X[perm]
    y = y[perm]
    return X, y


X_syn, y_syn = make_gaussian_mixture_2d(n_per_class=700, random_state=42)

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X_syn[y_syn == 0, 0], X_syn[y_syn == 0, 1], s=14, alpha=0.7, label='Class 0')
ax.scatter(X_syn[y_syn == 1, 0], X_syn[y_syn == 1, 1], s=14, alpha=0.7, label='Class 1')

# Reference linear separator.
ax.axvline(0.0, color='k', linestyle='--', linewidth=1.2, label='x = 0')

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_title('Synthetic 2D dataset (balanced classes, Gaussian mixtures)')
ax.legend()
ax.grid(alpha=0.2)
plt.show()

# %%
def lk(r, theta, b, data):
    assert r > 0, "r must be positive"
    assert -np.pi <= theta <= np.pi, "theta must be in [0, 2*pi]"

    X, y = data
    w = np.array([np.cos(theta), np.sin(theta)]) / r
    sigma = scipy.special.expit(w@X.T + b)
    sigma = np.mean(np.log(sigma[y == 1]) + np.log(1 - sigma[y == 0]))
    return sigma

# %%
# Surface plot of (r, theta) -> lk(r, theta, 0, (X_syn, y_syn)).
r_vals = np.linspace(0., 10.0, 500)
theta_vals = np.linspace(-np.pi/8, np.pi/8, 300)
R, Theta = np.meshgrid(r_vals, theta_vals, indexing='xy')
Z = np.full_like(R, np.nan, dtype=float)

for i, theta in enumerate(theta_vals):
    for j, r in enumerate(r_vals):
        if r > 0.0:
            Z[i, j] = lk(r, theta, 0.0, (X_syn, y_syn))

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(R, Theta, Z, cmap='viridis', linewidth=0, antialiased=True)
ax.set_xlabel('r')
ax.set_ylabel('theta (rad)')
ax.set_zlabel('lk')
ax.set_title('Surface: lk(r, theta, 0, (X_syn, y_syn))')
fig.colorbar(surf, ax=ax, shrink=0.75, pad=0.1, label='lk')
plt.show()

# %%
theta_vals = np.linspace(-0.1*np.pi, 0.1*np.pi, 400)

plt.plot(theta_vals, [lk(100., theta, 0.0, (X_syn, y_syn)) for theta in theta_vals])
plt.xlabel('theta (rad)')
plt.ylabel('lk')
plt.grid(alpha=0.2)
plt.show()

# %%
