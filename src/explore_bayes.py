#%%
# ==== Import packages ====
import joblib

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import arviz as az
from scipy.special import expit

import helper

matplotlib.use("TkAgg")

#%%
# ==== Config ====
entry_material = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
tools          = np.array([2, 3, 4, 5])
tools_train    = [3, 4, 5]
test_tool      = np.setdiff1d(tools, tools_train)[0]   # 2
y_test         = 1 if entry_material[test_tool] == 'c' else 0

threshold  = 1.
hole_viz   = 140

windows_ms = [
    (0,   25),
    (25,  60),
    (60,  130),
    (130, 290),
]

#%%
# ==== Load Bayesian models and scaler ====
models_bayes = joblib.load("models_bayes.joblib")
scaler       = joblib.load("scaler_bayes.joblib")

#models_bayes[w] = {"beta": (n_draws, K), "bias": (n_draws,)}

#%%
# ==== Load data ====
data_tools = {}
for tool in tools:
    data_file = helper.get_files('Kistler', tool)
    data, dt  = helper.clean_data(data_file, ['Fz'])
    data      = data[:, 0]
    data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)
    data_tools[tool] = data
del data

features_tools = helper.get_features(
    {k: data_tools[k] for k in tools}, dt
)

#%%
# ==== Get data per window (2D flat) ====
X_tools, y_tools = {}, {}

for tool, features in features_tools.items():

    cut = (np.diff(features[:, 0, :], n=1, axis=-1)) ** 2 / dt
    cut = np.argmax(cut > threshold, axis=-1)

    n_holes    = features.shape[0]
    n_features = features.shape[1]
    X_windows  = {}

    for start_ms, end_ms in windows_ms:
        start_s = int(start_ms / (1000 * dt))
        end_s   = int(end_ms   / (1000 * dt))

        sample_idx = cut[:, None] + np.arange(start_s, end_s)[None, :]
        n_win      = end_s - start_s

        sample_idx = np.broadcast_to(
            sample_idx[:, None, :],
            (n_holes, n_features, n_win)
        )

        x = np.take_along_axis(features, sample_idx, axis=-1)
        x = np.transpose(x, (0, 2, 1))
        x = x.reshape(-1, n_features)    # 2D flat para scaler

        X_windows[(start_ms, end_ms)] = x

    X_tools[tool] = X_windows
    y_tools[tool] = 1 if entry_material[tool] == 'c' else 0

    #%%
# ==== Plot: Histograms per window ====
fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
axs = axs.ravel()

for r, (ax, window) in enumerate(zip(axs, windows_ms)):

    beta = models_bayes[r]["beta"].mean(axis=0)   # (K,)
    bias = models_bayes[r]["bias"].mean()          # scalar

    X = np.vstack([X_tools[t][window] for t in tools_train])
    y = np.concatenate([
        np.full(X_tools[t][window].shape[0], y_tools[t], dtype=int)
        for t in tools_train
    ])
    X    = scaler.transform(X)
    proj = X @ beta + bias

    ax.hist(proj[y == 0], bins=50, density=True,
            alpha=0.7, color="tab:blue",   label="Aluminium")
    ax.hist(proj[y == 1], bins=50, density=True,
            alpha=0.7, color="tab:orange", label="CFRP")

    ax.set_title(f"{window[0]}–{window[1]} ms")
    ax.grid(alpha=0.2)

axs[0].legend()
fig.supxlabel(r"Linear projection  $X\beta + b$")
fig.supylabel("Density")
plt.tight_layout()
plt.show()

#%%
#%%
# ==== Plot 2: Posterior probability over time ====
features = features_tools[test_tool][hole_viz]   # (n_features, n_time)
n        = features.shape[1]
time     = np.arange(n) * dt * 1000              # ms

deriv     = np.diff(features[0]) ** 2 / dt
crossings = np.flatnonzero(deriv > threshold)

if crossings.size == 0:
    raise RuntimeError(f"No cut detected in hole {hole_viz}")

cut      = crossings[0]
cut_time = time[cut]

n_draws    = models_bayes[0]["beta"].shape[0]
prob_draws = np.full((n_draws, n), np.nan)

for i, (w0, w1) in enumerate(windows_ms):
    start = cut + int(w0 / (1000 * dt))
    end   = cut + int(w1 / (1000 * dt)) if i < len(windows_ms) - 1 else n
    start = max(cut, start)
    end   = min(n, end)
    if end <= start:
        continue

    X    = scaler.transform(features[:, start:end].T)
    beta = models_bayes[i]["beta"]      # (n_draws, K)
    bias = models_bayes[i]["bias"]      # (n_draws,)

    prob_draws[:, start:end] = expit(beta @ X.T + bias[:, None])

if y_test == 0:
    prob_draws = 1 - prob_draws

prob_mean = np.nanmean(prob_draws, axis=0)

hdi      = az.hdi(prob_draws[:, cut:], prob=0.95, axis=0)
hdi_low  = np.full(n, np.nan);  hdi_low[cut:]  = hdi[:, 0]
hdi_high = np.full(n, np.nan);  hdi_high[cut:] = hdi[:, 1]

colors_win = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

fig, ax = plt.subplots(figsize=(12, 5))
ax2 = ax.twinx()

ax2.plot(time, features[0],
         color="steelblue", alpha=0.3, lw=0.8, label="Feature 0")

ax.fill_between(time, hdi_low, hdi_high,
                alpha=0.25, color="tab:red", label="95% HDI")
ax.plot(time, prob_mean,
        color="tab:red", lw=2, label="Posterior mean")

ax.axvline(cut_time, color="black", ls="--", lw=1.5, label="Cut")

for i, (s, e) in enumerate(windows_ms):
    ax.axvspan(cut_time + s, cut_time + e,
               color=colors_win[i], alpha=0.07)
    ax.axvline(cut_time + s, color=colors_win[i], ls=":", lw=0.8)
ax.axvline(cut_time + windows_ms[-1][1],
           color=colors_win[-1], ls=":", lw=0.8)

ax.set_xlabel("Time [ms]")
ax.set_ylabel("P(entry material)")
ax2.set_ylabel("Feature 0", color="steelblue")
ax.set_ylim(0, 1.05)
ax.set_xlim(cut_time - 20, cut_time + windows_ms[-1][1] + 10)
ax.set_title(f"Tool {test_tool} — Hole {hole_viz}")
ax.grid(alpha=0.2)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

plt.tight_layout()
plt.show()

#%%
# ==== Plot 3: Posterior probability over time (zoom in) ====
features = features_tools[test_tool][hole_viz]   # (n_features, n_time)
n        = features.shape[1]
time     = np.arange(n) * dt * 1000              # ms

deriv     = np.diff(features[0]) ** 2 / dt
crossings = np.flatnonzero(deriv > threshold)

if crossings.size == 0:
    raise RuntimeError(f"No cut detected in hole {hole_viz}")

cut      = crossings[0]
cut_time = time[cut]

n_draws    = models_bayes[0]["beta"].shape[0]
prob_draws = np.full((n_draws, n), np.nan)

for i, (w0, w1) in enumerate(windows_ms):
    start = cut + int(w0 / (1000 * dt))
    end   = cut + int(w1 / (1000 * dt)) if i < len(windows_ms) - 1 else n
    start = max(cut, start)
    end   = min(n, end)
    if end <= start:
        continue

    X    = scaler.transform(features[:, start:end].T)
    beta = models_bayes[i]["beta"]      # (n_draws, K)
    bias = models_bayes[i]["bias"]      # (n_draws,)

    prob_draws[:, start:end] = expit(beta @ X.T + bias[:, None])

if y_test == 0:
    prob_draws = 1 - prob_draws

prob_mean = np.nanmean(prob_draws, axis=0)

hdi      = az.hdi(prob_draws[:, cut:], prob=0.95, axis=0)
hdi_low  = np.full(n, np.nan);  hdi_low[cut:]  = hdi[:, 0]
hdi_high = np.full(n, np.nan);  hdi_high[cut:] = hdi[:, 1]

colors_win = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

fig, ax = plt.subplots(figsize=(12, 5))
ax2 = ax.twinx()

ax2.plot(time, features[0],
         color="steelblue", alpha=0.3, lw=0.8, label="Feature 0")

ax.fill_between(time, hdi_low, hdi_high,
                alpha=0.25, color="tab:red", label="95% HDI")
ax.plot(time, prob_mean,
        color="tab:red", lw=2, label="Posterior mean")

ax.axvline(cut_time, color="black", ls="--", lw=1.5, label="Cut")

for i, (s, e) in enumerate(windows_ms):
    ax.axvspan(cut_time + s, cut_time + e,
               color=colors_win[i], alpha=0.07)
    ax.axvline(cut_time + s, color=colors_win[i], ls=":", lw=0.8)
ax.axvline(cut_time + windows_ms[-1][1],
           color=colors_win[-1], ls=":", lw=0.8)

ax.set_xlabel("Time [ms]")
ax.set_ylabel("P(entry material)")
ax2.set_ylabel("Feature 0", color="steelblue")
ax.set_ylim(0, 1.05)
ax.set_xlim(cut_time - 20, cut_time + 20)
ax.set_title(f"Tool {test_tool} — Hole {hole_viz}")
ax.grid(alpha=0.2)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

plt.tight_layout()
plt.show()