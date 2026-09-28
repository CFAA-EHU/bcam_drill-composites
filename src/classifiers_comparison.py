# %%
# ==== Import packages ====
import joblib

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
import matplotlib.pyplot as plt
from scipy.special import expit

import helper

matplotlib.use("TkAgg")

# %%
# ==== Config ====
entry_material  = {2: 'c', 3: 'a', 4: 'a', 5: 'c'}
tools_train     = [3, 4, 5]
test_tool       = 2
y_test          = 1 if entry_material[test_tool] == 'c' else 0

viz_holes = np.array([0, 20, 50, 80, 120, 140])


hole_viz        = viz_holes[4]     # agujero para Plot 1
probability_viz = 0.999    # nivel para líneas de detección en Plot 1
probability_lsd = 0.95    # nivel para Plot 2 LSD
alpha_lsd       = 0.05    # significancia LSD
m               = 120     # criterio run-length
threshold       = 1.     # threshold para derivada cuadrática

holes      = np.arange(0, 160, step=10)
models_freq = ['lr', 'svc_linear', 'svc_rbf', 'rf', 'xgb']

windows_ms = [
    (0,   25),
    (25,  60),
    (60,  130),
    (130, 290),
]

colors = {
    'lr':         'tab:blue',
    'svc_linear': 'tab:orange',
    'svc_rbf':    'tab:green',
    'rf':         'tab:red',
    'xgb':        'tab:purple',
    'bayes':      'black',
}

# %%
# ==== Load data ====
data_file = helper.get_files('Kistler', test_tool)
data, dt  = helper.clean_data(data_file, ['Fz'])
data      = data[:, 0]
data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)

features_tools = helper.get_features({test_tool: data}, dt)
del data

# ==== Load models ====
models_bootstrap = joblib.load('models_bootstrap.joblib')
models_bayes     = joblib.load('models_bayes.joblib')
scaler_bayes     = joblib.load('scaler_bayes.joblib')

# ==== Load results from detection_time.py ====
reports      = joblib.load('reports_viz.joblib')
detection_df = joblib.load('detection_df.joblib')


# %%
# ==== Bayesian report for hole_viz ====
features  = features_tools[test_tool][hole_viz]   # (n_features, n_time)
n         = features.shape[1]
time_full = np.arange(n) * dt * 1000              # ms absolute

deriv     = np.diff(features[0]) ** 2 / dt
crossings = np.flatnonzero(deriv > threshold)
cut       = crossings[0]
cut_time  = time_full[cut]

n_draws    = models_bayes[0]["beta"].shape[0]
bounds     = np.array([int(s / (1000 * dt)) for s, _ in windows_ms])

prob_draws = np.full((n_draws, n), np.nan)

for i, (w0, w1) in enumerate(windows_ms):
    start = cut + int(w0 / (1000 * dt))
    end   = cut + int(w1 / (1000 * dt)) if i < len(windows_ms) - 1 else n
    start, end = max(cut, start), min(n, end)
    if end <= start:
        continue
    X    = scaler_bayes[i].transform(features[:, start:end].T)
    beta = models_bayes[i]["beta"]
    bias = models_bayes[i]["bias"]
    prob_draws[:, start:end] = expit(beta @ X.T + bias[:, None])

if y_test == 0:
    prob_draws = 1 - prob_draws

prob_mean  = np.nanmean(prob_draws, axis=0)
prob_low   = np.nanpercentile(prob_draws, 2.5, axis=0)
prob_high  = np.nanpercentile(prob_draws, 97.5, axis=0)

time_rel   = (np.arange(n) - cut) * dt * 1000   # ms relativo al corte


# %%
# ==== Detection times for hole_viz at probability_viz ====
col = f"t_{probability_viz}"

det_times = {}
for model in models_freq:
    row = detection_df[
        (detection_df["model"] == model) &
        (detection_df["hole"]  == hole_viz)
    ]
    det_times[model] = row[col].values[0] if len(row) > 0 else np.nan

# Bayesian detection time (run-length over prob_mean from cut)
p_series = prob_low[cut:]
above    = p_series >= probability_viz
consec   = np.convolve(above.astype(np.int8), np.ones(m, dtype=np.int8), mode="valid")
idx_det  = np.flatnonzero(consec == m)
det_times["bayes"] = float((idx_det[0] + m - 1) * dt * 1000) if idx_det.size > 0 else np.nan


# %%
# %%
# ==== Plot 1: Probability traces — all models ====
fig, ax = plt.subplots(figsize=(13, 5))
ax2 = ax.twinx()

# Feature 0 en fondo (señal completa, con pre-corte)
ax2.plot(time_rel, features[0],
         color="steelblue", alpha=0.2, lw=0.8, label="Feature 0")
ax2.set_ylabel("Feature 0", color="steelblue", fontsize=9)
ax2.tick_params(axis="y", labelcolor="steelblue", labelsize=8)

# Frecuentistas — traza hasta tiempo de detección
for model in models_freq:
    rep   = reports[model][hole_viz]
    t_rel = rep["time"] * 1000          # ms relativo al corte
    c     = colors[model]
    det_t = det_times[model]

    mask = t_rel <= det_t if not np.isnan(det_t) else np.ones(len(t_rel), bool)

    ax.fill_between(t_rel[mask], rep["low"][mask], rep["high"][mask],
                    alpha=0.12, color=c)
    ax.plot(t_rel[mask], rep["mean"][mask],
            color=c, lw=1.5, label=model)

    if not np.isnan(det_t):
        ax.axvline(det_t, color=c, ls="--", lw=1, alpha=0.8)

# Bayesiano — traza desde 0 hasta tiempo de detección
det_t_b = det_times["bayes"]
mask_b  = (time_rel >= 0) & (time_rel <= det_t_b) if not np.isnan(det_t_b) \
          else time_rel >= 0

ax.fill_between(time_rel[mask_b], prob_low[mask_b], prob_high[mask_b],
                alpha=0.15, color=colors["bayes"])
ax.plot(time_rel[mask_b], prob_mean[mask_b],
        color=colors["bayes"], lw=2, label="bayes")

if not np.isnan(det_t_b):
    ax.axvline(det_t_b, color=colors["bayes"], ls="--", lw=1.5)

# Límites del eje X
valid_dets = [v for v in det_times.values() if not np.isnan(v)]
x_right    = max(valid_dets) + 15 if valid_dets else windows_ms[-1][1] + 10

# Ventanas (solo hasta x_right)
win_colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]
for i, (s, e) in enumerate(windows_ms):
    if s > x_right:
        break
    ax.axvspan(s, min(e, x_right), color=win_colors[i], alpha=0.05)

ax.axvline(0, color="k", ls="--", lw=1.2, label="Cut")

ax.set_xlabel("Time relative to cut [ms]")
ax.set_ylabel("P(entry material)")
ax.set_ylim(0.0, 1.01)
ax.set_xlim(-1, x_right)
ax.set_title(f"Tool {test_tool} — Hole {hole_viz} — p ≥ {probability_viz}")
ax.grid(alpha=0.2)
ax.legend(loc="lower right", fontsize=10)

plt.tight_layout()
plt.show()

# %%
# %%
# ==== Plot 2: LSD intervals + Box plot ====
col        = f"t_{probability_lsd}"
all_models = models_freq + ["bayes"]

groups = {
    m: detection_df[detection_df["model"] == m][col].dropna().values
    for m in all_models 
}

# ---- LSD computation ----
valid   = {m: g for m, g in groups.items() if len(g) > 1}
f_stat, p_anova = stats.f_oneway(*valid.values())

N         = sum(len(g) for g in valid.values())
k         = len(valid)
df_within = N - k
ss_within = sum(np.sum((g - g.mean()) ** 2) for g in valid.values())
mse       = ss_within / df_within
t_crit    = stats.t.ppf(1 - alpha_lsd / 2, df=df_within)
n_per     = np.mean([len(g) for g in valid.values()])
lsd       = t_crit * np.sqrt(2 * mse / n_per)

# ---- Levene test ----
lev_stat, p_levene = stats.levene(*[g for g in valid.values()])

# ---- Figure ----
fig, (ax_lsd, ax_box) = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
x_pos = np.arange(len(all_models))
rng   = np.random.default_rng(42)

for i, model in enumerate(all_models):
    g = groups.get(model, np.array([]))
    if len(g) == 0:
        continue
    c = colors[model]

    # Panel A — LSD
    ax_lsd.errorbar(
        i, g.mean(),
        yerr=lsd / 2,
        fmt="o", color=c,
        capsize=6, capthick=1.5, ms=8,
        label=model,
    )

    # Panel B — Box + strip
    ax_box.boxplot(
        g,
        positions=[i],
        widths=0.4,
        patch_artist=True,
        boxprops=dict(facecolor=c, alpha=0.3),
        medianprops=dict(color=c, lw=2),
        whiskerprops=dict(color=c),
        capprops=dict(color=c),
        flierprops=dict(marker="", linestyle="none"),
        showfliers=False,
    )
    jitter = rng.uniform(-0.12, 0.12, size=len(g))
    ax_box.scatter(i + jitter, g, color=c, alpha=0.6, s=25, zorder=3)

# ---- Panel A labels ----
ax_lsd.set_xticks(x_pos)
ax_lsd.set_xticklabels(all_models, rotation=15, ha="right")
ax_lsd.set_ylabel("Detection time [ms]")
ax_lsd.set_title(
    f"LSD intervals\n"
    f"ANOVA p={p_anova:.3f} — LSD={lsd:.1f} ms"
)
ax_lsd.grid(axis="y", alpha=0.3)

# ---- Panel B labels ----
ax_box.set_xticks(x_pos)
ax_box.set_xticklabels(all_models, rotation=15, ha="right")
ax_box.set_title(
    f"Detection time distribution\n"
    f"Levene p={p_levene:.3f}"
)
ax_box.grid(axis="y", alpha=0.3)

fig.suptitle(f"Model comparison — p ≥ {probability_lsd}", fontsize=12)
plt.tight_layout()
plt.show()