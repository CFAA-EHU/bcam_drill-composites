#%%
# ==== Imports ====
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import helper
import plot_format

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

#%%
# ==== Settings ====

N_SNAPS   = 20
TAUS      = [0.75, 0.90, 0.95, 0.99]
TAU_MAIN  = 0.95                # baseline confidence for classification 
RULE_MAIN = "interval"          # classification rule
RULES     = ("interval", "mean")
V         = 2                   # persistence for the stop rule (number of consecutive snaps)
N_BOOT    = 2000                # bootstrap replicas per hole for the IC
SEED      = 0

MODELS      = {"freq": "Freq LR", "bayes": "Bayes LR", "mrocket": "MiniRocket", "teaser": "TEASER"}
REPS        = {"raw": "Raw", "iir": "IIR"}
ETSC_MODELS = ("freq", "bayes", "mrocket")
CONFIGS     = [f"{m}_{r}" for m in MODELS for r in REPS]      # model configurations

#%%
# ==== Load Results Data ====
META_KEYS = ("y", "tool", "hole", "ev", "row_pos", "reserved")

def load_results(path, use_reserved):
    r   = dict(np.load(path))
    res = r["reserved"].astype(bool)
    sel = res if use_reserved else ~res
    idx = np.where(sel)[0]
    for m in ETSC_MODELS:
        for rep in REPS:
            for q in ("mean", "lo", "hi"):
                a = r[f"{m}_{rep}_{q}"]
                assert a.shape == (N_SNAPS, len(res)), f"{m}_{rep}_{q}: shape {a.shape}"
                assert np.isfinite(a[:, sel]).all(), f"{m}_{rep}_{q}: NaN inside the evaluated set"
                assert np.isnan(a[:, ~sel]).all(),   f"{m}_{rep}_{q}: values outside the evaluated set"
    for rep in REPS:
        D = r[f"teaser_{rep}_D"]
        assert (D[sel] >= 0).all() and (D[~sel] == -1).all(), f"teaser_{rep}_D inconsistent"
    return r, idx


dev, idx_dev = load_results('results_loto.npz',   use_reserved=False)
hol, idx_hol = load_results('results_holdout.npz', use_reserved=True)
for k in META_KEYS:
    assert np.array_equal(dev[k], hol[k]), f"Metadata '{k}' different between dev and holdout"
print(f"Model Fitting: {len(idx_dev)} events | Holdout: {len(idx_hol)} events")

#%%
# ==== Functions ====

def outcomes(r, idx, cfg, tau=TAU_MAIN, rule=RULE_MAIN):
    m, rep = cfg.split("_")
    y = r["y"].astype(int)[idx]
    if m == "teaser":
        D, p, f = helper.teaser_decisions(r[f"teaser_{rep}_mean"][:, idx], r[f"teaser_{rep}_D"][idx])
    else:
        D, p, f = helper.stop_rule(r[f"{cfg}_mean"][:, idx], r[f"{cfg}_lo"][:, idx],
                                   r[f"{cfg}_hi"][:, idx], tau, rule, v=V)
    return helper.event_outcomes(D, p, f, y)


def summary(out, boots):
    m  = helper.aggregate(out, N_SNAPS)
    ci = helper.boot_ci(out, boots, N_SNAPS)
    return {"acc": m["acc"], "acc_lo": ci["acc"][0], "acc_hi": ci["acc"][1],
            "t_ms": m["t_ms"], "t_lo": ci["t_ms"][0], "t_hi": ci["t_ms"][1],
            "hm": m["hm"], "hm_lo": ci["hm"][0], "hm_hi": ci["hm"][1],
            "forced": m["forced"]}


def show(df, title):
    ci = lambda v, lo, hi, s, d: f"{v*s:.{d}f} [{lo*s:.{d}f}, {hi*s:.{d}f}]"
    view = df[[c for c in ("model", "signal", "rule", "tau") if c in df]].copy()
    view["Acc (%)"]    = [ci(a, l, h, 100, 1) for a, l, h in zip(df.acc,  df.acc_lo, df.acc_hi)]
    view["t (ms)"]     = [ci(a, l, h, 1, 1)   for a, l, h in zip(df.t_ms, df.t_lo,   df.t_hi)]
    view["HM"]         = [ci(a, l, h, 1, 3)   for a, l, h in zip(df.hm,   df.hm_lo,  df.hm_hi)]
    view["Forced (%)"] = (100 * df.forced).round(1)
    print(f"\n==== {title} ====")
    print(view.to_string(index=False))


boots_dev = helper.boot_indices(helper.hole_uid(dev["tool"][idx_dev], dev["hole"][idx_dev]), N_BOOT, SEED)
boots_hol = helper.boot_indices(helper.hole_uid(hol["tool"][idx_hol], hol["hole"][idx_hol]), N_BOOT, SEED)

#%%
# ==== T1: Metrics for Development (Supplementary Info) ====
rows = []
for m in ETSC_MODELS:
    for rep in REPS:
        cfg = f"{m}_{rep}"
        for rule in RULES:
            for tau in TAUS:
                rows.append({"model": MODELS[m], "signal": REPS[rep], "rule": rule, "tau": tau,
                             **summary(outcomes(dev, idx_dev, cfg, tau, rule), boots_dev)})
for rep in REPS:
    rows.append({"model": MODELS["teaser"], "signal": REPS[rep], "rule": "own", "tau": np.nan,
                 **summary(outcomes(dev, idx_dev, f"teaser_{rep}"), boots_dev)})
T1 = pd.DataFrame(rows)
show(T1, "T1 - Development Metrics (Interval Rule and using Mean)")

#%%
# ==== T2: Holdout at select comparison baseline ====
OUT_HOL = {cfg: outcomes(hol, idx_hol, cfg) for cfg in CONFIGS}     
T2 = pd.DataFrame([{"model": MODELS[cfg.split("_")[0]], "signal": REPS[cfg.split("_")[1]],
                    **summary(OUT_HOL[cfg], boots_hol)} for cfg in CONFIGS])
show(T2, f"T2 - Holdout, tau = {TAU_MAIN} (interval rule; TEASER with its rule)")

#%%
# ==== Pruebas no paramétricas sobre el holdout (tau = 0.95) ====
# Unidad repetida: el agujero (sus 2 eventos). 8 configuraciones como tratamientos.
METRICS = {"acc": "Accuracy", "t_ms": "Decision time (ms)", "hm": "HM"}

hu_hol = helper.hole_uid(hol["tool"][idx_hol], hol["hole"][idx_hol])
holes, ACC_h, TMS_h, HM_h = helper.per_hole_matrix([OUT_HOL[c] for c in CONFIGS], hu_hol, N_SNAPS)
X_HOLE = {"acc": ACC_h, "t_ms": TMS_h, "hm": HM_h}
print(f"\nMatriz por agujero: {len(holes)} agujeros x {len(CONFIGS)} configuraciones")

# Comparaciones fijadas: IIR vs Raw dentro de cada modelo, y modelos entre sí dentro de cada representación
PAIRS = [(f"{m}_raw", f"{m}_iir") for m in MODELS]
for rep in REPS:
    ms = [f"{m}_{rep}" for m in MODELS]
    PAIRS += [(ms[i], ms[j]) for i in range(len(ms)) for j in range(i + 1, len(ms))]

#%%
# ==== T3: Friedman por métrica ====
T3 = pd.DataFrame([{"metric": METRICS[k], **helper.friedman(X_HOLE[k])} for k in METRICS])
print("\n==== T3 - Friedman (holdout, tau = %.2f, n = agujeros) ====" % TAU_MAIN)
print(T3.to_string(index=False, formatters={"chi2": "{:.2f}".format, "p": "{:.2e}".format,
                                             "W": "{:.3f}".format}))

#%%
# ==== T4: post-hoc de Wilcoxon pareado con Holm (por métrica) ====
label = lambda c: f"{MODELS[c.split('_')[0]]} {REPS[c.split('_')[1]]}"
T4 = pd.concat([helper.posthoc_wilcoxon(X_HOLE[k], CONFIGS, PAIRS).assign(metric=METRICS[k])
                for k in METRICS], ignore_index=True)
T4["A"] = T4["A"].map(label)
T4["B"] = T4["B"].map(label)
T4 = T4[["metric", "A", "B", "mean_A", "mean_B", "n_diff", "W_stat", "p", "p_holm", "sig"]]
print("\n==== T4 - Post-hoc Wilcoxon pareado (Holm dentro de cada métrica, %d comparaciones) ====" % len(PAIRS))
print(T4.to_string(index=False, formatters={"mean_A": "{:.3f}".format, "mean_B": "{:.3f}".format,
                                             "W_stat": "{:.1f}".format, "p": "{:.2e}".format,
                                             "p_holm": "{:.2e}".format}))

#%%
# ==== Figuras: configuración ====
FIG_DIR = os.path.join(os.getcwd(), "images")
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = {"Freq LR": "#0072B2", "Bayes LR": "#E69F00", "MiniRocket": "#009E73", "TEASER": "#D55E00"}
T_MAX  = N_SNAPS * helper.SNAP_MS                       # 200 ms
MIN_DECIDED = 10       # F2: la exactitud acumulada se dibuja solo con al menos 10 eventos decididos


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")


#%%
# ==== F1: regla de intervalo frente a regla de la media (holdout, tau = 0.95; TEASER como referencia) ====
plt.rcParams["hatch.linewidth"] = 0.5
RULE_HATCH = {"interval": "", "mean": "///", "own": "..."}
RULE_LABEL = {"interval": "Interval rule", "mean": "Mean rule", "own": "Own rule (TEASER)"}

H_RULE = pd.DataFrame([{"model": m, "signal": rep, "rule": rule,
                        **summary(outcomes(hol, idx_hol, f"{m}_{rep}", TAU_MAIN, rule), boots_hol)}
                       for m in ETSC_MODELS for rep in REPS for rule in RULES] +
                      [{"model": "teaser", "signal": rep, "rule": "own",
                        **summary(OUT_HOL[f"teaser_{rep}"], boots_hol)} for rep in REPS])

F1_ROWS = [("acc", "acc_lo", "acc_hi", 100, r"Accuracy (\%)"),
           ("t_ms", "t_lo", "t_hi", 1, "Decision time (ms)"),
           ("hm", "hm_lo", "hm_hi", 1, "HM")]
W1 = 0.35                                                 # ancho de cada barra

fig, axes = plt.subplots(3, 2, figsize=(7.0, 6.5), sharex=True, sharey="row")
for c, rep in enumerate(REPS):
    for r, (k, lo, hi, s, ylab) in enumerate(F1_ROWS):
        ax = axes[r, c]
        for i, m in enumerate(MODELS):
            rows = H_RULE[(H_RULE["model"] == m) & (H_RULE["signal"] == rep)]
            if m != "teaser":
                rows = rows.set_index("rule").loc[list(RULES)].reset_index()
            xs  = i + (np.arange(len(rows)) - (len(rows) - 1) / 2) * W1
            v   = s * rows[k].values
            err = np.vstack([v - s * rows[lo].values, s * rows[hi].values - v])
            for xj, vj, rule in zip(xs, v, rows["rule"]):
                ax.bar(xj, vj, width=W1, color=COLORS[MODELS[m]], hatch=RULE_HATCH[rule],
                       edgecolor="black", linewidth=0.5)
            ax.errorbar(xs, v, yerr=err, fmt="none", ecolor="black", elinewidth=0.7, capsize=2)
        if c == 0:
            ax.set_ylabel(ylab)
        if r == 0:
            ax.set_title(REPS[rep])
    axes[-1, c].set_xticks(np.arange(len(MODELS)))
    axes[-1, c].set_xticklabels(list(MODELS.values()))
axes[0, 0].set_ylim(0, 100)
axes[2, 0].set_ylim(0, 1)
handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=0.5,
                         hatch=RULE_HATCH[rule]) for rule in RULE_HATCH]
fig.legend(handles, list(RULE_LABEL.values()), loc="upper center", ncol=len(RULE_HATCH),
           fontsize=8, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout()
#save(fig, "F1_holdout_rules")

#%%
# ==== F2: evolución en el tiempo (holdout, tau = 0.95) ====
t_axis = (np.arange(N_SNAPS) + 1) * helper.SNAP_MS
CURVES = {cfg: helper.time_curves(OUT_HOL[cfg], N_SNAPS) for cfg in CONFIGS}

fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey="row")
for c, rep in enumerate(REPS):
    for m in MODELS:
        acc_cum, cov = CURVES[f"{m}_{rep}"]
        acc_cum = np.where(cov * len(idx_hol) >= MIN_DECIDED, acc_cum, np.nan)
        axes[0, c].plot(t_axis, 100 * acc_cum, color=COLORS[MODELS[m]], marker="o", ms=2.5, lw=1.2,
                        label=MODELS[m])
        axes[1, c].plot(t_axis, 100 * cov, color=COLORS[MODELS[m]], marker="o", ms=2.5, lw=1.2)
    axes[0, c].set_title(REPS[rep])
    axes[1, c].set_xlabel("Time from detected contact (ms)")
axes[0, 0].set_ylabel(r"Accuracy of decided events (\%)")
axes[1, 0].set_ylabel(r"Decided events (\%)")
axes[1, 0].set_xlim(0, T_MAX)
axes[1, 0].set_xticks(np.arange(0, T_MAX + 1, 50))
axes[1, 0].set_ylim(0, 102)
axes[0, 0].legend(loc="lower right", fontsize=8)
fig.tight_layout()
#save(fig, "F2_holdout_time")

#%%
# ==== F3: plano exactitud-tiempo (holdout, regla de intervalo, los cuatro tau) con isolíneas de HM ====
PLANE = pd.DataFrame([{"cfg": f"{m}_{rep}", "tau": tau,
                       **helper.aggregate(outcomes(hol, idx_hol, f"{m}_{rep}", tau, RULE_MAIN), N_SNAPS)}
                      for m in ETSC_MODELS for rep in REPS for tau in TAUS])

HM_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9]
YLIM3     = {"raw": (70, 100.5), "iir": (94, 100.3)}      # el panel IIR se amplía: todo está por encima del 95 %
# Exactitud a la que se rotula cada isolínea (fuera de los datos); la de 0.9 no llega a 0.75
LAB_ACC   = {"raw": {0.5: 0.75, 0.6: 0.75, 0.7: 0.75, 0.8: 0.75, 0.9: 0.86},
             "iir": {L: 0.95 for L in HM_LEVELS}}

# HM = 2 Acc (1 - E) / (Acc + 1 - E), con E = t / T_MAX
tt, aa  = np.meshgrid(np.linspace(0, T_MAX, 400), np.linspace(0.60, 1.0, 400))
HM_GRID = 2 * aa * (1 - tt / T_MAX) / (aa + 1 - tt / T_MAX)
hm_t    = lambda L, a: T_MAX * (1 - L * a / (2 * a - L))  # tiempo en que la isolínea L cruza la exactitud a

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharex=True)
for c, rep in enumerate(REPS):
    ax = axes[c]
    cs = ax.contour(tt, 100 * aa, HM_GRID, levels=HM_LEVELS, colors="0.7", linewidths=0.6, linestyles=":")
    labs = ax.clabel(cs, fmt="%.1f", fontsize=7, inline=False,
                     manual=[(hm_t(L, LAB_ACC[rep][L]), 100 * LAB_ACC[rep][L]) for L in HM_LEVELS])
    for t in labs:
        t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))
    for m in MODELS:
        col = COLORS[MODELS[m]]
        t2  = T2[(T2["model"] == MODELS[m]) & (T2["signal"] == REPS[rep])].iloc[0]
        if m != "teaser":
            pts = PLANE[PLANE["cfg"] == f"{m}_{rep}"].sort_values("tau")
            ax.plot(pts["t_ms"], 100 * pts["acc"], color=col, marker="o", ms=3, lw=1.0)
        ax.errorbar(t2["t_ms"], 100 * t2["acc"],
                    xerr=[[t2["t_ms"] - t2["t_lo"]], [t2["t_hi"] - t2["t_ms"]]],
                    yerr=[[100 * (t2["acc"] - t2["acc_lo"])], [100 * (t2["acc_hi"] - t2["acc"])]],
                    fmt="D" if m == "teaser" else "o", ms=6, color=col, mec="black", mew=0.6,
                    ecolor=col, elinewidth=0.9, capsize=2.5, zorder=3)
    ax.set_ylim(*YLIM3[rep])
    ax.set_title(REPS[rep])
    ax.set_xlabel("Mean decision time (ms)")
axes[0].set_ylabel(r"Accuracy (\%)")
axes[0].set_xlim(0, T_MAX)
axes[0].set_xticks(np.arange(0, T_MAX + 1, 50))

# Leyenda: colores por modelo + significado de los marcadores
leg = [Line2D([], [], color=COLORS[MODELS[m]], marker="s", ls="", ms=6, label=MODELS[m]) for m in MODELS]
leg += [Line2D([], [], color="0.4", marker="o", ms=3, lw=1.0,
               label=r"$\tau$ = 0.75, 0.90, 0.95, 0.99 (left to right)"),
        Line2D([], [], color="0.4", marker="o", ms=6, mec="black", mew=0.6, ls="",
               label=r"$\tau$ = 0.95 with 95\% CI"),
        Line2D([], [], color="0.4", marker="D", ms=6, mec="black", mew=0.6, ls="",
               label=r"TEASER (own rule) with 95\% CI"),
        Line2D([], [], color="0.7", ls=":", lw=0.8, label="HM iso-lines")]
fig.legend(handles=leg, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
#save(fig, "F3_holdout_tradeoff")

plt.show()

#%%
# ==== Autocomprobación con los valores de referencia de la exploración ====
def check(name, got, ref, tol):
    ok = abs(got - ref) <= tol
    print(f"  {'OK  ' if ok else 'FAIL'} {name:42s} got={got:.4f} ref={ref:.4f}")
    return ok

r_mr  = T2[(T2["model"] == "MiniRocket") & (T2["signal"] == "IIR")].iloc[0]
r_dev = T1[(T1["model"] == "MiniRocket") & (T1["signal"] == "IIR") &
           (T1["rule"] == "interval") & (T1["tau"] == 0.95)].iloc[0]
chi2  = T3.set_index("metric")["chi2"]
print("\n==== Self-check ====")
checks = [check("Hold-out MiniRocket IIR accuracy",  r_mr["acc"],  0.9934, 5e-4),
          check("Hold-out MiniRocket IIR time (ms)", r_mr["t_ms"], 32.20,  0.01),
          check("Hold-out MiniRocket IIR HM",        r_mr["hm"],   0.9097, 5e-4),
          check("Friedman chi2 accuracy",            chi2[METRICS["acc"]],  197.65, 0.01),
          check("Friedman chi2 decision time",       chi2[METRICS["t_ms"]], 668.73, 0.01),
          check("Friedman chi2 HM",                  chi2[METRICS["hm"]],   671.32, 0.01),
          check("Dev MiniRocket IIR accuracy",       r_dev["acc"],  0.999, 5e-4),
          check("Dev MiniRocket IIR time (ms)",      r_dev["t_ms"], 24.6,  0.05)]
print("Self-check passed" if all(checks) else "Self-check FAILED")

