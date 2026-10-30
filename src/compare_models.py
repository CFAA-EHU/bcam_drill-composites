#%%
# ══════════════════════════════════════════════════════════════════════════════
# ETSC Analysis · Al/CFRP classification
# ══════════════════════════════════════════════════════════════════════════════

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

# ── 2. CONSTANTES ─────────────────────────────────────────────────────────────
N_SNAPS     = 20
WIN_MS      = 10                 # ms por snap
SNAPS_REP   = np.arange(0,4)      # 10, 20, 30, 50 ms
REPORT_SNAP = 1                  # 20 ms
TAU_BASE    = 0.50
THRESHOLDS  = [0.85, 0.90, 0.99]
N_BOOT      = 2000
SEED        = 42

# ── 3. REGISTRO DE MODELOS ────────────────────────────────────────────────────

MODEL_PAIRS = [
    ("Freq LR",    "Raw", "P_Fr",      "P_Fr_lo",      "P_Fr_hi",
                          "Ph_Fr",     "Ph_Fr_lo",     "Ph_Fr_hi"),
    ("Freq LR",    "IIR", "P_Fi",      "P_Fi_lo",      "P_Fi_hi",
                          "Ph_Fi",     "Ph_Fi_lo",     "Ph_Fi_hi"),
    ("Bayes LR",   "Raw", "P_A",       "P_A_lo",       "P_A_hi",
                          "Ph_A",      "Ph_A_lo",      "Ph_A_hi"),
    ("Bayes LR",   "IIR", "P_Bp",      "P_Bp_lo",      "P_Bp_hi",
                          "Ph_Bp",     "Ph_Bp_lo",     "Ph_Bp_hi"),
    ("MiniRocket", "Raw", "P_MR_raw",  "P_MR_raw_lo",  "P_MR_raw_hi",
                          "Ph_MR_raw", "Ph_MR_raw_lo", "Ph_MR_raw_hi"),
    ("MiniRocket", "IIR", "P_MR",      "P_MR_lo",      "P_MR_hi",
                          "Ph_MR",     "Ph_MR_lo",     "Ph_MR_hi"),
    ("TEASER",     "Raw", "P_TE",      None,            None,
                          "P_TE_h",    None,            None),
    ("TEASER",     "IIR", "P_TE_IRR",  None,            None,
                          "P_TE_IRR_h",None,            None),
]

# Todos los modelos en figuras (cambiar a MODEL_PAIRS[:-1] para excluir TEASER IIR)
MODELS_FIG = MODEL_PAIRS

PALETTE = {
    ("Freq LR",    "Raw"): "#1f77b4",
    ("Freq LR",    "IIR"): "#6baed6",
    ("Bayes LR",   "Raw"): "#e6550d",
    ("Bayes LR",   "IIR"): "#fd8d3c",
    ("MiniRocket", "Raw"): "#31a354",
    ("MiniRocket", "IIR"): "#74c476",
    ("TEASER",     "Raw"): "#756bb1",
    ("TEASER",     "IIR"): "#bcbddc",
}
LS_MAP = {"Raw": "-", "IIR": "--"}

# ── 4. FUNCIONES MÉTRICAS ─────────────────────────────────────────────────────

def hm(acc, snap):
    """Harmonic mean de accuracy y earliness."""
    early = 1.0 - (snap + 1) / N_SNAPS
    d = acc + early
    return 2.0 * acc * early / d if d > 0 else 0.0

def auc(p, y):
    """AUC-ROC; devuelve nan si falla."""
    try:
        return float(roc_auc_score(y, p))
    except Exception:
        return np.nan

def cov_strict(p, tau):
    """Fracción de muestras con max(p, 1−p) ≥ tau."""
    return float((np.maximum(p, 1.0 - p) >= tau).mean())

def get_tau(name):
    """Umbral de clasificación según modelo."""
    return 0.0 if name == "TEASER" else TAU_BASE

def bootstrap(p, y, lo, hi, snap, tau=TAU_BASE):
    """Standard bootstrap CI on ACC, AUC-ROC, HM.
    tau: umbral de clasificación (0.50 para LR/MiniRocket, 0.0 para TEASER).
    lo/hi: no se usan en el resampling (compatibilidad de firma). None → CI=nan."""
    acc_ = float(((p >= tau) == y).mean())
    auc_ = auc(p, y)
    hm_  = hm(acc_, snap)

    if lo is None:
        nan = np.nan
        return acc_, nan, nan, auc_, nan, nan, hm_, nan, nan

    rng  = np.random.default_rng(SEED)
    n    = len(y)
    accs = np.empty(N_BOOT)
    aucs = np.empty(N_BOOT)
    hms  = np.empty(N_BOOT)

    for b in range(N_BOOT):
        idx     = rng.integers(0, n, n)
        pb, yb  = p[idx], y[idx]
        ab      = float(((pb >= tau) == yb).mean())
        accs[b] = ab
        hms[b]  = hm(ab, snap)
        try:    aucs[b] = roc_auc_score(yb, pb)
        except: aucs[b] = np.nan

    def ci(arr):
        a = arr[np.isfinite(arr)]
        return (float(np.percentile(a, 2.5)),
                float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)

    a_lo, a_hi = ci(accs)
    u_lo, u_hi = ci(aucs)
    h_lo, h_hi = ci(hms)
    return acc_, a_lo, a_hi, auc_, u_lo, u_hi, hm_, h_lo, h_hi



# ── 5. FUNCIONES AUXILIARES ───────────────────────────────────────────────────

def fmt_ci(val, lo, hi, d=3):
    """Formatea 'val [lo, hi]'; omite corchetes si lo es nan (TEASER)."""
    f = f"{{:.{d}f}}"
    if np.isnan(lo):
        return f.format(val)
    return f"{f.format(val)} [{f.format(lo)}, {f.format(hi)}]"

def get_arrays(all_, pk, lok, hik, snap, idx=None):
    """
    Extrae (p, lo, hi) del snap indicado, opcionalmente sub-indexado por idx.
    idx = None  →  array holdout (Ph_*, ya shape 304, sin re-indexar).
    Devuelve solo filas finitas + máscara booleana original.
    """
    p  = all_[pk][snap]  if idx is None else all_[pk][snap][idx]
    lo = (all_[lok][snap] if idx is None else all_[lok][snap][idx]) if lok else None
    hi = (all_[hik][snap] if idx is None else all_[hik][snap][idx]) if hik else None
    mask = np.isfinite(p)
    return (p[mask],
            lo[mask] if lo is not None else None,
            hi[mask] if hi is not None else None,
            mask)

def pretty_print(df, title):
    """Imprime tabla con línea en blanco entre grupos de t (ms)."""
    print("\n" + "="*112 + f"\n{title}\n" + "="*112)
    lines  = df.to_string(index=False).split("\n")
    prev_t = None
    print(lines[0])
    for line, (_, row) in zip(lines[1:], df.iterrows()):
        if prev_t is not None and row["t (ms)"] != prev_t:
            print()
        print(line)
        prev_t = row["t (ms)"]

#%%
# ── 6. CARGA DE DATOS ─────────────────────────────────────────────────────────
all_ = dict(np.load("probs_all.npz"))

# Índices
idx_dev  = all_["idx_dev"].astype(int)   # (912,)  muestras de desarrollo
idx_hold = all_["idx_hold"].astype(int)  # (304,)  muestras de holdout

# Etiquetas
y_dev    = all_["y"][idx_dev].astype(int)   # (912,)
y_hold   = all_["y"][idx_hold].astype(int)  # (304,)

# Verificación rápida
print("── Shapes ──────────────────────────────────────────────────")
print(f"  idx_dev  : {idx_dev.shape}   y_dev  : {y_dev.shape}")
print(f"  idx_hold : {idx_hold.shape}   y_hold : {y_hold.shape}")

print("\n── Balance de clases ────────────────────────────────────────")
print(f"  Dev  : {y_dev.mean():.3f}  "
      f"({y_dev.sum()} positivos / {len(y_dev)} total)")
print(f"  Hold : {y_hold.mean():.3f}  "
      f"({y_hold.sum()} positivos / {len(y_hold)} total)")

print("\n── Arrays disponibles ───────────────────────────────────────")
for k, v in all_.items():
    print(f"  {k:<18} shape {v.shape}  dtype {v.dtype}")

print("\n── Comprobación de keys esperadas ───────────────────────────")
expected = set()
for _, _, pkd, lod, hid, pkh, loh, hih in MODEL_PAIRS:
    expected.update([pkd, pkh])
    if lod: expected.update([lod, hid, loh, hih])

missing = expected - set(all_.keys())
if missing:
    print(f"  ⚠️  FALTAN: {missing}")
else:
    print("  ✓  Todas las keys del pipeline están presentes")

#%%
# ── 7. TABLA 1 · Dev (LOTO, Tools 2–4)  τ = 0.50 ────────────────────────────

def build_table_dev(all_, idx_dev, y_dev):
    rows = []
    for snap in SNAPS_REP:
        t_ms = (snap + 1) * WIN_MS
        for name, rep, pkd, lod, hid, *_ in MODEL_PAIRS:
            p_full = all_[pkd][snap][idx_dev]
            cov    = float(np.isfinite(p_full).mean())
            pm, lom, him, mask = get_arrays(all_, pkd, lod, hid, snap, idx_dev)
            ym = y_dev[mask]

            if len(ym) < 5:
                rows.append({"Model": name, "Repr": rep, "t (ms)": t_ms,
                             "Cov (κ)": f"{cov:.3f}",
                             "Accuracy [95% CI]": "–",
                             "AUC-ROC [95% CI]":  "–",
                             "HM [95% CI]":       "–"})
                continue

            (acc, a_lo, a_hi,
             auc_, u_lo, u_hi,
             hm_,  h_lo, h_hi) = bootstrap(pm, ym, lom, him, snap)

            rows.append({"Model":             name,
                         "Repr":              rep,
                         "t (ms)":            t_ms,
                         "Cov (κ)":           f"{cov:.3f}",
                         "Accuracy [95% CI]": fmt_ci(acc, a_lo, a_hi),
                         "AUC-ROC [95% CI]":  fmt_ci(auc_, u_lo, u_hi),
                         "HM [95% CI]":       fmt_ci(hm_,  h_lo, h_hi)})

    cols = ["Model", "Repr", "t (ms)", "Cov (κ)",
            "Accuracy [95% CI]", "AUC-ROC [95% CI]", "HM [95% CI]"]
    return pd.DataFrame(rows, columns=cols)


print("Computando Tabla 1 …")
df_dev = build_table_dev(all_, idx_dev, y_dev)
pretty_print(df_dev, "Table 1 · Dev (LOTO, Tools 2–4)  τ = 0.50")