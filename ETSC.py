#%%
import sys, os, time
import numpy as np
import helper

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import cmdstanpy



#%%
# ==== Import Data ====
TOOLS      = [2, 3, 4, 5]
N_SNAPS    = 60
STEP_SAMP  = 100
WIN_SAMP   = N_SNAPS * STEP_SAMP   # 6 000 muestras = 600 ms
MAX_DELAY  = max(helper.delays_)   # 65 muestras (delay del filtro de 40 Hz)
MAT_LABEL  = {'c': 1, 'a': 0}     # 1=CFRP, 0=Al

raw_buf  = []
iir_buf  = []
y_buf    = []
tool_buf = []
hole_buf = []

hole_global = 0
t0 = time.time()

for tool in TOOLS:
    print(f"\n── Tool {tool} ──")

    files    = helper.get_files('Kistler', tool)
    data_raw, dt = helper.clean_data(files, ['Fz'])
    data_raw = data_raw[:, 0, :]          # (n_holes, n_ts)
    data_raw -= data_raw[:, :5000].mean(axis=1, keepdims=True)

    data_iir6 = helper.get_features({tool: data_raw}, dt)[tool]   # (n_holes, 6, n_ts)

    n_holes = data_raw.shape[0]
    print(f"   Agujeros: {n_holes},  dt={dt*1e6:.1f} µs")

    for mat in ['c', 'a']:
        t_start, t_end = helper.cuts_[(tool, mat)]
        label = MAT_LABEL[mat]

        raw_win = data_raw[:, t_start:t_end].astype(np.float32)       # (n_holes, 6000)

        i_start = t_start - MAX_DELAY
        i_end   = t_end   - MAX_DELAY
        iir_win = data_iir6[:, :, i_start:i_end].astype(np.float32)   # (n_holes, 6, 6000)

        assert raw_win.shape[1] == WIN_SAMP, \
            f"T{tool}/{mat}: raw ventana {raw_win.shape[1]} ≠ {WIN_SAMP}"
        assert iir_win.shape[2] == WIN_SAMP, \
            f"T{tool}/{mat}: iir ventana {iir_win.shape[2]} ≠ {WIN_SAMP}"

        for h in range(n_holes):
            raw_buf.append(raw_win[h])
            iir_buf.append(iir_win[h])
            y_buf.append(label)
            tool_buf.append(tool)
            hole_buf.append(hole_global + h)

    hole_global += n_holes
    print(f"   Agujeros acumulados: {hole_global}")

raw_arr  = np.stack(raw_buf,  axis=0)           # (N_EV, 6000)
iir_arr  = np.stack(iir_buf,  axis=0)           # (N_EV, 6, 6000)
y_arr    = np.array(y_buf,    dtype=np.int8)
tool_arr = np.array(tool_buf, dtype=np.int8)
hole_arr = np.array(hole_buf, dtype=np.int16)

np.savez_compressed(
    'events.npz',
    raw  = raw_arr,
    iir  = iir_arr,
    y    = y_arr,
    tool = tool_arr,
    hole = hole_arr,
)
print(f"\nevents.npz guardado  ({time.time()-t0:.1f}s)")
print(f"raw={raw_arr.shape}  iir={iir_arr.shape}")

#%%
# === Feature extraction for Models ====
NPZ_IN  = 'events.npz'
NPZ_OUT = 'features.npz'

TOOLS      = [2, 3, 4, 5]
N_SNAPS    = 60
STEP_SAMP  = 100
N_CHAN     = 6
N_FEAT_RAW = 3    # [mean, std, slope]
N_FEAT_IIR = N_CHAN * N_FEAT_RAW   # 18

# ── Carga ─────────────────────────────────────────────────────────────────────
print("Cargando events.npz …")
t0   = time.time()
ev   = np.load(NPZ_IN)
raw  = ev['raw']    # (N_EV, 6000) float32
iir  = ev['iir']    # (N_EV, 6, 6000) float32
y    = ev['y']      # (N_EV,)
tool = ev['tool']   # (N_EV,)
hole = ev['hole']   # (N_EV,)

N_EV, WIN = raw.shape
DT = 1 / 10_000    # 10 kHz — ajusta si dt viene de helper

print(f"  N_EV={N_EV}  CFRP={(y==1).sum()}  Al={(y==0).sum()}")
print(f"  raw={raw.shape}  iir={iir.shape}")
print(f"  Cargado en {time.time()-t0:.1f}s")

# ── Extractor de 4 estadísticas (ventana acumulativa) ─────────────────────────
def four_stats_batch(X, dt):

    n_s   = X.shape[1]
    t     = np.arange(n_s, dtype=np.float64) * dt
    tc    = (t - t.mean()).astype(np.float32)   # (n_s,) centrado
    denom = float((tc * tc).sum())              # Σ(t−t̄)²  escalar

    mu    = X.mean(axis=1)                      # (N_EV,)
    sigma = X.std(axis=1, ddof=0)               # (N_EV,)
    xc    = X - mu[:, None]                     # (N_EV, n_s) centrado en eventos
    slope = ((tc * xc).sum(axis=1) / denom).astype(np.float32)   # (N_EV,)

    return np.column_stack([mu, sigma, slope]).astype(np.float32)

# ── Extracción para 60 snaps — ventanas acumulativas [0, (s+1)·100) ───────────
print("\nCalculando X_raw y X_iir …")
t0 = time.time()

X_raw = np.empty((N_SNAPS, N_EV, N_FEAT_RAW), dtype=np.float32)
X_iir = np.empty((N_SNAPS, N_EV, N_FEAT_IIR), dtype=np.float32)

for s in range(N_SNAPS):
    n_s      = (s + 1) * STEP_SAMP                                   # 100, 200, … 6000
    X_raw[s] = four_stats_batch(raw[:, :n_s], DT)
    cols     = [four_stats_batch(iir[:, c, :n_s], DT) for c in range(N_CHAN)]
    X_iir[s] = np.concatenate(cols, axis=1)

print(f"  X_raw : {X_raw.shape}  {X_raw.nbytes/1e6:.1f} MB")
print(f"  X_iir : {X_iir.shape}  {X_iir.nbytes/1e6:.1f} MB")
print(f"  Tiempo : {time.time()-t0:.1f}s")

# ── Índices LOTO outer (por herramienta) ──────────────────────────────────────
print("\nConstruyendo índices LOTO …")
loto_outer = {}
for g in TOOLS:
    loto_outer[g] = {
        'test' : np.where(tool == g)[0],
        'train': np.where(tool != g)[0],
    }
    te = loto_outer[g]['test']
    tr = loto_outer[g]['train']
    print(f"  Fold T{g}: train={len(tr)} | test={len(te)}"
          f" | CFRP_test={(y[te]==1).sum()} | Al_test={(y[te]==0).sum()}")

# ── Índices LOTO inner (por herramienta, dentro de cada split externo) ─────────
loto_inner = {}
for g in TOOLS:
    train_tools = [t for t in TOOLS if t != g]
    for k in train_tools:
        fit_tools = [t for t in train_tools if t != k]
        loto_inner[(g, k)] = {
            'fit': np.where(np.isin(tool, fit_tools))[0],
            'val': np.where(tool == k)[0],
        }

print(f"\n  Folds outer: {len(loto_outer)}  |  Folds inner: {len(loto_inner)}")

# ── Guardar ───────────────────────────────────────────────────────────────────
save_dict = {
    'X_raw': X_raw,    # (60, N_EV,  3)  Fz crudo: [mean, std, slope]
    'X_iir': X_iir,    # (60, N_EV, 18)  IIR × 6 canales, mismas 3 stats, sin PCA
    'y'    : y,
    'tool' : tool,
    'hole' : hole,
}

for g in TOOLS:
    save_dict[f'test_{g}']  = loto_outer[g]['test']
    save_dict[f'train_{g}'] = loto_outer[g]['train']
    for k in [t for t in TOOLS if t != g]:
        save_dict[f'fit_{g}_{k}'] = loto_inner[(g, k)]['fit']
        save_dict[f'val_{g}_{k}'] = loto_inner[(g, k)]['val']

np.savez_compressed(NPZ_OUT, **save_dict)
print(f"\nfeatures.npz guardado ✓")

# ── Verificación rápida ───────────────────────────────────────────────────────
feat = np.load(NPZ_OUT)

print("\n── Shapes ──")
print(f"  X_raw : {feat['X_raw'].shape}")    # (60, N_EV, 3)
print(f"  X_iir : {feat['X_iir'].shape}")    # (60, N_EV, 18)
print(f"  y     : {feat['y'].shape}  CFRP={(feat['y']==1).sum()} Al={(feat['y']==0).sum()}")

# Correlación de las 3 features en snap 30
s_chk = 30
Xm = feat['X_raw'][s_chk]     # (N_EV, 3)
print(f"\n── Correlación [mean, std, slope] — snap {s_chk} ──")
print(np.round(np.corrcoef(Xm.T), 3))
# Esperado: mean↔std ≈ 0.6–0.8,  mean↔dr < 0.5,  ningún par > 0.95

# Transitorio IIR: ratio std-feature snap0/snap10 por canal
print("\n── Transitorio IIR (ratio snap0/snap10 de la feature 'std' por canal) ──")
print(f"  {'canal':>6}  {'snap0':>8}  {'snap5':>8}  {'snap10':>8}  {'ratio':>8}")
for c in range(N_CHAN):
    col = c * N_FEAT_RAW + 1      # índice de la feature 'std' del canal c
    s0  = feat['X_iir'][0,  :, col].mean()
    s5  = feat['X_iir'][5,  :, col].mean()
    s10 = feat['X_iir'][10, :, col].mean()
    ratio = s0 / s10 if s10 > 1e-8 else float('nan')
    flag  = "  ← REVISAR" if ratio > 1.5 else ""
    print(f"    ch{c}   {s0:8.4f}  {s5:8.4f}  {s10:8.4f}  {ratio:8.3f}{flag}")


#%%