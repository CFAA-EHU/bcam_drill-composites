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


# %%
test_tool = 5

# Señal completa sin recortar
data_file = helper.get_files('Kistler', test_tool)
data, dt  = helper.clean_data(data_file, ['Fz'])
data      = data[:, 0]                                          # (n_holes, n_ts)
data      = data - np.mean(data[..., :5000], axis=-1, keepdims=True)

# IIR completo
features_full = helper.get_features({test_tool: data}, dt)
iir_full      = features_full[test_tool]                        # (n_holes, 6, n_ts)

np.savez_compressed(
    'T5_full.npz',
    raw = data.astype(np.float32),        # (n_holes, n_ts) señal completa
    iir = iir_full.astype(np.float32),    # (n_holes, 6, n_ts)
    dt  = np.float32(dt),
)

print(f"T5_full.npz guardado")
print(f"raw: {data.shape}  iir: {iir_full.shape}  dt={dt*1e6:.1f} µs")
# %%
