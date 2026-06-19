#%%
import os

import scipy
import pywt


import helper as helpers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#%%
# Load data & current segmentation
files = []

for i in range(2,6):
    files.extend(helpers.get_files(sensor='Kistler', tool=i))

data_, dt = helpers.clean_data(files[1], features= ['Fz'])


# %%

# Single hole:
t = np.arange(data_.shape[2]) * dt
plt.figure() 
plt.plot(t, data_[1, 0, :])
plt.show()

#%%
# Multihole
h = np.arange(1, 170, 25) - 1
t = np.arange(data_.shape[2]) * dt

plt.figure()
for i in h:
    plt.plot(t, data_[i, 0, :])

plt.show()


#%%
w = pywt.Wavelet('db2')
hole = 11

fz = data_[hole, 0 , : ]
t = np.arange(data_.shape[2]) * dt

x = pywt.downcoef('a', fz, w, level = 9)
t_x = np.linspace(t[0], t[-1], len(x))

dx = np.diff(x)
t_dx = t_x[1:]

dx_norm = dx / (np.std(dx))

fig, axs = plt.subplots(2, 1, sharex = False)

axs[0].plot(t, fz, linewidth = 0.8)
axs[1].plot(t_dx, dx_norm, linewidth = 0.8)
axs[1].axhline(0, color = 'k', linewidth = 0.8)
plt.show()


# %%
# Wavelenght Function

def find_edges(data, hole, level, distance, dt, w):

    fz = data[hole, 0]

    # Wavelet smoothing
    x = pywt.downcoef('a', fz, w, level=level)

    rat_dt = len(fz) / len(x)

    dx = np.diff(x)
    dx = dx / np.std(dx)

    # Edges - Ascending

    height = 1

    peaks_pos, _ = scipy.signal.find_peaks(
        dx,
        height = height,
        distance = distance
    )

    # Edges - Descending
    peaks_neg, _ = scipy.signal.find_peaks(
        -dx,
        height = height,
        distance = distance
    )

    # Get time stamps
    edges = np.sort(np.concatenate([peaks_pos, peaks_neg]))

    edge_times = edges * rat_dt * dt

    if len(edge_times) == 2:
        c1 = edge_times[0]
        c2 = edge_times[1]
        return(c1, c2)
    
    elif len(edge_times) == 3:
        c1 = ((edge_times[0] + edge_times[1]) * 0.5)
        c2 = ((edge_times[1] + edge_times[2]) * 0.5)
        return(c1, c2)
    elif len(edge_times) == 4:
        c1 = ((edge_times[0] + edge_times[1]) * 0.5)
        c2 = ((edge_times[2] + edge_times[3]) * 0.5)
        return(c1, c2)
    



# %%
# Get Plateaus midpoints
t = np.arange(data_.shape[2]) * dt
w = pywt.Wavelet('db2')
level = 9
fz = data_[1]
hole = 3

edge_times = find_edges(
    data_,
    w = w,
    hole=hole,
    level=9,
    distance=20,
    dt=dt
)

delta = 0.3
 

plt.figure()
plt.plot(t, data_[hole, 0])

for c in edge_times:
    plt.axvline(c, color='red', ls='--')          
    plt.axvline(c - delta, color='orange', ls=':') 
    plt.axvline(c + delta, color='orange', ls=':')  

plt.show()

# %%

# Get structured dataframe to extract signals in intervals
files = []

for i in range(2,6):
    files.extend(helpers.get_files(sensor='Kistler', tool=i))

data_, dt = helpers.clean_data(files, features= ['Fz'])

#Wevelet
w = pywt.Wavelet('db2')
centers = []
dt = dt
level = 9
distance = 20

# Metadata
tools = [2, 3, 4, 5]
df = []
mats  = [(1,0), (0,1), (0,1), (1,0)]


# Signal fragment

delta = 0.5 #seconds              
win = int(delta / dt) # samples    


df = []

for tool, mat_order in zip(tools, mats):

    files_t = helpers.get_files('Kistler', tool)
    data_t, dt = helpers.clean_data(files_t, ['Fz'])

    for h in range(data_t.shape[0]):

        y = data_t[h, 0, :]

        c1, c2 = find_edges(
                data=data_t,
                w=w,
                hole=h,
                level=level,
                distance=distance,
                dt=dt
            )

        centers = (c1, c2)
        m1, m2 = mat_order

        for c, m in zip(centers, (m1, m2)):

            idx_c = int(c // dt)
            segment = y[idx_c - win: idx_c]


            df.append({
                "tool_id": tool,
                "hole": h,
                "material": m,
                "Fz": segment
            })


#%%
# Extract features:

filt_pmts = [
    {'wp': 10, 'ws': 40, 'ftype': 'cheby1'},
    {'wp': [35, 45], 'ws': [30, 50], 'ftype': 'ellip'},
    {'wp': [136, 145], 'ws': [125, 149], 'ftype': 'ellip'},
    {'wp': [155, 165], 'ws': [151, 175], 'ftype': 'ellip'},
    {'wp': [282, 302], 'ws': [272, 312], 'ftype': 'ellip'},
    {'wp': [590, 610], 'ws': [580, 620], 'ftype': 'ellip'},
]
delays = [
    0,
    1310 // (5*4), # 40 Hz
    344 // (5*4), # 145 Hz
    327 // (5*4), # 155 Hz
    168 // (5*4), # 300 Hz
    84 // (5*4), # 600 Hz
]
max_delay = max(delays)


import numpy as np
import pandas as pd
import scipy.signal


def filtered_df(df, dt, filt_pmts, delays):

    max_delay = max(delays)
    dfs_out = []

    iterator = df

    for row in iterator:
        segment = np.asarray(row["Fz"], dtype=float)

      

        
        ft_segment = np.zeros((len(filt_pmts), len(segment) - max_delay), dtype=float)

        for i, pmt in enumerate(filt_pmts):
            system = scipy.signal.iirdesign(
                gpass=1,
                gstop=30,
                analog=False,
                output='sos',
                fs=1/dt,
                **pmt,
            )

            fdata = scipy.signal.sosfilt(system, segment)

            if i > 0:
                
                fdata = (
                    fdata[max_delay:] + 1j * fdata[max_delay - delays[i] : -delays[i]])
            else:
                fdata = fdata[max_delay:]

            fdata = np.abs(fdata)
            ft_segment[i, :] = fdata

        n_samples = ft_segment.shape[1]

        
        df_final = pd.DataFrame({
            "tool_id": row["tool_id"],
            "hole": row["hole"] + 1,
            "material": row["material"],
            "t": np.arange(n_samples) * dt,
            "filt_1": ft_segment[0, :],
            "filt_2": ft_segment[1, :],
            "filt_3": ft_segment[2, :],
            "filt_4": ft_segment[3, :],
            "filt_5": ft_segment[4, :],
            "filt_6": ft_segment[5, :],
        })

        dfs_out.append(df_final)

    if len(dfs_out) == 0:
        return pd.DataFrame(
            columns=[
                "tool_id", "hole", "material", "sample", "t",
                "filt_1", "filt_2", "filt_3", "filt_4", "filt_5", "filt_6"
            ]
        )

    df_filtered = pd.concat(dfs_out, ignore_index=True)
    return df_filtered

# %%

# Extract features:

filt_pmts = [
    {'wp': 10, 'ws': 40, 'ftype': 'cheby1'},
    {'wp': [35, 45], 'ws': [30, 50], 'ftype': 'ellip'},
    {'wp': [136, 145], 'ws': [125, 149], 'ftype': 'ellip'},
    {'wp': [155, 165], 'ws': [151, 175], 'ftype': 'ellip'},
    {'wp': [282, 302], 'ws': [272, 312], 'ftype': 'ellip'},
    {'wp': [590, 610], 'ws': [580, 620], 'ftype': 'ellip'},
]
delays = [
    0,
    1310 // (5*4), # 40 Hz
    344 // (5*4), # 145 Hz
    327 // (5*4), # 155 Hz
    168 // (5*4), # 300 Hz
    84 // (5*4), # 600 Hz
]
max_delay = max(delays)

df_filtered = filtered_df(df = df, dt = dt, filt_pmts = filt_pmts, delays = delays)
df_filtered = df_filtered.drop(columns= 't')

#%%
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# -----------------------------
# 1) Variables predictoras y target
# -----------------------------
feature_cols = [f"filt_{i}" for i in range(1, 7)]

X = df_filtered[feature_cols].copy()
y = df_filtered["material"].astype(int).copy()

# opcional: eliminar filas con NaN
mask = X.notna().all(axis=1) & y.notna()
X = X.loc[mask]
y = y.loc[mask]

# -----------------------------
# 2) Split train/test simple
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)
print("Proporción clase 1 train:", y_train.mean())
print("Proporción clase 1 test :", y_test.mean())

# -----------------------------
# 3) Entrenar Random Forest
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

rf.fit(X_train, y_train)

# -----------------------------
# 4) Predicciones
# -----------------------------
y_score = rf.predict_proba(X_test)[:, 1]
y_pred = rf.predict(X_test)

# -----------------------------
# 5) AUC
# -----------------------------
auc = roc_auc_score(y_test, y_score)
print(f"\nAUC test: {auc:.4f}")

print("\nReporte de clasificación:\n")
print(classification_report(y_test, y_pred, digits=4))

# -----------------------------
# 6) Curva ROC
# -----------------------------
fpr, tpr, thresholds = roc_curve(y_test, y_score)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos")
plt.title("Curva ROC - Random Forest")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 7) Importancia de variables
# -----------------------------
importances = pd.Series(
    rf.feature_importances_,
    index=feature_cols
).sort_values(ascending=False)

print("\nImportancia de variables:\n")
print(importances)

plt.figure(figsize=(6, 4))
importances.sort_values().plot(kind="barh")
plt.xlabel("Importancia")
plt.title("Importancia de variables - Random Forest")
plt.tight_layout()
plt.show()