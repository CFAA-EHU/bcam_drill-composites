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

hole = 18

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
hole = 10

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



#%%
# Prepare data for training models

def reduce_df(data, n_points=5):
    rows_out = []

    feature_cols = [f"filt_{i}" for i in range(1, 7)]

    for (tool_id, hole), g in data.groupby(["tool_id", "hole", "material"]):
        g = g.sort_values("t").reset_index(drop=True)

        n = len(g)
        if n == 0:
            continue

        # get index for get sample
        idx = np.linspace(0, n - 1, n_points, dtype=int)

        # 
        idx = np.unique(idx)

        sampled = g.iloc[idx].copy()
        sampled["sample_pos"] = np.arange(len(sampled))
        sampled["group_id"] = f"tool{tool_id}_hole{hole}"

        rows_out.append(sampled[[
            "tool_id", "hole", "material", "sample_pos", "t", *feature_cols, "group_id"
        ]])

    if not rows_out:
        return pd.DataFrame(columns=[
            "tool_id", "hole", "material", "sample_pos", "t",
            "filt_1", "filt_2", "filt_3", "filt_4", "filt_5", "filt_6",
            "group_id"
        ])

    df_model = pd.concat(rows_out, ignore_index=True)
    return df_model

df_model = reduce_df(data = df_filtered, n_points= 5)

df_model.drop(columns= ['sample_pos', 't', 'hole'])

#%%

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

feature_cols = [
    "filt_1", "filt_2", "filt_3",
    "filt_4", "filt_5", "filt_6",
    "tool_id"
]

X = df_model[feature_cols].copy()
y = df_model["material"].copy()


X = pd.get_dummies(X, columns=["tool_id"], drop_first=False)

cont_cols = ["filt_1", "filt_2", "filt_3", "filt_4", "filt_5", "filt_6"]
dummy_cols = [c for c in X.columns if c.startswith("tool_id_")]


X = X.astype(float)
y = y.astype(int)
y2 = pd.get_dummies(y, drop_first=False)
y2 = y2.astype(int)


scaler = StandardScaler()
X_scal = scaler.fit_transform(X[cont_cols])


pls = PLSRegression(n_components=6)
pls.fit(X_scal, y2)


#%%

import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt

# Scores y loadings
T = pls.x_scores_[:, :2]      # scores observaciones
P = pls.x_loadings_[:, :2]    # loadings X
Q = pls.y_loadings_[:, :2]    # loadings Y

# Escalado visual
scale_factor = np.max(np.abs(T)) / np.max(np.abs(P))
P_scaled = P * scale_factor
Q_scaled = Q * scale_factor

fig, ax = plt.subplots(figsize=(12, 6))

# -----------------------
# puntos por clase
# -----------------------
for cls in np.unique(y):
    mask = (y == cls)
    ax.scatter(
        T[mask, 0], T[mask, 1],
        alpha=0.5, s=30,
        label=f"material={cls}"
    )

# -----------------------
# flechas de X
# -----------------------
for i, var in enumerate(cont_cols):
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

# -----------------------
# flechas de Y (dos respuestas)
# -----------------------
y_labels = ['Aluminum', 'CPRF']   # por ejemplo [0, 1] o ['y1', 'y2']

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

# estética
ax.axhline(0, color="black", linewidth=0.6)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_xlabel("Component 1")
ax.set_ylabel("Component 2")
ax.set_title("PLS Biplot")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()



#%%

# Train 500 models

N_ITER = 500
TEST_SIZE = 0.2

results = []

for i in range(N_ITER):

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=i
    )

    scaler = StandardScaler()

    X_train_s = X_train.copy()
    X_test_s = X_test.copy()

    X_train_s.loc[:, cont_cols] = scaler.fit_transform(X_train[cont_cols])
    X_test_s.loc[:, cont_cols] = scaler.transform(X_test[cont_cols])

    
    # Modelos
    models = {}

    # Gradient Boosting 
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=i
    )
    gb.fit(X_train, y_train)
    models["GB"] = gb.predict_proba(X_test)[:, 1]

    # Random Forest 
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=i
    )
    rf.fit(X_train, y_train)
    models["RF"] = rf.predict_proba(X_test)[:, 1]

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

    # opcional: recortar a [0, 1] para interpretarlo como score/prob aproximada
    y_prob_pls = np.clip(y_prob_pls, 0, 1)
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

    # Métricas
    for name, y_prob in models.items():

        y_pred = (y_prob > 0.5).astype(int)

        results.append({
            "iter": i,
            "model": name,
            "auc": roc_auc_score(y_test, y_prob),
            "acc": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred)
        })

#%%
# Results
df_results = pd.DataFrame(results)

summary = df_results.groupby("model").agg(
    auc_mean=("auc", "mean"),
    auc_std=("auc", "std"),
    auc_q025=("auc", lambda x: x.quantile(0.025)),
    auc_q975=("auc", lambda x: x.quantile(0.975)),
    acc_mean=("acc", "mean"),
    acc_std=("acc", "std"),
    acc_q025 =('acc', lambda x: x.quantile(0.025)),
    acc_q095=('acc', lambda x: x.quantile(0.975)),
    f1_mean=("f1", "mean"),
    f1_std=("f1", "std"),
    f1_q025 =("f1", lambda x: x.quantile(0.025)),
    f1_q975 =("f1", lambda x: x.quantile(0.975))
).reset_index()

summary = summary.sort_values("auc_mean", ascending=False)

print(summary)



#%%
# Exploration using a GLM 
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler

#data
df_glm = df_model.copy()

# Asegurar tipos
df_glm["material"] = df_glm["material"].astype(int)
df_glm["tool_id"] = df_glm["tool_id"].astype("category")
df_glm["group_id"] = df_glm["group_id"].astype(str)

# Numeric
cont_cols = ["filt_1", "filt_2", "filt_3", "filt_4", "filt_5", "filt_6"]

# Scaling
scaler = StandardScaler()
df_glm[[f"z_{c}" for c in cont_cols]] = scaler.fit_transform(df_glm[cont_cols])


formula = "material ~ z_filt_1 + z_filt_2 + z_filt_3 + z_filt_4 + z_filt_5 + z_filt_6 + C(tool_id)"


res_naive = smf.glm(
    formula=formula,
    data=df_glm,
    family=sm.families.Binomial()
).fit()

print(res_naive.summary())
print("Converged:", res_naive.converged)
print(res_naive.bse)


print(res_naive.summary())