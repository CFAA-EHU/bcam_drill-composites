#%%
# Data exploration for a single drilled column
import os
import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %%
# ==== Load data ====
ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<test>\d+)_P\d+_C(?P<col>\d+)')

folder = os.path.join('data')
def get_files(sensor:str, tool:int, col:int = None):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == sensor]
    file = [f for f in file if ptrn.match(f).group('test') == str(tool)]
    if col is not None:
        file = [f for f in file if ptrn.match(f).group('col') == str(col)]
    else:
        file = sorted(file, key = lambda f: int(ptrn.match(f).group('col')))
    return file


# ic = columna inicial
# lc = ultima columna




#%%

df_k = pd.read_csv(
    os.path.join(folder, get_files('Kistler', 2)[0]))
df_k = df_k.drop(columns=['Archivo', 'Clasificacion'])


dt = df_k.loc[1, 't'] - df_k.loc[0, 't']
data = df_k.loc[(df_k['t'] > 42) & (df_k['t'] < 48), ['t', 'Fx', 'Fy', 'Fz']].copy()



#%% 
# Plot smooth EWA Fz

alpha = 0.2
data['Fz_ewma'] = data['Fz'].ewm(alpha=alpha).mean()

fig, ax = plt.subplots()
ax.plot(data['t'], data['Fz'], color = 'b', alpha = 0.25)
ax.plot(data['t'], data['Fz_ewma'], color = 'r', linewidth = 0.5)
plt.show()


# %%

#Get the statistics from different phases

def general_features(data, vars):
    features = {}
    for var in vars:
        features[f'{var}_mean'] = data[var].mean()
        features[f'{var}_std'] = data[var].std()
        features[f'{var}_min'] = data[var].min()
        features[f'{var}_max'] = data[var].max()
        features[f'{var}_rms'] = np.sqrt(np.mean(data[var]**2))
    return features


def window_features(data, vars, window):
    features = []
    n = len(data)

    for i in range(0 , n - window + 1, window):
        slice = data.iloc[i : i + window]
        feat = {}

        feat['t_start'] = slice['t'].iloc[0]
        feat['t_end'] = slice['t'].iloc[-1]

        for var in vars:
            x = slice[var]

            feat[f'{var}_mean'] = x.mean()
            feat[f'{var}_std'] = x.std()
            feat[f'{var}_max'] = x.max()
            feat[f'{var}_min'] = x.min()
            feat[f'{var}_range'] = x.max() - x.min()
            feat[f'{var}_rms'] = np.sqrt(np.mean(x**2))
            feat[f'{var}_slope'] = x.diff().mean()
        features.append(feat)

    return pd.DataFrame(features)
      

# %%

vars = ['Fx', 'Fy', 'Fz']
df_feat = window_features(data, vars, window= 500)
df_feat_small = window_features(data, vars, window= 100)


# %%
## Using mean filter
t_mean = (df_feat['t_start'] + df_feat['t_end']) * 0.5
fig, ax = plt.subplots()
ax.plot(t_mean, df_feat['Fz_mean'])
plt.show()

#%%
# Using an ad-hoc filter
import scipy.signal

# ==== Plot windows ====
win = scipy.signal.get_window(('tukey', 0.25), Nx=1024)
plt.plot(win)
plt.show()


# %%
# ==== Frequency filter (design) ====
cutoff = 20
numtaps = 2**9
b = scipy.signal.firwin(
    numtaps=numtaps,
    # width=0.2*cutoff,
    cutoff=cutoff,
    window=('kaiser', 1.),
    fs=1/dt,
)


#%%
k = 2
data_filt = scipy.signal.lfilter(
    b, [1], data, axis=0)

#%%
plt.plot(
    data_filt[numtaps//2:, k],
    label='Filtered')
plt.plot(data[:, k], label='Original')
plt.legend()
plt.show()

#%%

def cusum_detect(data, h, k, feature):
    
    data = data.copy()  
    
    data['delta'] = data[feature].diff(periods=1).fillna(0)

    pos = [0]
    neg = [0]

    alarm_pos = []
    alarm_neg = []

    for d in data['delta']:

        s_pos = max(0, pos[-1] + d - k)
        s_neg = min(0, neg[-1] + d + k)

        alarm_p = False
        alarm_n = False

        # Alarms
        if s_pos > h:
            alarm_p = True
            s_pos = 0

        if s_neg < -h:
            alarm_n = True
            s_neg = 0

        pos.append(s_pos)
        neg.append(s_neg)

        alarm_pos.append(alarm_p)
        alarm_neg.append(alarm_n)

   
    data['cusum_pos'] = pos[1:]
    data['cusum_neg'] = neg[1:]

    data['alarm_pos'] = alarm_pos
    data['alarm_neg'] = alarm_neg

    return data



#%%
from sklearn.preprocessing import StandardScaler, RobustScaler
scaler = RobustScaler()
vars = ['Fx', 'Fy', 'Fz']

df_full = scaler.fit_transform(df_lc[vars])

df_feat = pd.DataFrame(df_full, columns= vars)
df_feat['t'] = df_lc['t']

# Parámetros

k = 0.02     # drift permitido
h = 0.10     # threshold alarma
alpha = 0.8

features  = window_features(df_feat, vars, window= 500)
feature = 'Fz_mean' # interest feature

#Smoothing
features[f'EWA_Smooth_{feature}'] = features[feature].ewm(alpha = alpha).mean()


cusum = cusum_detect(data = features, feature= feature, h = h, k = k)


# %%

fig, ax = plt.subplots(figsize=(10,4))

ax.plot(cusum['t_start'], cusum[f'EWA_Smooth_{feature}'], label='Smooth_Fz_mean')
ax.scatter(
    cusum[cusum['alarm_pos']]['t_start'],
    cusum[cusum['alarm_pos']][f'EWA_Smooth_{feature}'],
    color='red',
    s=30,
    label='alarm +'
)

ax.scatter(
    cusum[cusum['alarm_neg']]['t_start'],
    cusum[cusum['alarm_neg']][f'EWA_Smooth_{feature}'],
    color='blue',
    s=30,
    label='alarm -'
)

ax.legend()
ax.set_title('CUSUM on Fz_mean')
plt.show()

# %%

# %%
