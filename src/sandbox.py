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

df_ic = pd.read_csv(
    os.path.join(folder, get_files('Kistler', 2)[0]))
df_lc = pd.read_csv(
    os.path.join(folder, get_files('Kistler', 3)[0]))

# Remove columns 'Archivo' and 'Clasificacion'
df_ic = df_ic.drop(columns=['Archivo', 'Clasificacion'])
df_lc = df_lc.drop(columns=['Archivo', 'Clasificacion'])

# %%
# Median scaling to data visualization

from sklearn.preprocessing import StandardScaler, RobustScaler
scaler = RobustScaler()

cols = ['Fx', 'Fy', 'Fz', 'Potencia blanco']

X_ic = df_ic[cols]
X_lc = df_lc[cols]

X_scaled_ic = scaler.fit_transform(X_ic)
X_scaled_lc = scaler.fit_transform(X_lc)

scaled_df_ic = pd.DataFrame(X_scaled_ic, columns = cols)
scaled_df_lc = pd.DataFrame(X_scaled_ic, columns = cols)
scaled_df_ic['t'] = df_ic['t']
scaled_df_lc['t'] = df_lc['t']

# Get aprox one hole

# Inicial col
df_filt_ic = scaled_df_ic[(scaled_df_ic['t'] > 20) & (scaled_df_ic['t'] < 25)]
df_raw_ic = df_ic[(df_ic['t'] >20) & (df_ic['t'] < 25)]


# Final col
df_filt_lc = scaled_df_lc[(scaled_df_lc['t'] > 20) & (scaled_df_lc['t'] < 25)].copy()
df_raw_lc = df_lc[(df_lc['t'] > 20) & (df_lc['t'] < 25)].copy()


#%% 
# First hole column

alpha = 0.05
df_raw_ic['Fz_ewma'] = df_raw_ic['Fz'].ewm(alpha=alpha).mean()

fig, ax = plt.subplots()
ax.plot(df_raw_ic['t'], df_raw_ic['Fz'], color = 'b', alpha = 0.25)
ax.plot(df_raw_ic['t'], df_raw_ic['Fz_ewma'], color = 'r', linewidth = 0.5)
plt.show()




#%%
# Last hole column

alpha = 0.02
df_filt_lc['Fz_ewma'] = df_filt_lc['Fz'].ewm(alpha=alpha).mean()


fig, ax = plt.subplots()
ax.plot(df_filt_lc['t'], df_filt_lc['Fz'], color = 'b', alpha = 0.25)
ax.plot(df_filt_lc['t'], df_filt_lc['Fz_ewma'], color = 'r', linewidth = 0.5)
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
df_feat = window_features(df_raw_ic, vars, window= 500)

# %%

t_mean = (df_feat['t_start'] + df_feat['t_end']) * 0.5

fig, ax = plt.subplots()
ax.plot(t_mean, df_feat['Fz_mean'])
plt.show()

# %%
