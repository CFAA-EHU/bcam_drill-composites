# %%
# ==== Import packages ====
import os
import re
import json
import helper as helpers


import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt

# %%
# ==== Helper functions ====
ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<tool>\d+)_P\d+_C(?P<col>\d+)')

folder = os.path.join('data', 'raw')
def get_files(sensor:str, tool:int, col:int = None):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == sensor]
    file = [f for f in file if ptrn.match(f).group('tool') == str(tool)]
    if col is not None:
        file = [f for f in file if ptrn.match(f).group('col') == str(col)]
    else:
        file = sorted(file, key = lambda f: int(ptrn.match(f).group('col')))
    return file



def clean_data(files : str|list[str], features: list[str]):
    if isinstance(files, str):
        files = [files]
        files = sorted(files, key = lambda f: int(ptrn.match(f).group('col')))

    # Get metadata in data/preprocessed/segmentation.json
    segs_dir = os.path.join('data', 'preprocessed')
    with open(os.path.join(segs_dir, 'segmentation.json'), 'r') as sf:
        segs = json.load(sf)

    f = files[0]
    df = pd.read_csv(os.path.join(folder, f))
    df = df[['t', features[0]]]
    dt = df.loc[1, 't'] - df.loc[0, 't']
    
    key_ = f.replace('Acc', 'Kistler')

    segs_f = segs[key_]


    Ii = segs_f['init_times'][0], segs_f['end_times'][0]
    ns = df.loc[(df['t']>Ii[0]) & (df['t']<Ii[1])].shape[0]

    data = []
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        key_ = f.replace('Acc', 'Kistler')
        segs_f = segs[key_]

        holes = []
        for ti in segs_f['init_times']:
            seg = df.loc[df['t']>ti, features].values[:ns]
            holes.append(seg)
        holes = np.array(holes)
        data.append(holes)
    data = np.concatenate(data, axis=0)

    data = np.transpose(data, (0, 2, 1))

    return data, dt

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
tool = 2
features = ['Fx', 'Fy', 'Fz', 'Potencia blanco']
data_file = get_files('Kistler', tool)
data, dt = clean_data(data_file, features)
id_holes = np.arange(0, 152, 50)
dt_f = dt

data_ = data[id_holes, 3, :]

# %%
# === Plot in time =====
fig, axs = plt.subplots()
fig.suptitle(f'Tool {tool}')

axs.plot(
    np.arange(data_.shape[1])*dt,
    data_.T,
    label=[f'Hole {h}' for h in id_holes])

axs.legend()
axs.set_xlabel('Time (s)')
axs.set_ylabel('Fz')
axs.set_xlim(1.5, 6.)

plt.show()
# %%
# Frequency spectrum for force data 
fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool}')

ni, nf = int(25e3), int(29e3)
id_holes = np.arange(0, 152, 50)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)

axs[1].set_title('CFRP')
ni, nf = int(36e3), int(40e3)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_[:, ni:nf], axis=1)).T*dt,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 8)

plt.show()
# %%
# ==== Load acceleration data ====
tool = 2
features = ['Aceleracion_x', 'Aceleracion_y', 'Aceleracion_z']
data_file = get_files('Acc', tool)
data, dt = clean_data(data_file, features)
id_holes = np.arange(0, 152, 50)
dt_a = dt
feat_idx = 2
data_ = data[id_holes, feat_idx , :]

# %%
# === Plot in time =====
fig, axs = plt.subplots()
fig.suptitle(f'Tool {tool}')

axs.plot(
    np.arange(data_.shape[1])*dt,
    data_.T,
    label=[f'Hole {h}' for h in id_holes])

axs.legend()
axs.set_xlabel('Time (s)')
axs.set_ylabel('Acc_g')
axs.set_xlim(1.5, 6.)
plt.show()

# %%
# Frequency spectrum for force data 
factor = dt_f/dt_a

fig, axs = plt.subplots(
    nrows=2, sharex=True, sharey=True, figsize=(8, 8))
fig.suptitle(f'Tool {tool} - {features[feat_idx]}')

ni, nf = int(25e3 * factor), int(29e3 * factor)
id_holes = np.arange(0, 152, 50)
freqs = np.fft.rfftfreq(nf-ni, dt)

axs[0].set_title('Aluminum')
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_[:, ni:nf], axis=1)).T*dt,
    label=[f'Hole {h}' for h in id_holes],
)

axs[1].set_title('CFRP')
ni, nf = int(36e3 * factor), int(40e3 * factor)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_[:, ni:nf], axis=1)).T*dt,
)
axs[1].set_xlabel('Frequency (kHz)')
axs[0].set_ylabel('Magnitude FFT')
axs[1].set_ylabel('Magnitude FFT')

axs[0].legend()
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 0.1)


plt.show()
# %%

files_ = helpers.get_files('Kistler', 3)
feature = ['Fz']

# df = []
# for f in files_:
#     dfs = pd.read_csv(os.path.join('data', 'raw', f))
#     df.append(dfs)


df_ , dt = helpers.clean_data(files_, feature)
#df_ = pd.concat(df, ignore_index= True)

#%%
plt.figure(figsize=(10,5))

for i in range(1, 4):
    t = df[i]['t'].values
    y = df[i][feature].values
    
    dy = np.diff(y)
    t_mid = t[1:]
    
    plt.plot(t_mid, dy, alpha=0.9)

plt.xlabel('t')
plt.ylabel('dFz')
plt.show()

# %%
h = np.arange(0, 100, 50)
plt.plot(df_[h, 0].T)
plt.show()

# %%
