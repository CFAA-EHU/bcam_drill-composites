#%%

# Data exploration for a single drilled column
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



# %%
# Load Data for cutting forces
cd = os.getcwd()
folder = os.path.join(cd, 'data')
file = os.listdir(folder)

df_ic = pd.read_csv(os.path.join(folder, file[0]))
df_lc = pd.read_csv(os.path.join(folder, file[3]))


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
