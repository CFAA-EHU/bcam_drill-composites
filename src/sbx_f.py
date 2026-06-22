# Data exploration for a single drilled column
# %%
# ==== Import packages ====
import os
import re
import json

import pandas as pd
import numpy as np
import scipy
import pywt
import matplotlib.pyplot as plt

# %%
# ==== Synthetic 2D dataset (balanced, easy linear separation) ====
def make_gaussian_mixture_2d(
    n_per_class: int = 600,
    random_state: int = 1234,
):
    """Generate two balanced 2D classes from multiple Gaussian centers.

    Returns:
        X: shape (2*n_per_class, 2)
        y: shape (2*n_per_class,) with labels {0, 1}
    """
    rng = np.random.default_rng(random_state)

    # Centers are split by x=0, making the classes linearly separable.
    centers_0 = np.array([
        [-3.0, -2.0],
        [-2.5,  1.8],
        [-1.5, -0.2],
    ])
    centers_1 = np.array([
        [1.6, -1.7],
        [2.6,  2.0],
        [3.1,  0.1],
    ])

    std_0 = np.array([0.35, 0.40, 0.30])
    std_1 = np.array([0.35, 0.40, 0.30])

    k0 = centers_0.shape[0]
    k1 = centers_1.shape[0]
    n0 = np.full(k0, n_per_class // k0)
    n1 = np.full(k1, n_per_class // k1)
    n0[:n_per_class % k0] += 1
    n1[:n_per_class % k1] += 1

    X0 = np.vstack([
        rng.normal(loc=mu, scale=s, size=(n, 2))
        for mu, s, n in zip(centers_0, std_0, n0)
    ])
    X1 = np.vstack([
        rng.normal(loc=mu, scale=s, size=(n, 2))
        for mu, s, n in zip(centers_1, std_1, n1)
    ])

    y0 = np.zeros(X0.shape[0], dtype=int)
    y1 = np.ones(X1.shape[0], dtype=int)

    X = np.vstack([X0, X1])
    y = np.concatenate([y0, y1])

    perm = rng.permutation(X.shape[0])
    X = X[perm]
    y = y[perm]
    return X, y


X_syn, y_syn = make_gaussian_mixture_2d(n_per_class=700, random_state=42)

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X_syn[y_syn == 0, 0], X_syn[y_syn == 0, 1], s=14, alpha=0.7, label='Class 0')
ax.scatter(X_syn[y_syn == 1, 0], X_syn[y_syn == 1, 1], s=14, alpha=0.7, label='Class 1')

# Reference linear separator.
ax.axvline(0.0, color='k', linestyle='--', linewidth=1.2, label='x = 0')

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_title('Synthetic 2D dataset (balanced classes, Gaussian mixtures)')
ax.legend()
ax.grid(alpha=0.2)
plt.show()

# %%
def lk(r, theta, b, data):
    assert r > 0, "r must be positive"
    assert -np.pi <= theta <= np.pi, "theta must be in [0, 2*pi]"

    X, y = data
    w = np.array([np.cos(theta), np.sin(theta)]) / r
    sigma = scipy.special.expit(w@X.T + b)
    sigma = np.mean(np.log(sigma[y == 1]) + np.log(1 - sigma[y == 0]))
    return sigma

# %%
# Surface plot of (r, theta) -> lk(r, theta, 0, (X_syn, y_syn)).
r_vals = np.linspace(0., 10.0, 500)
theta_vals = np.linspace(-np.pi/8, np.pi/8, 300)
R, Theta = np.meshgrid(r_vals, theta_vals, indexing='xy')
Z = np.full_like(R, np.nan, dtype=float)

for i, theta in enumerate(theta_vals):
    for j, r in enumerate(r_vals):
        if r > 0.0:
            Z[i, j] = lk(r, theta, 0.0, (X_syn, y_syn))

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(R, Theta, Z, cmap='viridis', linewidth=0, antialiased=True)
ax.set_xlabel('r')
ax.set_ylabel('theta (rad)')
ax.set_zlabel('lk')
ax.set_title('Surface: lk(r, theta, 0, (X_syn, y_syn))')
fig.colorbar(surf, ax=ax, shrink=0.75, pad=0.1, label='lk')
plt.show()

# %%
theta_vals = np.linspace(-0.1*np.pi, 0.1*np.pi, 400)

plt.plot(theta_vals, [lk(100., theta, 0.0, (X_syn, y_syn)) for theta in theta_vals])
plt.xlabel('theta (rad)')
plt.ylabel('lk')
plt.grid(alpha=0.2)
plt.show()

# %%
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


# This function assumes that the files come sorted. <- solved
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
    segs_f = segs[f]
    Ii = segs_f['init_times'][0], segs_f['end_times'][0]
    ns = df.loc[(df['t']>Ii[0]) & (df['t']<Ii[1])].shape[0]

    data = []
    for f in files:
        df = pd.read_csv(
            os.path.join(folder, f))
        df = df[['t'] + features]
        segs_f = segs[f]

        holes = []
        for ti in segs_f['init_times']:
            seg = df.loc[df['t']>ti, features].values[:ns]
            holes.append(seg)
        holes = np.array(holes)
        data.append(holes)
    data = np.concatenate(data, axis=0)

    data = np.transpose(data, (0, 2, 1))

  
    return data, dt

# %%
# ==== Test segmentation ====
data_file = get_files('Kistler', 3)
features = ['Fz']
data, dt = clean_data(data_file, features)

# t = np.arange(data.shape[2]) * dt
# for h in range(data.shape[0]):
#     plt.plot(t, data[h, 3, :], alpha=0.2)

# plt.show()

# %%
# ==== Design filter: part I ====
wp = [155, 165]
ws = [151, 175]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='ba',
    fs=1/dt,
)

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

w, h = scipy.signal.freqz(*system, worN=2**12, fs=1/dt)
axs.plot(w, np.abs(h))
axs.set_ylabel('Magnitude', color='b')

w, gd = scipy.signal.group_delay(system, w=2**11, fs=1/dt)
axst.plot(w, gd, 'r')
axst.set_ylabel('Group delay (samples)', color='r')

axs.set_xlim(30, 50)

plt.show()

# %%
# ==== Design filter: part II ====
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

x = np.zeros(2**13)
L = 1
x[:L] = 1/(L*dt)
fx = scipy.signal.sosfilt(system, x)

fig, axs = plt.subplots(ncols=1)

# ax.plot(x, label='Original')
axs.plot(fx[1:], label='Filtered')
axs.legend()
axs.set_xlim(0, None)

plt.show()


# %%
# ==== Filter data ====
wp = 10
ws = 40
gpass = 1
gstop = 30
ftype = 'cheby1'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

axs.plot(data[0, 0, :], label='Original')
axs.plot(fdata[0, 0, :], label='Filtered')
axs.legend()

axst.plot(np.diff(fdata[0, 0, :], n=1)**2, 'r', label='d Filtered')
axst.legend()

plt.show()

# %%
# ===== Frequency: 145 Hz =====
wp = [136, 145]
ws = [125, 149]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)
delay = 344 // (5*4)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 150
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%
# ===== Frequency: 155 Hz =====
wp = [155, 165]
ws = [151, 175]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)
delay = 327 // (5*4)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 150
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%
# ===== Frequency: 40 Hz =====
wp = [35, 45]
ws = [30, 50]
gpass = 1
gstop = 30
ftype = 'ellip'
system = scipy.signal.iirdesign(
    wp=wp,
    ws=ws,
    gpass=gpass,
    gstop=gstop,
    ftype=ftype,
    analog=False,
    output='sos',
    fs=1/dt,
)

fdata = scipy.signal.sosfilt(system, data)
delay = 1310//(4*5)
fdata = fdata[..., delay:] + 1j*fdata[..., :-delay]

fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

hole = 150
axst.plot(
    data[hole, 0, delay:], label='Original', color='b', alpha=0.3)
axs.plot(
    np.abs(fdata[hole, 0, :]), label='Filtered', color='r')
axst.set_ylabel('Original', color='b')
axs.set_ylabel('Filtered', color='r')

plt.show()

# %%

# 1. Choose a built-in discrete wavelet
wavelet = pywt.Wavelet('db3')

# 2. Compute the scaling function (phi) and mother wavelet (psi) at refinement level 5
phi, psi, x = wavelet.wavefun(level=5)

# 3. Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(x, phi, 'b')
ax1.set_title('Scaling Function (phi)')

ax2.plot(x, psi, 'r')
ax2.set_title('Wavelet Function (psi)')

plt.show()

# %%
w = pywt.Wavelet('db2')
level = 9
coeffs = pywt.wavedec(data, w, level=level, axis=0)

# %%
fig, axs = plt.subplots()
k = 0
axs.set_title(f'Level {k}/{level}')
axs.plot(
    coeffs[k][:, 2:],
    # label=['x', 'y'],
)
axs.legend()
plt.show()

# %%
# === Plots ====
# Time series
plt.plot(
    data[0, 0],
    # label=['x', 'y', 'z'],
)
plt.legend()
plt.show()


# Frequency spectrum
id_holes = np.arange(2, 151, 30)
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)
# ni, nf = int(24e3), int(30e3)
ni, nf = int(19e3), int(23e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
# ni, nf = int(34e3), int(42e3)
ni, nf = int(32e3), int(36e3)
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data[id_holes, 0, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')
# Log scale in y
# axs.set_yscale('log')
axs[0].legend()
axs[1].legend()
axs[1].set_xlim(0, None)
axs[1].set_ylim(0, None)
plt.show()


# Spectrogram
nperseg = 512
noverlap = nperseg//2 + nperseg//4 + nperseg//8
f, t, Sxx = scipy.signal.spectrogram(
    data[140, 2],
    fs=1/dt,
    window=('tukey', 0.25),
    nperseg=nperseg,
    noverlap=noverlap,
    axis=0,
    mode='psd',
)
plt.pcolormesh(
    t, f/1000, np.log2(Sxx), shading='gouraud')
plt.ylabel('Frequency [kHz]')
plt.xlabel('Time [s]')
plt.show()



# %%
# ==== Plot windows ====
win = scipy.signal.get_window(('tukey', 0.25), Nx=1024)
plt.plot(win)
plt.show()

# %%
numtaps = 2**10+1
cutoff = 20
b = scipy.signal.firls(
    numtaps=numtaps,
    bands=[0, 0.6*cutoff, 1.4*cutoff, 0.5/dt],
    desired=[1, 1, 0, 0],
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()

# %%
# ==== Frequency filter (design) ====
cutoff = np.array([590, 610])
numtaps = 2**9
b = scipy.signal.firwin(
    numtaps=numtaps,
    # width=0.1*cutoff,
    cutoff=cutoff,
    window=('kaiser', 5.),
    pass_zero=False,
    fs=1/dt,
)
w, h = scipy.signal.freqz(
    b, 1, worN=np.linspace(0, 4*cutoff, 512), fs=1/dt)
plt.plot(w, np.abs(h))
plt.show()


# %%
hole = 2
data_filt = scipy.signal.lfilter(
    b, [1], data, axis=1)
plt.plot(data[hole], label='Original', alpha=0.5)
# plt.plot(
#     (np.diff(data_filt[hole, numtaps//2:], n=1))**2/dt,
#     label='diff. Filtered')
plt.plot(
    (data_filt[hole, numtaps//2:])**2,
    label='Filtered')
plt.legend()
plt.show()


# %%



# %%
# === Old stuff ====
# # %%
# fig, axs = plt.subplots()

# nrm = np.linalg.norm(np.diff(coeffs, n=1), ord=3)
# axs.plot(
#     (np.diff(coeffs, n=1)/nrm)**3,
# )
# axs.scatter(peaks, x[peaks], color='red')
# # axs.legend()
# plt.show()

# # %%
# fig, axs = plt.subplots()

# axs.plot(
#     np.arange(df['Fz'].shape[0])*dt,
#     df['Fz'],
# )
# axs.scatter(peaks*rat_dt*dt, np.zeros_like(peaks), color='red')
# # axs.legend()
# plt.show()

# # %%
# fig, axs = plt.subplots()

# axs.plot(
#     np.arange(df['Fz'].shape[0])*dt,
#     df['Fz'],
#     alpha=0.5,
# )
# axs.scatter(init_times, np.zeros_like(init_times), color='red')
# axs.scatter(last_times, np.zeros_like(last_times), color='green')
# # axs.legend()
# plt.show()

# ==== OTHER STUFF ====
# %%
stan_model.sample(
    data=data,
    iter_warmup=1000,
    iter_sampling=1000,
    output_dir=os.path.join('src', 'stan_output'),
    chains=2,
)

# %%
# Get list of samples in the output directory
output_dir = os.path.join('src', 'stan_output')
model = cmdstanpy.from_csv(output_dir)

# Load the samples into an ArviZ DataTree
idata = az.from_cmdstanpy(model)

# %%
beta = az.extract(idata, var_names=['beta', 'bias'], num_samples=100)
beta_ = beta['beta'].to_numpy()
bias_ = beta['bias'].to_numpy()
del beta

X_proj = np.mean(X@beta_ + bias_, axis=1)
sigmoid = scipy.special.expit
fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

# Plot histogram of projections for each class
axs.hist(X_proj[y == 0], bins=30, label='Aluminum')
axs.hist(X_proj[y == 1], bins=30, label='CPRF')

axs.legend()
axs.set_xlabel('Projection onto SVM coefficients')
plt.show()

# %%
az.plot_pair(
    idata,
    var_names=['beta', 'trans'],
    coords={'beta_dim_0': [3, 4, 5]},
    visuals={'divergence': True},
)
plt.show()

# %%
model = LinearSVC(
    C=1.,
    fit_intercept=True,
)
model.fit(X, y)

# %%
coefs = model.coef_[0]
# Project X to coefs
X_proj = X @ coefs

# Plot histogram of projections for each class
plt.hist(
    X_proj[y == 0], bins=30,
    label='Aluminum', alpha=0.5)
plt.hist(
    X_proj[y == 1], bins=30,
    label='CPRF', alpha=0.5)
plt.legend()
plt.xlabel('Projection onto SVM coefficients')
plt.show()

# %%
# === Plot projection in time ===
# Project ft_data to coefs
nh, nf, nt = ft_data.shape
ft_data_ = sc.transform(ft_data.transpose(0, 2, 1).reshape(-1, nf))
ft_data_ = ft_data_.reshape(nh, nt, nf).transpose(0, 2, 1)
ft_data_proj = np.einsum('ijk,j->ik', ft_data_, coefs)

h = 114
plt.plot(ft_data_proj[h].T, label='svc')
plt.plot((3e1)*np.diff(ft_data[h, 0], n=1)**2+0.12, label='mean')
plt.xlabel('Time samples')
plt.ylabel('Projection onto SVM coefficients')
plt.legend()
plt.show()

# %%
# === Plot features ===
fig, axs = plt.subplots(ncols=1)
axst = axs.twinx()

tool = 5
h = np.array([103])
axs.plot(ft_data_tools[tool][h, 0].T, label='ft 0', color='b')
axst.plot(ft_data_tools[tool][h, 2].T, label='ft 1', color='r')
axs.set_ylabel('ft 0', color='b')
axst.set_ylabel('ft 1', color='r')
# axs.legend()
axs.set_xlim(0, None)
plt.show()

# %%
# === Plots ====
tool = 2
h = np.arange(0, 150, 30)
# Time series
plt.plot(
    data_tools[tool][h].T,
    # label=['x', 'y', 'z'],
)
plt.legend()
plt.show()

# %%
# Frequency spectrum
tool = 5
id_holes = np.array([1])
fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)

ni, nf = helper.cuts_[(tool, 'a')]
axs[0].set_title('Aluminum')
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[0].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][id_holes, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)

axs[1].set_title('CPRF')
ni, nf = helper.cuts_[(tool, 'c')]
freqs = np.fft.rfftfreq(nf-ni, dt)
axs[1].plot(
    freqs/1000,
    np.abs(np.fft.rfft(data_tools[tool][id_holes, ni:nf], axis=1)).T,
    label=id_holes,
    # label=['x', 'y', 'z']
)
axs[1].set_xlabel('Frequency (kHz)')
# Log scale in y
# axs.set_yscale('log')
axs[0].legend()
axs[1].legend()
axs[1].set_xlim(0, None)
axs[1].set_ylim(0, None)
plt.show()

# %%
# Plot inverse gamma distribution
x = np.linspace(0, 2, 500)
y = scipy.stats.invgamma.pdf(x, a=1.5, scale=0.5)
plt.plot(x, y)
plt.show()

# %%