#!/usr/bin/env python3

# ==== Import packages ====
import os
import re
import json
import sys

import pandas as pd
import numpy as np
import scipy
import pywt


# -1 finds last point.
# 1 finds first point.
order_mat = {2: -1, 3: 1, 4: 1, 5:-1} # Order of materials.

ptrn = re.compile(
    r'OSG_(?P<sensor>Acc|Kistler)_T(?P<tool>\d+)_P\d+_C(?P<col>\d+)')
def get_tool(file : str):
    if ptrn.match(file) is None:
        raise ValueError(f'File {file} does not match pattern.')
    else:
        return int(ptrn.match(file).group('tool'))

w = pywt.Wavelet('db2')
level = 9
def find_end_times(file : str):
    tool = get_tool(file)
    df = pd.read_csv(
        os.path.join(folder, file))
    dt = df.loc[1, 't'] - df.loc[0, 't']
    df = df[['Fz']]

    # Compute wl coefficients.
    x = pywt.downcoef('a', df['Fz'].values, w, level=level)
    rat_dt = df['Fz'].shape[0]/x.shape[0]
    # Derivative of x.
    x = np.diff(x, n=1)
    nrm = np.linalg.norm(x, ord=3)
    x = (x/nrm)**3

    peaks, _ = scipy.signal.find_peaks(
        order_mat[tool]*x, height=2.5e-3, distance=20)

    peaks = peaks*rat_dt*dt

    width = 3. # Drilling interval in seconds.
    mid_time = peaks + order_mat[tool]*(width/2)
    init_times = mid_time - width
    end_times = mid_time + width
    return init_times, end_times


def output(folder : str):
    file = os.listdir(folder)
    file = [f for f in file if ptrn.match(f)]
    file = [f for f in file if ptrn.match(f).group('sensor') == 'Kistler']
    if len(file) == 0:
        raise ValueError(f'No files found in folder {folder}.')

    # Sort files first by tool, then by column.
    def sort_key(f):
        match = ptrn.match(f)
        tool = int(match.group('tool'))
        col = int(match.group('col'))
        return (tool, col)
    file = sorted(
        file,
        key = sort_key
    )

    out_dir = os.path.join('data', 'preprocessed')
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    out_file = os.path.join(out_dir, 'segmentation.json')
    results = {}
    for i, f in enumerate(file):
        if i > 5:
            break
        n_files = len(file)
        print(f'({i+1}/{n_files}): Processing file {f}...')
        init_times, end_times = find_end_times(f)
        results[f] = {
            'init_times': [round(t, 5) for t in init_times.tolist()],
            'end_times': [round(t, 5) for t in end_times.tolist()],
        }

    with open(out_file, 'w') as f_out:
        json.dump(results, f_out)


if __name__ == '__main__':
    folder = sys.argv[1]
    # Check folder exists.
    if not os.path.exists(folder):
        raise ValueError(f'Folder {folder} does not exist.')
    output(folder)
