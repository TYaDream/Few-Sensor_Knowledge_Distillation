"""Load the public experiment inputs and reproduce the archived transformations."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'


def load_spec(task, seed):
    specs = json.loads((ROOT / 'configs/tasks.json').read_text(encoding='utf-8'))
    return specs[f'{task}_{seed}']


def public_classification(seed):
    source = DATA / 'public/x_data.npy'
    if source.is_file():
        signals = np.load(source, mmap_mode='r')
    else:
        with gzip.open(source.with_suffix('.npy.gz'), 'rb') as stream:
            signals = np.load(stream)
    labels = np.load(DATA / 'public/y_data.npy')
    with np.load(DATA / 'splits/classification' / f'{seed}.npz') as saved:
        split = {key: saved[key] for key in ('train', 'val', 'test')}
    return signals, labels, split


def public_regression(scenario, seed):
    folder = DATA / 'splits/regression' / scenario / str(seed)
    with np.load(folder / 'split.npz') as saved:
        starts = saved['starts']
        split = {key: saved[key] for key in ('train', 'val', 'test')}
    meta = json.loads((folder / 'data.json').read_text(encoding='utf-8'))
    frame = pd.read_csv(DATA / 'public' / f'ethylene_{scenario}_averaged.csv').iloc[::meta['downsample']]
    channels = frame[[f'Sensor_Group_{i}' for i in range(1, 5)]].to_numpy(dtype=np.float32)
    targets = frame[meta['target_columns']].to_numpy(dtype=np.float32)
    length = meta['length']
    train_starts = starts[split['train']]
    coverage = np.bincount(train_starts, minlength=len(frame) + 1)
    coverage -= np.bincount(train_starts + length, minlength=len(frame) + 1)
    training_points = channels[coverage.cumsum()[:-1] > 0]
    center = training_points.mean(0)
    scale = training_points.std(0).clip(1e-6)
    np.testing.assert_allclose(center, meta['input_mean'], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(scale, meta['input_std'], atol=1e-6, rtol=1e-6)
    waves = np.lib.stride_tricks.sliding_window_view((channels - center) / scale, length, axis=0)
    labels = targets[starts + length - 1] / np.asarray(meta['target_scales'], dtype=np.float32)
    return waves, labels, split


def load_data(spec):
    if spec['dataset'] == 'classification':
        return public_classification(spec['seed'])
    return public_regression(spec['scenario'], spec['seed'])


def get_batch(dataset, spec, rows, device, teacher=False):
    raw, y, _ = dataset
    if spec['dataset'] == 'classification' and not teacher:
        channel = spec['channel']
        values = raw[rows, channel:channel + 1]
    else:
        values = raw[rows]
    inputs = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(device)
    labels = torch.from_numpy(np.ascontiguousarray(y[rows])).to(device)
    return inputs, labels
