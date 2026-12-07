"""Train-only preprocessing and exact-time cohorts for the manuscript tasks."""
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from Training import Config, TrafficPreprocessor
from .config import EXPECTED_ROWS, REMOVED, SPLITS, TARGETS
from .io import dump, new_output, sha
from ._backends.neighbors import contiguous_previous, lag_context, partial_context

def dense(numeric, categorical, cards):
    """Frozen baseline one-hot encoding; unknown categories (-1) give zero blocks."""
    result = np.zeros((len(numeric), numeric.shape[1] + sum(cards)), np.float32)
    result[:, :numeric.shape[1]] = numeric
    offset = numeric.shape[1]
    for i, size in enumerate(cards):
        ids = categorical[:, i]
        if (ids >= size).any() or (ids < -1).any():
            raise ValueError('Category outside training vocabulary')
        valid = ids >= 0
        result[np.flatnonzero(valid), offset + ids[valid]] = 1
        offset += size
    return result

def load_frame(path):
    frame = pd.read_pickle(path).copy()
    required = set(Config.NUM_FEATURES + Config.CAT_FEATURES + ['Link_ID', 'Time', 'Speed'])
    if required - set(frame.columns):
        raise ValueError('Missing columns: ' + ', '.join(sorted(required - set(frame.columns))))
    frame['Time'] = pd.to_datetime(frame.Time, errors='raise')
    if frame.Time.dt.tz is not None or frame[['Link_ID', 'Time']].isna().any().any():
        raise ValueError('Require complete identifiers and the original naive local timestamps')
    if frame.duplicated(['Link_ID', 'Time']).any():
        raise ValueError('Duplicate link/time observations')
    values = frame[list(dict.fromkeys(Config.NUM_FEATURES + ['Speed']))].to_numpy(float)
    if not np.isfinite(values).all() or (frame.Length <= 0).any():
        raise ValueError('Nonfinite predictors or nonpositive lengths')
    if (frame[['Speed', 'Flow', 'Density']].to_numpy() < 0).any():
        raise ValueError('Negative traffic states')
    return frame

def future_indices(links, times, origins, offsets):
    """Locate exact focal labels; never treat the next stored row as the next bin."""
    links = np.asarray(links)
    times = np.asarray(times).astype('datetime64[ns]')
    result = origins[:, None] + np.asarray(offsets)[None, :]
    safe = np.minimum(result, len(times) - 1)
    valid = (result < len(times)) & (links[safe] == links[origins, None]) & (times[safe] == times[origins, None] + np.asarray(offsets)[None, :] * np.timedelta64(5, 'm'))
    return (safe, valid.all(axis=1))

def prepare(learning, la_test, output, orange=None, sd=None, graph=None, baseline_preprocessor=None):
    output = new_output(output)
    edges = None
    if graph is not None:
        raw = json.loads(Path(graph).read_text())
        edges = raw['true_edges'] if isinstance(raw, dict) else raw
    processor = None
    baseline = None
    if baseline_preprocessor is not None:
        with Path(baseline_preprocessor).open('rb') as stream:
            baseline = pickle.load(stream)
        if list(baseline.transformers_[0][2]) != Config.NUM_FEATURES or list(baseline.transformers_[1][2]) != Config.CAT_FEATURES:
            raise ValueError('Saved baseline preprocessor has a different feature schema')
    ready = dict(splits={}, sources={}, numerical=Config.NUM_FEATURES, categorical=Config.CAT_FEATURES, graph_sha256=sha(graph) if graph else None, baseline_preprocessor_sha256=sha(baseline_preprocessor) if baseline else None)
    sources = [(learning, ('train', 'validation')), (la_test, ('LA',))]
    sources += [(p, (name,)) for name, p in [('Orange', orange), ('SD', sd)] if p is not None]
    try:
        for source, splits in sources:
            ready['sources'][Path(source).name] = sha(source)
            raw = load_frame(source)
            for split in splits:
                frame = raw.loc[raw.Time.between(*SPLITS[split])].sort_values(['Link_ID', 'Time']).reset_index(drop=True)
                if frame.empty:
                    raise ValueError('Empty chronological split: ' + split)
                if len(frame) != EXPECTED_ROWS[split]:
                    raise ValueError(f'{split}: expected {EXPECTED_ROWS[split]} rows, got {len(frame)}')
                if split == 'train':
                    processor = TrafficPreprocessor(Config.CAT_FEATURES, Config.NUM_FEATURES)
                    processor.fit(frame)
                    with (output / 'preprocessor.pkl').open('wb') as stream:
                        pickle.dump(processor, stream)
                    ready['cardinalities'] = processor.cat_cardinalities
                    ready['speed_scaling'] = dict(mean=float(frame.Speed.mean()), scale=float(frame.Speed.std(ddof=0)) or 1.0)
                    if baseline is None:
                        baseline = ColumnTransformer([('num', StandardScaler(), Config.NUM_FEATURES), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), Config.CAT_FEATURES)])
                        baseline.fit(frame)
                    with (output / 'baseline_preprocessor.pkl').open('wb') as stream:
                        pickle.dump(baseline, stream)
                    if baseline:
                        ready['baseline_cards'] = [len(v) for v in baseline.named_transformers_['cat'].categories_]
                folder = output / split
                folder.mkdir()
                n = len(frame)
                num = open_memmap(folder / 'num.npy', mode='w+', dtype=np.float32, shape=(n, len(Config.NUM_FEATURES)))
                cat = open_memmap(folder / 'cat.npy', mode='w+', dtype=np.int64, shape=(n, len(Config.CAT_FEATURES)))
                if baseline:
                    bnum = open_memmap(folder / 'baseline_num.npy', mode='w+', dtype=np.float32, shape=num.shape)
                    bcat = open_memmap(folder / 'baseline_cat.npy', mode='w+', dtype=np.int16, shape=cat.shape)
                for first in range(0, n, 65536):
                    stop = min(first + 65536, n)
                    part = frame.iloc[first:stop]
                    cat[first:stop], num[first:stop], _ = processor.transform(part)
                    if baseline:
                        bnum[first:stop] = baseline.named_transformers_['num'].transform(part[Config.NUM_FEATURES])
                        bcat[first:stop] = np.column_stack([pd.Index(v).get_indexer(part[name]) for name, v in zip(Config.CAT_FEATURES, baseline.named_transformers_['cat'].categories_)])
                num.flush()
                cat.flush()
                if baseline:
                    bnum.flush()
                    bcat.flush()
                    del bnum, bcat
                links = frame.Link_ID.to_numpy(np.int64)
                times = frame.Time.to_numpy(dtype='datetime64[ns]')
                states = frame[['Speed', 'Flow', 'Density']].to_numpy(float)
                tt = frame.Length.to_numpy(float) / np.maximum(frame.Speed.to_numpy(float), 0.1)
                np.save(folder / 'states.npy', states)
                np.save(folder / 'tt.npy', tt)
                np.save(folder / 'speed_input.npy', ((frame.Speed.to_numpy(float) - ready['speed_scaling']['mean']) / ready['speed_scaling']['scale']).astype(np.float32))
                np.savez(folder / 'keys.npz', link=links, time=times, length=frame.Length.to_numpy(float), free_flow_speed=frame.Free_Flow_Speed.to_numpy(float))
                if split in ('train', 'validation', 'LA'):
                    _, mismatches = contiguous_previous(frame)
                    if any(mismatches.values()):
                        raise ValueError(f'{split}: stored lag differs from exact contiguous predecessor: {mismatches}')
                if edges is not None and split in ('train', 'validation', 'LA'):
                    context, presence, _ = partial_context(links, times, states, edges, minutes=5)
                    if split == 'train':
                        ready['neighbor_scaling'] = dict(mean=[float(context[presence[:, i] > 0, i].mean(dtype=float)) if (presence[:, i] > 0).any() else 0.0 for i in range(6)], scale=[float(context[presence[:, i] > 0, i].std(dtype=float)) or 1.0 if (presence[:, i] > 0).any() else 1.0 for i in range(6)])
                    normalized = np.where(presence > 0, (context - ready['neighbor_scaling']['mean']) / ready['neighbor_scaling']['scale'], 0).astype(np.float32)
                    np.save(folder / 'pretrain_neighbors.npy', normalized)
                    np.save(folder / 'pretrain_presence.npy', presence)
                    make_neighbor_cohort(folder, links, times, states, num, cat, edges, ready['neighbor_scaling'])
                del num, cat
                ready['splits'][split] = dict(rows=n, links=int(frame.Link_ID.nunique()), first_time=str(frame.Time.min()), last_time=str(frame.Time.max()))
                print(split, ready['splits'][split], flush=True)
            del raw
        ready['preprocessor_sha256'] = sha(output / 'preprocessor.pkl')
        ready['baseline_preprocessor_sha256'] = sha(output / 'baseline_preprocessor.pkl')
        dump(output / 'READY.json', ready)
    except Exception as error:
        (output / 'FAILED.txt').write_text(f'{type(error).__name__}: {error}\n')
        raise
    return ready

def make_neighbor_cohort(folder, links, times, states, num, cat, edges, scaling):
    """Preserve the original history-complete cohort while exposing snapshot inputs."""
    snapshot, present, available = lag_context(links, times, states, edges, minutes=0)
    origins = np.flatnonzero(available)
    for age in range(1, 7):
        _, _, complete = lag_context(links, times, states, edges, minutes=age * 5)
        origins = origins[complete[origins]]
    indices, valid = future_indices(links, times, origins, range(1, 7))
    origins, indices = (origins[valid], indices[valid])
    if not len(origins):
        raise ValueError('No complete neighbor forecast origins')
    expected = dict(train=5679570, validation=1323472, LA=1323312)
    if len(origins) != expected[folder.name]:
        raise ValueError('Neighbor cohort differs from the recorded six-horizon experiment')
    destination = folder / 'neighbor'
    destination.mkdir()
    keep = [i for i, name in enumerate(Config.NUM_FEATURES) if name not in REMOVED]
    values = np.where(present[origins], (snapshot[origins] - scaling['mean']) / scaling['scale'], 0).astype(np.float32)
    for name, value in [('num', num[np.ix_(origins, keep)]), ('cat', cat[origins]), ('neighbors', values), ('presence', present[origins]), ('labels', states[indices].astype(np.float32)), ('origins', origins)]:
        np.save(destination / (name + '.npy'), value)

class StateData:

    def __init__(self, folder, target, ready, limit=None):
        from ._backends.state_model import numerical_features
        self.folder = Path(folder)
        self.num = np.load(self.folder / 'num.npy', mmap_mode='r')
        self.cat = np.load(self.folder / 'cat.npy', mmap_mode='r')
        self.speed = np.load(self.folder / 'speed_input.npy', mmap_mode='r')
        self.n = min(len(self.num), limit) if limit else len(self.num)
        self.columns = numerical_features(target)
        self.target = target
        self.labels = np.load(self.folder / 'states.npy', mmap_mode='r')[:self.n, TARGETS.index(target), None].astype(np.float32)

    def __len__(self):
        return self.n

    def features(self, indices):
        return (np.column_stack([self.speed[indices] if name == 'Speed' else self.num[indices, Config.NUM_FEATURES.index(name)] for name in self.columns]).astype(np.float32), np.array(self.cat[indices], copy=True))

    def matrix(self, cardinalities):
        return dense(*self.features(slice(0, self.n)), cardinalities)

class NeighborData:

    def __init__(self, folder, target, limit=None):
        self.folder = Path(folder) / 'neighbor'
        self.num, self.cat, self.neighbors, self.present = [np.load(self.folder / (name + '.npy'), mmap_mode='r') for name in ('num', 'cat', 'neighbors', 'presence')]
        n = min(len(self.num), limit) if limit else len(self.num)
        self.rows = np.linspace(0, len(self.num) - 1, n, dtype=np.int64) if limit and n < len(self.num) else np.arange(n)
        self.labels = np.load(self.folder / 'labels.npy', mmap_mode='r')[self.rows, :, TARGETS.index(target)]
        self.steps = 7

    def __len__(self):
        return len(self.rows)

    def features(self, indices):
        rows = self.rows[indices]
        values = np.zeros((len(rows), self.steps, 6), np.float32)
        present = np.zeros_like(values, dtype=bool)
        values[:, 0] = self.neighbors[rows]
        present[:, 0] = self.present[rows]
        return (self.num[rows], self.cat[rows], values, present)

    def matrix(self):
        num, cat, neighbor, present = self.features(slice(None))
        result = np.column_stack([num, cat, neighbor.reshape(len(self), -1), present.reshape(len(self), -1)]).astype(np.float32)
        return (result, list(range(num.shape[1], num.shape[1] + cat.shape[1])))

class TravelBaselineData:

    def __init__(self, folder):
        self.folder = Path(folder)
        self.num = np.load(self.folder / 'baseline_num.npy', mmap_mode='r')
        self.cat = np.load(self.folder / 'baseline_cat.npy', mmap_mode='r')
        self.actual = np.load(self.folder / 'tt.npy', mmap_mode='r')
        self.n = len(self.num)
        self.y = self.actual[:self.n].astype(np.float32)

    def __len__(self):
        return self.n

    def features(self, indices):
        return (self.num[indices], self.cat[indices])

    def matrix(self, cards):
        return dense(*self.features(slice(0, self.n)), cards)
