"""Aggregate computed experiment metrics without bundled results or plotting."""
import json
from pathlib import Path
import pickle
import numpy as np
from .config import COUNTIES, SEEDS
from .io import dump, new_output, sha
from .metrics import travel_errors

def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple((row[k] for k in ('experiment', 'method', 'target', 'county', 'condition', 'horizon_minutes')))
        groups.setdefault(key, []).append(row)
    summary = []
    for key, values in sorted(groups.items()):
        seeds = [v['seed'] for v in values]
        deterministic = key[1] == 'greenshields'
        if deterministic and seeds != [None] or (not deterministic and (len(seeds) != 5 or set(seeds) != set(SEEDS))):
            raise ValueError(f'Incomplete or duplicate seed roster: {key}')
        if len({v['metrics']['rows'] for v in values}) != 1:
            raise ValueError(f'Different evaluation populations across seeds: {key}')
        metrics = {}
        for name in values[0]['metrics']:
            if name in ('rows', 'mape_rows', 'nonpositive_predictions'):
                continue
            data = [v['metrics'][name] for v in values]
            if any((v is None for v in data)):
                metrics[name] = None
                continue
            data = np.asarray(data, float)
            if not np.isfinite(data).all():
                raise ValueError('Nonfinite evaluation metric')
            sd = float(data.std(ddof=1)) if len(data) > 1 else 0.0
            metrics[name] = dict(mean=float(data.mean()), sample_sd=sd, standard_error=sd / np.sqrt(len(data)))
        identity = dict(zip(('experiment', 'method', 'target', 'county', 'condition', 'horizon_minutes'), key))
        summary.append(dict(**identity, seeds=[] if deterministic else sorted(seeds), fit_count=len(values), deterministic=deterministic, rows=values[0]['metrics']['rows'], metrics=metrics))
    return summary

def collect(runs, cache, output, greenshields=None):
    cache = Path(cache).resolve()
    runs = Path(runs).resolve()
    ready_hash = sha(cache / 'READY.json')
    ready = json.loads((cache / 'READY.json').read_text())
    rows, seen, sources = ([], set(), {})
    for path in sorted(runs.rglob('result.json')):
        report = json.loads(path.read_text())
        if 'task' not in report:
            continue
        task = report['task']
        method = 'fm' if task['method'] == 'transformer' else task['method']
        if task['experiment'] not in ('travel-time', 'state', 'neighbor') or method not in ('fm', 'scratch', 'lightgbm', 'mlp'):
            raise ValueError('Unknown experiment or method')
        if task['experiment'] == 'neighbor' and report.get('input_offsets_minutes') != [0]:
            raise ValueError('Neighbor forecasting requires the snapshot input contract')
        if report['cache_sha256'] != ready_hash or not (path.parent / 'COMPLETE').exists():
            raise ValueError(f'Incomplete or mismatched-cache run: {path}')
        key = (task['experiment'], method, task['seed'], task.get('target'))
        if key in seen:
            raise ValueError(f'Duplicate scientific run: {key}')
        seen.add(key)
        sources[str(path.relative_to(runs))] = sha(path)
        identity = dict(experiment=task['experiment'], method=method, seed=task['seed'])
        if task['experiment'] == 'travel-time':
            for county, metrics in report['metrics'].items():
                rows.append(dict(**identity, target='travel_time', county=county, condition='overall', horizon_minutes=0, metrics=metrics))
            for county, conditions in report.get('conditions', {}).items():
                for name, metrics in conditions.items():
                    if name != 'overall' and metrics is not None:
                        rows.append(dict(**identity, target='travel_time', county=county, condition=name, horizon_minutes=0, metrics=metrics))
        else:
            for metrics in report['metrics']:
                score = dict(metrics)
                horizon = score.pop('horizon_minutes')
                rows.append(dict(**identity, target=task['target'], county='LA', condition='overall', horizon_minutes=horizon, metrics=score))
    if not rows:
        raise ValueError('No completed downstream fits found')
    if greenshields is not None:
        with Path(greenshields).open('rb') as stream:
            saved = pickle.load(stream)
        for county in COUNTIES:
            if not (cache / county).exists():
                continue
            states = np.load(cache / county / 'states.npy', mmap_mode='r')
            with np.load(cache / county / 'keys.npz') as keys:
                coefs = np.array([saved.get(int(link), saved['global_fallback']) for link in keys['link']])
                speed = np.maximum(coefs[:, 0] * states[:, 2] + coefs[:, 1], 1.0)
                predicted = keys['length'] / speed
            rows.append(dict(experiment='travel-time', method='greenshields', seed=None, target='travel_time', county=county, condition='overall', horizon_minutes=0, metrics=travel_errors(np.load(cache / county / 'tt.npy', mmap_mode='r'), predicted)))
    result = dict(rows=rows, summary=summarize(rows), source_sha256=sources, cache_sha256=ready_hash, greenshields_sha256=sha(greenshields) if greenshields else None)
    output = new_output(output)
    dump(output / 'evaluation_summary.json', result)
    return result
