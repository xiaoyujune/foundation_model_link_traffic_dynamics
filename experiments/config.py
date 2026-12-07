"""Experiment roster and training settings."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44, 45, 46)
TARGETS = ('speed', 'flow', 'density')
COUNTIES = ('LA', 'Orange', 'SD')
REMOVED = ('Previous_Speed', 'Flow', 'Previous_Flow', 'Density', 'Previous_Density')
SPLITS = {
    'train': ('2025-11-01', '2025-11-30 23:55'),
    'validation': ('2025-12-01', '2025-12-07 23:55'),
    'LA': ('2025-12-08', '2025-12-14 23:55'),
    'Orange': ('2025-11-01', '2025-11-30 23:55'),
    'SD': ('2025-11-01', '2025-11-30 23:55'),
}
EXPECTED_ROWS = dict(train=10042547, validation=2346367, LA=2346345,
                     Orange=4108626, SD=2793300)


def load_protocol(name):
    return json.loads((HERE / 'configs' / (name + '.json')).read_text())


def roster():
    """Study tasks; no scheduler actions are performed."""
    for seed in SEEDS:
        for method in ('fm', 'scratch'):
            yield dict(experiment='travel-time', method=method, seed=seed, target='travel_time')
        for method in ('lightgbm', 'mlp'):
            yield dict(experiment='travel-time', method=method, seed=seed, target='travel_time')
        for experiment in ('state', 'neighbor'):
            for target in TARGETS:
                for method in ('fm', 'lightgbm', 'mlp'):
                    yield dict(experiment=experiment, method=method, seed=seed, target=target)
