"""Figure 6 controls from saved Figure 5 models, without additional fitting."""
from contextlib import nullcontext
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ._backends.pca import fit_pca, fixed_rows, raw_coordinates
from ._backends.state_model import ContemporaneousTransformer
from .config import TARGETS
from .data import StateData
from .io import dump, new_output, sha

def embed(model, numeric, categorical, device):
    captures = []
    handle = model.head.register_forward_pre_hook(lambda _module, inputs: captures.append(inputs[0].detach().float().cpu().numpy()))
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(numeric), 512):
                model(torch.from_numpy(numeric[start:start + 512]).to(device), torch.from_numpy(categorical[start:start + 512]).to(device))
    finally:
        handle.remove()
    return np.concatenate(captures)

def extract(cache, runs, station_lanes, output, seed=42, device='cuda'):
    cache, runs = (Path(cache).resolve(), Path(runs).resolve())
    ready = json.loads((cache / 'READY.json').read_text())
    device = torch.device(device)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise ValueError('CUDA is unavailable')
    torch.set_num_threads(4)
    lane_table = pd.read_csv(station_lanes)
    if lane_table.Link_ID.duplicated().any() or (lane_table.station_lanes <= 0).any():
        raise ValueError('Station-lane table must have unique links and positive lane counts')
    lanes = lane_table.set_index('Link_ID').station_lanes
    ids, arrays, cohorts = ({}, {}, {})
    for split, count in [('train', 20000), ('LA', 50000)]:
        states = np.load(cache / split / 'states.npy', mmap_mode='r')
        with np.load(cache / split / 'keys.npz') as keys:
            meta = dict(link=keys['link'], time=keys['time'])
        station_count = pd.Series(meta['link']).map(lanes).to_numpy(float)
        speed, flow, density = states.T
        q = 12 * flow / station_count
        valid = np.isfinite(q) & np.isfinite(speed) & np.isfinite(density) & (q >= 0) & (density >= 0) & (speed >= 0) & (q + density * speed >= 10)
        ids[split], key_hash = fixed_rows(meta, valid, count, 20261124 + (split == 'LA'))
        if len(ids[split]) != count:
            raise ValueError(f'Not enough eligible {split} rows for the recorded Figure 6 sample')
        cohorts[split] = dict(rows=count, key_sha256=key_hash)
        if split == 'LA':
            arrays.update({name: states[ids[split], i] for i, name in enumerate(TARGETS)})
    records = []
    output = new_output(output)
    for target in TARGETS:
        folder = runs / target
        report = json.loads((folder / 'result.json').read_text())
        task = report['task']
        if task['experiment'] != 'state' or task['method'] != 'fm' or task['target'] != target or (task['seed'] != seed):
            raise ValueError('Require matching target/seed Figure 5 FM runs')
        if report['cache_sha256'] != sha(cache / 'READY.json') or not (folder / 'COMPLETE').exists():
            raise ValueError('Mismatched cache or incomplete source run')
        train, test = (StateData(cache / split, target, ready) for split in ('train', 'LA'))
        train_num, train_cat = train.features(ids['train'])
        test_num, test_cat = test.features(ids['LA'])
        arrays[target + '_raw'], raw_info = raw_coordinates(train_num, train_cat, test_num, test_cat)
        model = ContemporaneousTransformer(ready['cardinalities'], seed, target).to(device)
        model.load_state_dict(torch.load(folder / 'best.pth', map_location=device, weights_only=True))
        model.eval()
        bf16 = report['training'].get('bfloat16', False)
        if bf16 and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('Replaying the selected BF16 predictions requires a supporting CUDA device')
        with torch.inference_mode():
            replay = []
            for start in (0, 1024):
                num, cat = test.features(slice(start, start + 1024))
                with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
                    replay.append(model(torch.from_numpy(num).to(device), torch.from_numpy(cat).to(device)).float().clamp_min(0).cpu().numpy())
        replay = np.concatenate(replay) * report['training']['target_scale']
        np.testing.assert_allclose(replay, np.load(folder / 'predictions.npy', mmap_mode='r')[:2048], rtol=2e-05, atol=2e-05)
        arrays[f'{target}_{seed}_finetuned'], learned = fit_pca(embed(model, train_num, train_cat, device), embed(model, test_num, test_cat, device))
        random_model = ContemporaneousTransformer(ready['cardinalities'], seed, target).to(device)
        arrays[f'{target}_{seed}_random'], random = fit_pca(embed(random_model, train_num, train_cat, device), embed(random_model, test_num, test_cat, device))
        records.append(dict(target=target, seed=seed, columns=train.columns, raw=raw_info, random=random, learned=learned, checkpoint_sha256=sha(folder / 'best.pth')))
    np.savez_compressed(output / 'coordinates.npz', **arrays)
    dump(output / 'manifest.json', dict(cohorts=cohorts, records=records, no_training=True, coordinates_sha256=sha(output / 'coordinates.npz'), station_lanes_sha256=sha(station_lanes), caveat='Independent training-fitted PCA for each representation. Fine-tuned embeddings use target supervision; pretraining was not target-withheld.'))
