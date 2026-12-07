"""Portable runners for the selected manuscript experiments; no Slurm submission."""
from contextlib import nullcontext
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from Training import Config, TrafficMAE
from .config import COUNTIES, SEEDS, load_protocol
from .data import NeighborData, StateData, TravelBaselineData
from .io import dump, new_output, provenance, sha
from .metrics import native_errors, travel_conditions, travel_errors

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def device_for(name):
    device = torch.device(name)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise ValueError('CUDA requested but unavailable')
    if device.type != 'cuda':
        raise ValueError('Neural training requires CUDA')
    return device

def require_pretrained_checkpoint(checkpoint, experiment, seed, cache_hash):
    """Accept the recorded checkpoint or a verified new pretraining run."""
    digest = sha(checkpoint)
    known = load_protocol('archived_checkpoint_hashes')[experiment][str(seed)]
    if digest == known:
        return digest
    folder = checkpoint.parent
    if not (folder / 'COMPLETE').exists() or not (folder / 'result.json').exists():
        raise ValueError('Checkpoint does not match the archived seed and has no completed reproduction metadata')
    source = json.loads((folder / 'result.json').read_text())
    if source['cache_sha256'] != cache_hash:
        raise ValueError('Pretraining checkpoint uses a different cache')
    if experiment == 'state':
        task = source.get('task', {})
        if (task.get('experiment'), task.get('method'), task.get('seed'), checkpoint.name) != ('travel-time', 'fm', seed, 'pretrain_last.pth'):
            raise ValueError("Figure 5 requires this seed's final self-supervised focal checkpoint")
        if source['checkpoint_sha256'].get(checkpoint.name) != digest:
            raise ValueError('Pretraining weights changed after their recorded run')
    elif source.get('seed') != seed or source.get('downstream_source') != checkpoint.name or source.get('checkpoint_sha256') != digest:
        raise ValueError("Figure 7 requires this seed's recorded final spatial-pretraining checkpoint")
    return digest

class FocalDataset(Dataset):

    def __init__(self, folder, limit=None, spatial=False):
        folder = Path(folder)
        names = ['num', 'cat', 'tt'] + (['pretrain_neighbors', 'pretrain_presence'] if spatial else [])
        self.arrays = {name: np.load(folder / (name + '.npy'), mmap_mode='r') for name in names}
        self.n = min(len(self.arrays['tt']), limit) if limit else len(self.arrays['tt'])

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {name: torch.from_numpy(np.array(values[index], copy=True)) for name, values in self.arrays.items()}

def fit_travel(cache, ready, method, seed, output, device_name, threads):
    cfg = load_protocol('travel_time')
    device = device_for(device_name)
    torch.set_num_threads(threads)
    seed_all(seed)
    model = TrafficMAE(len(Config.NUM_FEATURES), ready['cardinalities'], Config()).to(device)
    batch = cfg['batch_size']
    data = {s: FocalDataset(cache / s, None) for s in ('train', 'validation')}
    generator = torch.Generator().manual_seed(seed)
    loaders = {'train': DataLoader(data['train'], batch_size=batch, shuffle=True, generator=generator, drop_last=True), 'validation': DataLoader(data['validation'], batch_size=batch, shuffle=False, generator=torch.Generator().manual_seed(seed + 20000))}
    stages = ('pretrain', 'finetune') if method == 'fm' else ('finetune',)
    for stage in stages:
        if stage == 'finetune':
            seed_all(seed + 10000)
            generator.manual_seed(seed + 10000)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate_' + stage])
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        best, stale, history = (float('inf'), 0, [])
        updates = [0]
        hook = optimizer.register_step_post_hook(lambda *_: updates.__setitem__(0, updates[0] + 1))
        for epoch in range(1, cfg[stage + '_epochs'] + 1):
            record = dict(epoch=epoch)
            for split, loader in loaders.items():
                model.train(split == 'train')
                losses = []
                with torch.set_grad_enabled(split == 'train'):
                    for fields in loader:
                        num, cat, y = (fields[k].to(device) for k in ('num', 'cat', 'tt'))
                        y = y.float()
                        if split == 'train':
                            optimizer.zero_grad(set_to_none=True)
                        with torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext():
                            if stage == 'pretrain':
                                loss = model.forward_pretrain(num, cat)
                            else:
                                prediction, _ = model(num, cat)
                                loss = ((y - prediction.reshape(-1)).abs() / (y + cfg['mape_epsilon_hours'])).mean()
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite travel-time loss')
                        if split == 'train':
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        losses.append(float(loss.detach()))
                if not losses:
                    raise ValueError('Empty training or validation loader')
                record[split + '_loss'] = float(np.mean(losses))
            saved = record['validation_loss'] < best - cfg['min_delta']
            if saved:
                best, stale = (record['validation_loss'], 0)
                torch.save(model.state_dict(), output / ('best_' + stage + '.pth'))
            else:
                stale += 1
            record.update(checkpoint_saved=saved, patience=stale, optimizer_updates=updates[0])
            history.append(record)
            pd.DataFrame(history).to_csv(output / ('log_' + stage + '.csv'), index=False)
            print(json.dumps(record), flush=True)
            if stale >= cfg['patience']:
                break
        torch.save(model.state_dict(), output / (stage + '_last.pth'))
        hook.remove()
        if not updates[0]:
            raise ValueError('No optimizer update; inspect AMP overflow')
    model.load_state_dict(torch.load(output / 'best_finetune.pth', map_location=device, weights_only=True))
    model.eval()
    predictions = {}
    with torch.inference_mode():
        for county in COUNTIES:
            if not (cache / county).exists():
                continue
            dataset = FocalDataset(cache / county, None)
            parts = []
            for fields in DataLoader(dataset, batch_size=batch, shuffle=False):
                pred, _ = model(fields['num'].to(device), fields['cat'].to(device))
                parts.append(pred.reshape(-1).cpu().numpy())
            predictions[county] = np.concatenate(parts)
    return (predictions, dict(checkpoint='best_finetune.pth', pretrain_to_finetune='Final pretraining weights; not the validation-selected pretraining weights', loss='Original epsilon-MAPE, equal-batch epoch averages', precision='FP16 training; FP32 final inference' if device.type == 'cuda' else 'FP32'))

def fit(cache, experiment, method, seed, output, target=None, checkpoint=None, device='cuda', threads=2):
    cache = Path(cache).resolve()
    ready = json.loads((cache / 'READY.json').read_text())
    if seed not in SEEDS:
        raise ValueError('The manuscript uses seeds 42--46')
    if experiment != 'travel-time' and method == 'scratch':
        raise ValueError('Scratch is only a manuscript arm for travel time')
    if experiment != 'travel-time' and target not in ('speed', 'flow', 'density'):
        raise ValueError('A separate native-state target is required')
    if experiment != 'travel-time' and method == 'fm' and (checkpoint is None):
        raise ValueError('Reuse a pretrained checkpoint; random initialization is not the FM arm')
    if checkpoint is not None:
        if method != 'fm' or experiment == 'travel-time':
            raise ValueError('--checkpoint is only used by the state/neighbor pretrained FM arms')
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        require_pretrained_checkpoint(checkpoint, experiment, seed, sha(cache / 'READY.json'))
    output = new_output(output)
    task = dict(experiment=experiment, method=method, seed=seed, target='travel_time' if experiment == 'travel-time' else target)
    report = dict(task=task, cache_sha256=sha(cache / 'READY.json'), pretrained_checkpoint_sha256=sha(checkpoint) if checkpoint else None, provenance=provenance())
    try:
        if experiment == 'travel-time':
            if method in ('fm', 'scratch'):
                predictions, training = fit_travel(cache, ready, method, seed, output, device, threads)
            else:
                from ._backends.travel_baseline_fit import neural_fit, tree_fit
                if not ready.get('baseline_cards') or not all(((cache / c).exists() for c in COUNTIES)):
                    raise ValueError('Travel-time baselines require the saved baseline preprocessor and all three county caches')
                data = {s: TravelBaselineData(cache / s) for s in ('train', 'validation', *COUNTIES)}
                backend_ready = dict(cards=ready['baseline_cards'], input_dim=len(Config.NUM_FEATURES) + sum(ready['baseline_cards']))
                cfg = load_protocol('travel_baselines')
                if method == 'mlp':
                    predictions, training = neural_fit(data, backend_ready, cfg, seed, output, device, threads)
                else:
                    predictions, training = tree_fit(data, backend_ready, cfg, seed, output, threads)
            np.savez_compressed(output / 'predictions.npz', **predictions)
            report['metrics'], report['conditions'] = ({}, {})
            for county, predicted in predictions.items():
                actual = np.load(cache / county / 'tt.npy', mmap_mode='r')[:len(predicted)]
                with np.load(cache / county / 'keys.npz') as keys:
                    times = keys['time'][:len(predicted)]
                report['metrics'][county] = travel_errors(actual, predicted)
                if county == 'LA':
                    report['conditions'][county] = travel_conditions(times, actual, predicted)
        else:
            cfg = load_protocol('native_state' if experiment == 'state' else 'neighbor_snapshot')
            folders = dict(train=cache / 'train', validation=cache / 'validation', test=cache / 'LA')
            limit = None
            if experiment == 'state':
                from ._backends import state_fit
                data = {s: StateData(p, target, ready, limit) for s, p in folders.items()}
                if method == 'fm':
                    predictions, training = state_fit.train(data, ready, task, output, checkpoint, device, threads)
                elif method == 'mlp':
                    predictions, training = state_fit.fit_mlp(data, ready, cfg, task, output, threads, device)
                else:
                    predictions, training = state_fit.fit_lightgbm(data, ready, cfg, task, output, threads)
                report['numerical'] = list(data['train'].columns)
            else:
                from ._backends import neighbor_fit
                data = {s: NeighborData(p, target, limit) for s, p in folders.items()}
                task['context'] = 'snapshot'
                task['method'] = 'transformer' if method == 'fm' else method
                if method == 'lightgbm':
                    scale = float(data['train'].labels.mean(dtype=np.float64)) or 1.0
                    predictions, training = neighbor_fit.fit_lightgbm(data, cfg, scale, task, output, threads)
                else:
                    predictions, training = neighbor_fit.fit_neural(data, ready, cfg, task, output, threads, device, checkpoint)
                report['input_offsets_minutes'] = [0]
                report['target_offsets_minutes'] = [5, 10, 15, 20, 25, 30]
            report['metrics'] = [dict(horizon_minutes=0 if experiment == 'state' else (h + 1) * 5, **native_errors(data['test'].labels[:, h], predictions[:, h])) for h in range(predictions.shape[1])]
            np.save(output / 'predictions.npy', predictions)
        report['training'] = training
        report['checkpoint_sha256'] = {p.name: sha(p) for p in sorted(output.glob('*.pth'))}
        dump(output / 'result.json', report)
        (output / 'COMPLETE').write_text('Fit and test evaluation complete.\n')
    except Exception as error:
        (output / 'FAILED.txt').write_text(f'{type(error).__name__}: {error}\n')
        raise
    return report

def pretrain_neighbor(cache, seed, output, device='cuda', threads=2):
    """Rebuild only the full-context checkpoint required by Figure 7."""
    from ._backends.spatial_model import FullSpatialEstimator
    cache = Path(cache).resolve()
    ready = json.loads((cache / 'READY.json').read_text())
    if seed not in SEEDS:
        raise ValueError('Expected seed 42--46')
    device = device_for(device)
    torch.set_num_threads(threads)
    seed_all(seed)
    cfg = load_protocol('spatial_pretrain')
    model = FullSpatialEstimator(ready['cardinalities'], seed=seed).to(device)
    context = ('speed', 'flow', 'density')
    model.set_stage('pretrain', context)
    output = new_output(output)
    batch = cfg['batch_size']
    loaders = {s: DataLoader(FocalDataset(cache / s, None, spatial=True), batch_size=batch, shuffle=s == 'train', drop_last=s == 'train', generator=torch.Generator().manual_seed(seed + (0 if s == 'train' else 20000))) for s in ('train', 'validation')}
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg['learning_rate_pretrain'])
    scaler = torch.amp.GradScaler('cuda', init_scale=cfg['amp_initial_scale'], enabled=device.type == 'cuda')
    best, stale, history = (float('inf'), 0, [])
    updates = [0]
    hook = optimizer.register_step_post_hook(lambda *_: updates.__setitem__(0, updates[0] + 1))
    try:
        for epoch in range(1, cfg['pretrain_epochs'] + 1):
            row = dict(epoch=epoch)
            for split, loader in loaders.items():
                model.train(split == 'train')
                total, count = (0.0, 0)
                with torch.set_grad_enabled(split == 'train'):
                    for batch_data in loader:
                        coverage = batch_data['pretrain_presence']
                        values = [batch_data[k].to(device) for k in ('num', 'cat', 'pretrain_neighbors', 'pretrain_presence')]
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext():
                            loss = model.reconstruction_loss(*values, context=context)
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite spatial reconstruction loss')
                        if split == 'train':
                            scaler.scale(loss).backward()
                            model.clear_unused_branch_gradients(coverage, context)
                            scaler.step(optimizer)
                            scaler.update()
                        total += float(loss.detach()) * len(values[0])
                        count += len(values[0])
                if not count:
                    raise ValueError('Empty spatial pretraining loader')
                row[split + '_loss'] = total / count
            saved = row['validation_loss'] < best - cfg['min_delta']
            if saved:
                best, stale = (row['validation_loss'], 0)
                torch.save(model.state_dict(), output / 'best.pth')
            else:
                stale += 1
            row.update(checkpoint_saved=saved, optimizer_updates=updates[0], patience=stale)
            history.append(row)
            dump(output / 'history.json', history)
            if stale >= cfg['patience']:
                break
        if not updates[0]:
            raise ValueError('No spatial encoder optimizer update')
        torch.save(model.state_dict(), output / 'last.pth')
        dump(output / 'result.json', dict(seed=seed, context=context, protocol=cfg, cache_sha256=sha(cache / 'READY.json'), checkpoint_sha256=sha(output / 'last.pth'), downstream_source='last.pth', provenance=provenance()))
        (output / 'COMPLETE').write_text('Neighbor-context pretraining complete.\n')
    except Exception as error:
        (output / 'FAILED.txt').write_text(f'{type(error).__name__}: {error}\n')
        raise
    finally:
        hook.remove()
