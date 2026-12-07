"""Original native-state fitting loops, with only import/path adaptation."""
from contextlib import nullcontext
import json
import random
import numpy as np
from ..io import dump
from ..config import load_protocol
config = lambda: load_protocol('native_state')

def train(data, ready, task, output, checkpoint, device_name, threads):
    import torch
    from .state_model import ContemporaneousTransformer
    cfg = config()
    device = torch.device(device_name)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('Use a CUDA allocation')
    if device.type == 'cpu':
        raise ValueError('Neural training requires CUDA')
    torch.set_num_threads(threads)
    model = ContemporaneousTransformer(ready['cardinalities'], task['seed'], task['target'], checkpoint).to(device)
    initial_encoder = [p.detach().cpu().clone() for p in model.encoder.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    target_scale = float(data['train'].labels.mean(dtype=np.float64)) or 1.0
    batch = cfg['batch_size']
    rng = np.random.default_rng(task['seed'])
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    def forward(dataset, indices):
        inputs = [torch.from_numpy(v).to(device) for v in dataset.features(indices)]
        with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
            return model(*inputs).float()

    def predict(dataset):
        model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(dataset), batch):
                chunks.append(forward(dataset, slice(start, min(start + batch, len(dataset)))).clamp_min(0).cpu().numpy())
        return np.concatenate(chunks)
    best, stale, selected, history, updates = (float('inf'), 0, None, [], 0)
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        order = rng.permutation(len(data['train']))
        total = 0.0
        for start in range(0, len(order), batch):
            indices = order[start:start + batch]
            y = torch.from_numpy(data['train'].labels[indices] / target_scale).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (forward(data['train'], indices) - y).abs().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite native-state training MAE')
            loss.backward()
            optimizer.step()
            updates += 1
            total += float(loss.detach()) * len(indices)
        val = float(np.abs(predict(data['validation']) * target_scale - data['validation'].labels).mean(dtype=np.float64))
        if not np.isfinite(val):
            raise ValueError('Nonfinite validation MAE')
        saved = val < best
        if saved:
            best, stale, selected = (val, 0, epoch)
            torch.save(model.state_dict(), output / 'best.pth')
        else:
            stale += 1
        row = dict(epoch=epoch, train_mae=total / len(order) * target_scale, validation_mae=val, checkpoint_saved=saved, patience=stale, optimizer_updates=updates)
        history.append(row)
        dump(output / 'training_log.json', history)
        print(json.dumps(row), flush=True)
        if stale >= cfg['patience']:
            break
    model.load_state_dict(torch.load(output / 'best.pth', map_location=device, weights_only=True))
    changed = any((not torch.equal(a, b.detach().cpu()) for a, b in zip(initial_encoder, model.encoder.parameters())))
    if not changed or not updates:
        raise ValueError('No verified encoder learning')
    return (predict(data['test']) * target_scale, dict(history=history, best_epoch=selected, encoder_changed=changed, optimizer_updates=updates, target_scale=target_scale, bfloat16=bf16, torch=torch.__version__, device=str(device), current_speed_projection='excluded' if task['target'] == 'speed' else 'new downstream input'))

def fit_lightgbm(data, ready, cfg, task, output, threads):
    import lightgbm as lgb
    matrices = {s: d.matrix(ready['cardinalities']) for s, d in data.items()}
    scale = float(data['train'].labels.mean(dtype=np.float64)) or 1.0
    train = lgb.Dataset(matrices['train'], label=data['train'].labels[:, 0] / scale)
    val = lgb.Dataset(matrices['validation'], label=data['validation'].labels[:, 0] / scale, reference=train)
    params = {**cfg['lightgbm'], 'objective': 'regression_l1', 'metric': 'None', 'verbosity': -1, 'seed': task['seed'], 'feature_fraction_seed': task['seed'], 'data_random_seed': task['seed'], 'num_threads': threads, 'force_col_wise': True, 'deterministic': True, 'min_data_in_leaf': 20}
    curve = {}

    def validation_mae(predicted, dataset):
        return ('native_mae', float(np.abs(np.maximum(predicted, 0) - dataset.get_label()).mean() * scale), False)
    booster = lgb.train(params, train, num_boost_round=cfg['boost_rounds'], valid_sets=[val], valid_names=['validation'], feval=validation_mae, callbacks=[lgb.early_stopping(cfg['boost_patience'], verbose=False), lgb.record_evaluation(curve)])
    best = booster.best_iteration or booster.current_iteration()
    booster.save_model(str(output / 'lightgbm.txt'), num_iteration=best)
    predictions = np.maximum(booster.predict(matrices['test'], num_iteration=best, num_threads=threads) * scale, 0)
    return (predictions.astype(np.float32)[:, None], dict(lightgbm=lgb.__version__, target_scale=scale, best_iteration=best, validation_mae=curve['validation']['native_mae'], selected_validation_mae=float(curve['validation']['native_mae'][best - 1]), feature_count=matrices['train'].shape[1], round_limit=cfg['boost_rounds']))

def fit_mlp(data, ready, cfg, task, output, threads, device_name):
    import torch
    from .state_model import ContemporaneousMLP
    device = torch.device(device_name)
    if device.type == 'cpu':
        raise ValueError('Production MLP requires a GPU allocation')
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise ValueError('CUDA unavailable')
    torch.set_num_threads(threads)
    torch.manual_seed(task['seed'])
    random.seed(task['seed'])
    np.random.seed(task['seed'])
    model = ContemporaneousMLP(len(data['train'].columns), ready['cardinalities'], cfg['mlp']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['mlp']['lr'])
    scale = float(data['train'].labels.mean(dtype=np.float64)) or 1.0
    rng = np.random.default_rng(task['seed'])
    batch = cfg['batch_size']
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    def forward(dataset, indices):
        num, cat = dataset.features(indices)
        with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
            return model(torch.from_numpy(num).to(device), torch.from_numpy(cat).to(device)).float()

    def predict(dataset):
        model.eval()
        parts = []
        with torch.no_grad():
            for start in range(0, len(dataset), batch):
                parts.append(forward(dataset, slice(start, min(start + batch, len(dataset)))).clamp_min(0).cpu().numpy())
        return np.concatenate(parts) * scale
    best = float('inf')
    stale = 0
    selected = None
    updates = 0
    history = []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        order = rng.permutation(len(data['train']))
        starts = list(range(0, len(order), batch))
        if len(starts) > 1 and len(order) - starts[-1] == 1:
            starts.pop()
        total = 0.0
        for start, stop in zip(starts, starts[1:] + [len(order)]):
            indices = order[start:stop]
            y = torch.from_numpy(data['train'].labels[indices] / scale).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (forward(data['train'], indices) - y).abs().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite MLP training loss')
            loss.backward()
            optimizer.step()
            updates += 1
            total += float(loss.detach()) * len(indices)
        val = float(np.abs(predict(data['validation']) - data['validation'].labels).mean(dtype=np.float64))
        accepted = val < best
        if accepted:
            best = val
            stale = 0
            selected = epoch
            torch.save(model.state_dict(), output / 'best.pth')
        else:
            stale += 1
        row = dict(epoch=epoch, train_mae=total / len(order) * scale, validation_mae=val, checkpoint_saved=accepted, patience=stale, optimizer_updates=updates)
        history.append(row)
        dump(output / 'training_log.json', history)
        print(json.dumps(row), flush=True)
        if stale >= cfg['patience']:
            break
    model.load_state_dict(torch.load(output / 'best.pth', map_location=device, weights_only=True))
    return (predict(data['test']).astype(np.float32), dict(history=history, best_epoch=selected, selected_validation_mae=best, target_scale=scale, optimizer_updates=updates, architecture=cfg['mlp'], torch=torch.__version__, bfloat16=bf16, device=str(device)))
