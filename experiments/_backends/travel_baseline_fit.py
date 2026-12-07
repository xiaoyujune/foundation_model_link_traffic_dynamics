"""Original tuned baseline loops repeated over five seeds for Figure 4a."""
from contextlib import nullcontext
import json
import random
import time
import numpy as np
from ..data import dense
COUNTIES = ('LA', 'Orange', 'SD')

def mlp_model(input_dim, params):
    import torch.nn as nn
    layers = []
    for depth in range(params['depth']):
        layers.extend([nn.Linear(input_dim if depth == 0 else params['hidden_dim'], params['hidden_dim']), nn.BatchNorm1d(params['hidden_dim']), nn.ReLU(), nn.Dropout(params['dropout'])])
    layers.append(nn.Linear(params['hidden_dim'], 1))

    class BaselineMLP(nn.Module):

        def __init__(self):
            super().__init__()
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)
    return BaselineMLP()

def neural_fit(data, ready, cfg, seed, folder, device, threads):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('A CUDA allocation is required')
        torch.cuda.manual_seed_all(seed)
    else:
        raise ValueError('Full MLP fitting belongs on a Roar GPU')
    model = mlp_model(ready['input_dim'], cfg['mlp']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['mlp']['lr'])
    amp = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    batch = 4096

    def forward(dataset, ix, inference=False):
        x = torch.from_numpy(dense(*dataset.features(ix), ready['cards'])).to(device)
        with torch.autocast('cuda', dtype=torch.float16) if amp and (not inference) else nullcontext():
            return model(x).reshape(-1)
    best, stale, log, selected = (float('inf'), 0, [], None)
    for epoch in range(1, 30 + 1):
        start = time.monotonic()
        model.train()
        skipped = updates = 0
        order = torch.randperm(len(data['train'])).numpy()
        for first in range(0, len(order), batch):
            ix = order[first:first + batch]
            if len(ix) < 2:
                raise ValueError('BatchNorm training requires at least two final-batch rows')
            y = torch.from_numpy(np.asarray(data['train'].y[ix]).copy()).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = forward(data['train'], ix)
            loss = torch.mean(torch.abs((y - pred) / (y + 1e-05)))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite original MLP loss')
            before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            skip = scaler.get_scale() < before
            skipped += int(skip)
            updates += int(not skip)
        model.eval()
        values = []
        with torch.no_grad():
            for first in range(0, len(data['validation']), batch):
                ix = slice(first, min(first + batch, len(data['validation'])))
                y = torch.from_numpy(data['validation'].y[ix].copy()).to(device)
                pred = forward(data['validation'], ix)
                values.append(float(torch.mean(abs((y - pred) / (y + 1e-05))).cpu()))
        val = float(np.mean(values))
        if not np.isfinite(val):
            raise ValueError('Nonfinite validation loss')
        saved = val < best
        if saved:
            best, stale, selected = (val, 0, epoch)
            torch.save(model.state_dict(), folder / 'best.pth')
        else:
            stale += 1
        row = dict(epoch=epoch, validation_batch_mean_mape_ratio=val, checkpoint_saved=saved, optimizer_updates=updates, skipped_amp_steps=skipped, seconds=time.monotonic() - start)
        log.append(row)
        print(json.dumps(row), flush=True)
        if stale >= 3:
            break
    model.load_state_dict(torch.load(folder / 'best.pth', map_location=device, weights_only=True))
    model.eval()
    predictions = {}
    with torch.no_grad():
        for county in COUNTIES:
            predictions[county] = np.concatenate([forward(data[county], slice(first, min(first + batch, len(data[county]))), inference=True).float().cpu().numpy() for first in range(0, len(data[county]), batch)])
    return (predictions, dict(log=log, selected_epoch=selected, checkpoint='best.pth', selection='original equal-batch validation MAPE; patience 3', torch_version=torch.__version__, precision='FP16 training/validation, original FP32 final inference' if amp else 'FP32'))

def tree_fit(data, ready, cfg, seed, folder, threads):
    import lightgbm as lgb
    params = dict(cfg['lightgbm'])
    params.update(n_jobs=threads, seed=seed, feature_fraction_seed=seed, bagging_seed=seed, data_random_seed=seed, extra_seed=seed, deterministic=True, force_col_wise=True)
    train = lgb.Dataset(data['train'].matrix(ready['cards']), label=data['train'].y[:len(data['train'])], params=params)
    val = lgb.Dataset(data['validation'].matrix(ready['cards']), label=data['validation'].y[:len(data['validation'])], reference=train, params=params)
    history = {}
    model = lgb.train(params, train, num_boost_round=1000, valid_sets=[val], callbacks=[lgb.early_stopping(30, verbose=False), lgb.record_evaluation(history), lgb.log_evaluation(25)])
    model.save_model(str(folder / 'best.txt'), num_iteration=model.best_iteration)
    del train, val
    predictions = {}
    for county in COUNTIES:
        predictions[county] = np.concatenate([model.predict(dense(*data[county].features(slice(first, min(first + 65536, len(data[county])))), ready['cards']), num_threads=threads) for first in range(0, len(data[county]), 65536)])
    return (predictions, dict(params=params, selected_iteration=model.best_iteration, history=history, checkpoint='best.txt', selection='original LightGBM native MAPE; patience 30', lightgbm_version=lgb.__version__))
