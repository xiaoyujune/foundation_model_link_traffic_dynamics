"""Original six-horizon fitting loops used by the Figure 7 snapshot arms."""
from contextlib import nullcontext
import json
import numpy as np

def fit_lightgbm(data, cfg, target_scale, task, output, threads):
    import lightgbm as lgb
    train, categorical = data['train'].matrix()
    validation, _ = data['validation'].matrix()
    test, _ = data['test'].matrix()
    predictions, history = ([], [])
    for horizon in range(data['train'].labels.shape[1]):
        training = lgb.Dataset(train, label=data['train'].labels[:, horizon] / target_scale, categorical_feature=categorical)
        validating = lgb.Dataset(validation, label=data['validation'].labels[:, horizon] / target_scale, reference=training)
        curve = {}
        booster = lgb.train(dict(objective='regression_l1', metric='l1', learning_rate=cfg['boost_learning_rate'], num_leaves=cfg['boost_leaves'], seed=task['seed'], verbosity=-1, num_threads=threads, force_col_wise=True, deterministic=True, min_data_in_leaf=20), training, num_boost_round=cfg['boost_rounds'], valid_sets=[validating], valid_names=['validation'], callbacks=[lgb.early_stopping(cfg['boost_patience'], verbose=False), lgb.record_evaluation(curve)])
        best = booster.best_iteration or booster.current_iteration()
        predictions.append(booster.predict(test, num_iteration=best, num_threads=threads) * target_scale)
        booster.save_model(str(output / f'horizon_{horizon}.txt'), num_iteration=best)
        history.append(dict(horizon_index=horizon, best_iteration=best, validation_mae_scaled=curve['validation']['l1']))
    return (np.column_stack(predictions), dict(history=history, lightgbm=lgb.__version__))

def fit_neural(data, ready, cfg, task, output, threads, device_name, checkpoint):
    import torch
    from .neighbor_model import DeepMLP, NeighborTransformer
    device = torch.device(device_name)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('Use a CUDA allocation for the neural runs')
    if device.type == 'cpu':
        raise ValueError('Neural training requires CUDA')
    torch.set_num_threads(threads)
    torch.manual_seed(task['seed'])
    train = data['train']
    horizons = train.labels.shape[1]
    if task['method'] == 'transformer':
        model = NeighborTransformer(ready['cardinalities'], task['seed'], train.steps, horizons, task['context'], checkpoint)
        lr = cfg['transformer_lr']
    else:
        model = DeepMLP(train.num.shape[1], ready['cardinalities'], train.steps, horizons, cfg)
        lr = cfg['mlp_lr']
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    target_scale = float(train.labels.mean(dtype=np.float64)) or 1.0
    batch_size = cfg['batch_size']
    rng = np.random.default_rng(task['seed'])
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    def forward(dataset, indices):
        inputs = tuple((torch.from_numpy(value).to(device) for value in dataset.features(indices)))
        with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
            return model(*inputs).float()

    def predict(dataset):
        model.eval()
        batches = []
        with torch.no_grad():
            for start in range(0, len(dataset), batch_size):
                indices = slice(start, min(start + batch_size, len(dataset)))
                batches.append(forward(dataset, indices).clamp_min(0).cpu().numpy())
        return np.concatenate(batches)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    best, stale, best_epoch = (float('inf'), 0, None)
    history = []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        order = rng.permutation(len(train))
        bounds = list(range(0, len(train), batch_size))
        if len(bounds) > 1 and len(train) - bounds[-1] == 1:
            bounds.pop()
        total_loss = 0.0
        for start, stop in zip(bounds, bounds[1:] + [len(train)]):
            indices = order[start:stop]
            target = torch.from_numpy(train.labels[indices] / target_scale).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (forward(train, indices) - target).abs().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite neural training loss')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        validation = data['validation']
        errors = np.abs(predict(validation) * target_scale - validation.labels)
        val_mae = float(errors.mean(dtype=np.float64))
        if not np.isfinite(val_mae):
            raise RuntimeError('Nonfinite validation error')
        record = dict(epoch=epoch, train_mae=total_loss / len(train) * target_scale, validation_mae=val_mae, validation_mae_per_horizon=errors.mean(axis=0).tolist())
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_mae < best:
            best, stale, best_epoch = (val_mae, 0, epoch)
            torch.save(model.state_dict(), output / 'best.pth')
        else:
            stale += 1
            if stale >= cfg['patience']:
                break
    model.load_state_dict(torch.load(output / 'best.pth', map_location=device, weights_only=True))
    return (predict(data['test']) * target_scale, dict(history=history, best_epoch=best_epoch, torch=torch.__version__, device=str(device), bfloat16=bf16, target_scale=target_scale, peak_gpu_gb=torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == 'cuda' else None))

def errors(actual, predicted, epsilon=0.0):
    residual = predicted.astype(float) - actual
    positive = actual > 0
    return dict(rows=len(actual), mape_rows=int(positive.sum()), mae=float(np.abs(residual).mean()), rmse=float(np.sqrt(np.square(residual).mean())), mape=float(100 * np.mean(np.abs(residual[positive]) / (actual[positive] + epsilon))) if positive.any() else None)
