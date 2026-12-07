"""Training-only PCA and identity-hash sampling used for Figure 6."""
import hashlib
import numpy as np
import pandas as pd

def fit_pca(training, test):
    """Center and fit using training observations only, including sign fixing."""
    train = np.asarray(training, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if train.ndim != 2 or len(train) < 3 or test.shape[1] != train.shape[1]:
        raise ValueError('Invalid PCA shape')
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError('Nonfinite PCA input')
    center = train.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(train - center, rowvar=False))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    components = eigenvectors[:, order[:2]].T
    for row in components:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    if eigenvalues.sum() <= 0:
        raise ValueError('Constant representation')
    coords = ((test - center) @ components.T).astype(np.float32)
    return coords, dict(center=center.tolist(), components=components.tolist(),
        explained_variance_ratio=(eigenvalues[:2] / eigenvalues.sum()).tolist(),
        fitted_rows=len(train), fit_split='November training only', sign='Largest absolute loading positive')


def fixed_rows(meta, eligible, size, seed):
    """Hash observation identities, never colors, predictions, or PCA coordinates."""
    frame = pd.DataFrame({'link': meta['link'], 'time': meta['time']})
    keys = pd.util.hash_pandas_object(frame, index=False, hash_key='0123456789123456').to_numpy()
    ids = np.flatnonzero(eligible)
    # Seed offsets select two reproducible identity-hash families without using outcomes.
    priorities = keys[ids] ^ np.uint64(seed)
    picked = ids[np.argsort(priorities, kind='stable')[:min(size, len(ids))]]
    picked = np.sort(picked)
    return picked, hashlib.sha256(keys[picked].tobytes()).hexdigest()


def raw_coordinates(train_num, train_cat, test_num, test_cat):
    # Categories present in the training sample only; unseen values map to zero.
    train_parts, test_parts = [train_num], [test_num]
    unseen = []
    for j in range(train_cat.shape[1]):
        levels = np.unique(train_cat[:, j])
        train_parts.append((train_cat[:, j, None] == levels).astype(float))
        test_parts.append((test_cat[:, j, None] == levels).astype(float))
        unseen.append(int((~np.isin(test_cat[:, j], levels)).sum()))
    a, b = np.column_stack(train_parts), np.column_stack(test_parts)
    center, scale = a.mean(axis=0), a.std(axis=0)
    scale[scale == 0] = 1
    coords, info = fit_pca((a - center) / scale, (b - center) / scale)
    info.update(control='Available numerical inputs plus one-hot categories; training-only standardization',
                unknown_category_test_counts=unseen)
    return coords, info
