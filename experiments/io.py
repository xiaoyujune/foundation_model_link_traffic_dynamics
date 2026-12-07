"""Explicit outputs and reproducibility metadata."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=encode, allow_nan=False) + '\n')


def new_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def provenance():
    import pandas as pd
    import torch
    from .config import HERE
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                torch=torch.__version__, cuda=torch.version.cuda,
                source_sha256={str(p.relative_to(HERE)): sha(p)
                               for p in sorted(HERE.rglob('*.py'))})
