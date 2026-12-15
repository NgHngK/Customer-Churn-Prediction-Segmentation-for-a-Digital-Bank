from pathlib import Path
import hashlib
import importlib.metadata
import json
import re

import joblib


def run_directory(here, dataset):
    here = Path(here)
    digest = hashlib.sha256()
    files = [Path(dataset), here / 'selected_features.json']
    files += sorted(here.glob('*.py'))
    files += [here.parent / 'checkpoint_utils.py', here.parent / 'inference.py']
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())

    versions = {}
    for name in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'faiss-cpu', 'joblib']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    digest.update(json.dumps(versions, sort_keys=True).encode())
    run_id = digest.hexdigest()[:20]
    folder = here / 'checkpoints' / run_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def slug(value):
    return re.sub(r'[^a-zA-Z0-9]+', '_', value).strip('_')


def save_checkpoint(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    joblib.dump(checkpoint, temp, compress=3)
    temp.replace(path)


def load_checkpoint(path):
    return joblib.load(path)


def save_best(here, folder, path, checkpoint):
    save_checkpoint(here / 'best_model.joblib', checkpoint)
    info = {'run_id': folder.name, 'checkpoint': str(path.relative_to(here)),
            'metrics': checkpoint['metrics'], 'features': checkpoint['features']}
    for key in ['task', 'dataset', 'source_set', 'method', 'model', 'pca_target', 'input_dimensions']:
        if key in checkpoint and isinstance(checkpoint[key], (str, int, float, type(None))):
            info[key] = checkpoint[key]
    (here / 'best_model.json').write_text(json.dumps(info, indent=2, default=float), encoding='utf-8')
