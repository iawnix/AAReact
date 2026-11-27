#!/usr/bin/env python3
"""Tune Data_All4 with fold-local selection and its frozen holdout IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.feature_selection import f_regression
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from util.train_tools import build_model, _suggest_optuna_params
from run_data_all4_experiment import metrics, save_predictions

RAW_FILES = dict(rdkit='rdkit_desc_features.csv', xtb='xtb_features.csv',
                 soap='soap_features.csv', acsf='acsf_features.csv')
TOP_K = dict(rdkit=256, xtb=None, soap=256, acsf=128)
CONDITIONS = ['TEMP', 'PRESSURE']
MAX_ABS = float(np.finfo(np.float32).max)
DESCRIPTORS = [
    'rdkit', 'xtb', 'soap', 'acsf', 'rdkit_soap', 'soap_xtb', 'rdkit_xtb',
    'soap_acsf', 'acsf_xtb', 'rdkit_acsf', 'rdkit_soap_xtb',
    'rdkit_soap_acsf', 'rdkit_xtb_acsf', 'soap_xtb_acsf', 'rdkit_soap_xtb_acsf',
]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fit_selector(x: np.ndarray, y: np.ndarray, labels: list[str], feature: str,
                 fit_ids: list[str], k: int | None) -> dict:
    """All data-dependent decisions see only the fit partition."""
    if x.shape != (len(y), len(labels)) or len(y) != len(fit_ids):
        raise ValueError('Selector fit rows/columns do not match')
    if not np.isfinite(y).all():
        raise ValueError('Non-finite training DDG')
    finite = np.isfinite(x).all(axis=0) & (np.abs(x) <= MAX_ABS).all(axis=0)
    manual = np.array([feature == 'rdkit' and label == 'CAT_Ipc' for label in labels])
    condition = np.array([label in CONDITIONS for label in labels])
    if not finite[condition].all():
        raise ValueError('Invalid training temperature/pressure')
    valid = np.flatnonzero(finite & ~manual)
    varying = ~np.isclose(np.std(x[:, valid], axis=0), 0, atol=1e-8)
    kept = valid[varying | condition[valid]]
    candidates = kept[~condition[kept]]
    if k is not None and len(candidates):
        scores, _ = f_regression(x[:, candidates], y)
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(-scores, kind='stable')
        candidates = candidates[order[:min(k, len(candidates))]]
    selected = sorted(set(candidates.tolist() + np.flatnonzero(condition).tolist()))
    return {
        'feature': feature, 'method': 'all' if k is None else 'f_regression', 'k': k,
        'fit_ids': fit_ids, 'source_schema': labels,
        'selected_features': [labels[i] for i in selected],
        'dropped_invalid': [labels[i] for i in np.flatnonzero(~finite)],
        'dropped_manual': [labels[i] for i in np.flatnonzero(manual)],
        'dropped_constant': [labels[i] for i in valid[~varying & ~condition[valid]]],
        'max_abs_value': MAX_ABS, 'zero_std_atol': 1e-8,
    }


def transform(frame: pd.DataFrame, ids: list[str], selector: dict, conditions=True) -> np.ndarray:
    labels = [c for c in selector['selected_features'] if conditions or c not in CONDITIONS]
    x = frame.loc[ids, labels].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (np.abs(x) > MAX_ABS).any():
        raise ValueError('Invalid held-out/prediction feature values; selector is not refitted')
    return x


def load_data(root: Path, components: list[str]):
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    source = Path(manifest['merged_source'])
    if not source.is_absolute():
        source = root / source
    master = pd.read_csv(source, low_memory=False).set_index('DATA_ID', verify_integrity=True)
    ids = {s: [str(v) for v in manifest[f'{s}_ids']] for s in ('train', 'test', 'extra')}
    expected = dict(train=350, test=82, extra=64)
    for s, names in ids.items():
        if len(names) != expected[s] or len(set(names)) != len(names):
            raise ValueError(f'Expected {expected[s]} unique {s} IDs')
        if not set(names) <= set(master.index):
            raise ValueError(f'Missing {s} IDs in source')
    if len(set(sum(ids.values(), []))) != sum(expected.values()):
        raise ValueError('train/test/extra overlap')
    batches = master.loc[ids['train'], 'BATCH'].value_counts().to_dict()
    if batches != {0: 326, 2: 24} or not master.loc[ids['test'], 'BATCH'].eq(0).all() or not master.loc[ids['extra'], 'BATCH'].eq(3).all():
        raise ValueError('Unexpected Data_All4 batch membership')
    ids['pool'] = master.index[master['DDG'].isna()].astype(str).tolist()
    if len(ids['pool']) != 830 or not master.loc[ids['pool'], 'BATCH'].eq(2).all():
        raise ValueError('Expected 830 unlabeled BATCH=2 rows')
    if set(ids['pool']) & set(sum([ids[s] for s in expected], [])):
        raise ValueError('Pool overlaps labeled splits')
    frames, hashes = {}, {str(manifest_path): digest(manifest_path), str(source): digest(source)}
    for feature in components:
        path = root / '2_raw_features' / RAW_FILES[feature]
        raw = pd.read_csv(path, low_memory=False).set_index('DATA_ID', verify_integrity=True)
        start, stop = raw.columns.get_loc('BATCH') + 1, raw.columns.get_loc('CLASS')
        if stop < start or set(raw.index) != set(master.index):
            raise ValueError(f'Invalid raw feature schema/IDs: {feature}')
        labels = raw.columns[start:stop].tolist()
        if set(labels) & {'EE', 'DDG', 'CONV', 'BATCH', 'CLASS', *CONDITIONS}:
            raise ValueError('Metadata in descriptor columns')
        frame = raw[labels].apply(pd.to_numeric, errors='raise').copy()
        for c in CONDITIONS:
            frame[c] = master.loc[frame.index, c].astype(float)
        frames[feature] = frame
        hashes[str(path)] = digest(path)
    return master, ids, frames, hashes


def prepare_folds(master, ids, frames, cv, seed, top_k, output):
    names = ids['train']
    y = master.loc[names, 'DDG'].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('Invalid training DDG')
    batches = master.loc[names, 'BATCH'].to_numpy(int)
    if cv < 2 or cv > min(np.unique(batches, return_counts=True)[1]):
        raise ValueError('CV must be between 2 and the smallest batch size')
    splits = list(StratifiedKFold(cv, shuffle=True, random_state=seed).split(y, batches))
    folds, membership = [], []
    for i, (fit, val) in enumerate(splits):
        fit_ids, val_ids = [names[j] for j in fit], [names[j] for j in val]
        membership.append(dict(fold=i, train_ids=fit_ids, validation_ids=val_ids))
        data = dict(y_train=y[fit], y_val=y[val], components={})
        for feature, frame in frames.items():
            selector = fit_selector(frame.loc[fit_ids].to_numpy(float), y[fit],
                                    frame.columns.tolist(), feature, fit_ids, top_k[feature])
            write_json(output / 'fold_selectors' / str(i) / f'{feature}.json', selector)
            data['components'][feature] = (
                transform(frame, fit_ids, selector, conditions=False),
                transform(frame, val_ids, selector, conditions=False))
        data['conditions'] = (master.loc[fit_ids, CONDITIONS].to_numpy(float),
                              master.loc[val_ids, CONDITIONS].to_numpy(float))
        folds.append(data)
    write_json(output / 'cv_splits.json', membership)
    return folds


def fold_matrices(fold, descriptor):
    parts = descriptor.split('_')
    matrices = tuple(np.concatenate([fold['components'][p][i] for p in parts] +
                                   [fold['conditions'][i]], axis=1) for i in (0, 1))
    if any(not np.isfinite(x).all() or (np.abs(x) > MAX_ABS).any() for x in matrices):
        raise ValueError('Invalid CV features or conditions')
    return matrices


def search(config, master, ids, frames, output):
    folds = prepare_folds(master, ids, frames, config['cv'], config['seed'], config['top_k'], output)
    results = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for descriptor in config['descriptors']:
        matrices = [fold_matrices(f, descriptor) for f in folds]
        for model_name in config['models']:
            name = f'{model_name}_{descriptor}'
            study_dir = output / 'search' / name
            study_dir.mkdir(parents=True)
            study = optuna.create_study(
                direction='minimize', study_name=name,
                storage=f'sqlite:///{study_dir / "study.db"}',
                sampler=optuna.samplers.TPESampler(seed=config['seed'],
                                                  n_startup_trials=min(20, config['n_trials'])))

            def objective(trial):
                params = _suggest_optuna_params(trial, model_name)
                val_rmse, train_rmse = [], []
                for f, (x, v) in zip(folds, matrices):
                    model = build_model(model_name, config['seed'], config['n_cpu'])
                    model.set_params(**params)
                    model.fit(x, f['y_train'])
                    val_rmse.append(float(np.sqrt(np.mean((model.predict(v) - f['y_val']) ** 2))))
                    train_rmse.append(float(np.sqrt(np.mean((model.predict(x) - f['y_train']) ** 2))))
                trial.set_user_attr('fold_rmse', val_rmse)
                trial.set_user_attr('mean_train_rmse', float(np.mean(train_rmse)))
                trial.set_user_attr('mean_cv_rmse', float(np.mean(val_rmse)))
                trial.set_user_attr('std_cv_rmse', float(np.std(val_rmse)))
                return float(np.mean(val_rmse) + config['std_penalty'] * np.std(val_rmse))

            def report(study, trial):
                if (trial.number + 1) % 10 == 0 or trial.number == 0:
                    print(f'{name}: {trial.number + 1}/{config["n_trials"]}, best={study.best_value:.6f}', flush=True)

            study.optimize(objective, n_trials=config['n_trials'], callbacks=[report])
            best = study.best_trial
            result = dict(model=model_name, descriptor=descriptor, params=best.params,
                          objective=best.value, trial=best.number, **best.user_attrs)
            write_json(study_dir / 'best_params.json', result)
            study.trials_dataframe().to_csv(study_dir / 'trials.csv', index=False)
            results.append(result)
            write_json(output / 'search_results.json', sorted(results, key=lambda r: r['objective']))
    results.sort(key=lambda r: r['objective'])
    write_json(output / 'best_candidate.json', results[0])
    pd.DataFrame([{k: r[k] for k in ('model', 'descriptor', 'objective', 'mean_cv_rmse', 'std_cv_rmse')}
                  for r in results]).to_csv(output / 'cv_ranking.csv', index=False)
    return results[0]


def finalize(config, best, master, ids, frames, hashes, output):
    """Only called after CV has selected one candidate; holdouts never select it."""
    final = output / 'final'
    final.mkdir()  # Refuse to overwrite a previous fit/evaluation.
    components, labels = {}, []
    y = master.loc[ids['train'], 'DDG'].to_numpy(float)
    for feature in best['descriptor'].split('_'):
        frame = frames[feature]
        selector = fit_selector(frame.loc[ids['train']].to_numpy(float), y, frame.columns.tolist(),
                                feature, ids['train'], config['top_k'][feature])
        components[feature] = selector
        labels.extend(c for c in selector['selected_features'] if c not in CONDITIONS)
    labels.extend(CONDITIONS)
    if len(labels) != len(set(labels)):
        raise ValueError('Duplicate combined feature labels')
    selector_artifact = dict(dataset='Data_All4', target='ddg', components=components,
                             selected_features=labels, fit_ids=ids['train'], input_sha256=hashes)
    write_json(final / 'selector.json', selector_artifact)

    def matrix(names):
        return np.concatenate([transform(frames[f], names, s, conditions=False)
                               for f, s in components.items()] +
                              [master.loc[names, CONDITIONS].to_numpy(float)], axis=1)

    model = build_model(best['model'], config['seed'], config['n_cpu'])
    model.set_params(**best['params'])
    model.fit(matrix(ids['train']), y)
    model.aa_target, model.aa_target_column, model.aa_x_label = 'ddg', 'DDG', labels
    joblib.dump(model, final / 'model.pkl')
    payload = {}
    for split, names in ids.items():
        pred = model.predict(matrix(names))
        true = None if split == 'pool' else master.loc[names, 'DDG'].to_numpy(float)
        if true is not None:
            if not np.isfinite(true).all():
                raise ValueError(f'Invalid {split} DDG labels')
            payload[split] = metrics(true, pred)
        save_predictions(final / f'{split}_predictions.csv', split, names,
                         master.loc[names, 'BATCH'].astype(int).tolist(), true, pred)
    write_json(final / 'metrics.json', payload)
    write_json(final / 'run_manifest.json', dict(
        dataset='Data_All4', round=1, method='fold_local_selection_optuna',
        config=config, best_candidate=best, input_sha256=hashes,
        row_counts={s: len(v) for s, v in ids.items()}, split_ids=ids,
        feature_count=len(labels), metrics=payload))
    print(json.dumps(dict(output_dir=str(final), metrics=payload), indent=2), flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=PROJECT_ROOT / 'DataSet/Data_All4')
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--phase', choices=['all', 'search', 'finalize'], default='all',
                   help='finalize reads the saved run_config and best candidate from --output-dir')
    p.add_argument('--models', nargs='+', choices=['xgb', 'lgb', 'rf'], default=['xgb'])
    p.add_argument('--descriptors', nargs='+', choices=DESCRIPTORS + ['all'], default=['rdkit_xtb_acsf'])
    p.add_argument('--n-trials', type=int, default=200)
    p.add_argument('--cv', type=int, default=5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--n-cpu', type=int, default=5)
    p.add_argument('--std-penalty', type=float, default=0.1)
    p.add_argument('--rdkit-k', type=int, default=256)
    p.add_argument('--soap-k', type=int, default=256)
    p.add_argument('--acsf-k', type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    if args.phase == 'finalize' and args.output_dir is None:
        raise ValueError('finalize requires --output-dir from a completed search')
    output = (args.output_dir or PROJECT_ROOT / 'train/output/Data_All4' /
              ('tuned_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if args.phase == 'finalize':
        record = json.loads((output / 'run_config.json').read_text())
        config = record['config']
        best = json.loads((output / 'best_candidate.json').read_text())
        state = json.loads((output / 'status.json').read_text())
        if state['status'] != 'search_complete':
            raise ValueError('Only a completed, unevaluated search can be finalized')
    else:
        if args.n_trials < 1 or args.n_cpu < 1 or args.std_penalty < 0:
            raise ValueError('Invalid search budget/CPU/penalty')
        top_k = dict(TOP_K, rdkit=args.rdkit_k, soap=args.soap_k, acsf=args.acsf_k)
        if any(k is not None and k < 1 for k in top_k.values()):
            raise ValueError('Feature counts must be positive')
        config = dict(dataset_root=str(args.dataset_root.resolve()), models=list(dict.fromkeys(args.models)),
                      descriptors=DESCRIPTORS if 'all' in args.descriptors else list(dict.fromkeys(args.descriptors)),
                      cv=args.cv, seed=args.seed, n_trials=args.n_trials, n_cpu=args.n_cpu,
                      std_penalty=args.std_penalty, top_k=top_k)
        output.mkdir(parents=True, exist_ok=False)
    print(f'Run directory: {output}', flush=True)
    components = [f for f in RAW_FILES if any(f in d.split('_') for d in config['descriptors'])]
    try:
        master, ids, frames, hashes = load_data(Path(config['dataset_root']), components)
        if args.phase == 'finalize':
            if hashes != record['input_sha256']:
                raise ValueError('Dataset/manifest/raw features changed since search')
        else:
            write_json(output / 'run_config.json', dict(config=config, input_sha256=hashes,
                       code_sha256={str(p): digest(p) for p in
                                    (Path(__file__).resolve(), PROJECT_ROOT / 'src/util/train_tools.py')},
                       versions={m: __import__(m).__version__ for m in
                                 ('numpy', 'pandas', 'sklearn', 'optuna', 'xgboost', 'lightgbm')}))
            write_json(output / 'status.json', dict(status='searching'))
            best = search(config, master, ids, frames, output)
            write_json(output / 'status.json', dict(status='search_complete'))
        if args.phase in ('all', 'finalize'):
            finalize(config, best, master, ids, frames, hashes, output)
            write_json(output / 'status.json', dict(status='complete'))
    except Exception as exc:
        write_json(output / 'status.json', dict(status='failed', error=str(exc)))
        raise


if __name__ == '__main__':
    main()
