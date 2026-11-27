#!/usr/bin/env python3
"""Compare frozen old/new parameters with identical fold-local selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tomllib

import joblib
import numpy as np
import pandas as pd

from tune_data_all4 import (PROJECT_ROOT, load_data, prepare_folds, fold_matrices,
                           build_model, write_json, digest)


def summarize(rows: pd.DataFrame) -> dict:
    error = rows['pred_DDG'].to_numpy() - rows['true_DDG'].to_numpy()
    return dict(n=len(rows), rmse=float(np.sqrt(np.mean(error ** 2))),
                mae=float(np.mean(np.abs(error))), bias=float(np.mean(error)),
                sse=float(np.sum(error ** 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tuned-run', type=Path, default=PROJECT_ROOT /
                        'train/output/Data_All4/tuned_20261105_xgb_rdkit_xtb_acsf')
    parser.add_argument('--baseline-dir', type=Path, default=PROJECT_ROOT /
                        'train/output/Data_All4/xgb_rdkit_xtb_acsf')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cv-seeds', nargs='+', type=int, default=[1, 12, 42])
    parser.add_argument('--n-cpu', type=int, default=5)
    args = parser.parse_args()
    if len(set(args.cv_seeds)) != len(args.cv_seeds) or args.n_cpu < 1:
        raise ValueError('Seeds must be distinct; n_cpu must be positive')
    record = json.loads((args.tuned_run / 'run_config.json').read_text())
    config = record['config']
    candidate = json.loads((args.tuned_run / 'best_candidate.json').read_text())
    baseline_record = json.loads((args.baseline_dir / 'run_manifest.json').read_text())
    descriptor, model_name = candidate['descriptor'], candidate['model']
    if baseline_record['model'] != model_name or baseline_record['descriptor'] != descriptor:
        raise ValueError('Baseline model/descriptor must match the tuned candidate')
    cfg_path = Path(baseline_record['train_config'])
    old = dict(tomllib.loads(cfg_path.read_text())['Model'])
    assert old.pop('model_type') == model_name
    # Verify the config still describes the saved baseline model.
    baseline_path = args.baseline_dir / f'model_{model_name}_{descriptor}.pkl'
    saved_params = joblib.load(baseline_path).get_params()
    for key, value in old.items():
        if saved_params[key] != value:
            raise ValueError(f'Old configuration differs from saved model: {key}')
    params = dict(old=old, tuned=candidate['params'])
    master, ids, frames, hashes = load_data(Path(config['dataset_root']), descriptor.split('_'))
    if any(record['input_sha256'].get(path) != sha for path, sha in hashes.items()):
        raise ValueError('Input data changed since tuning')
    # This comparison uses only the 350 training rows; no holdout label enters a fit/metric.
    master = master.loc[ids['train']].copy()
    frames = {feature: frame.loc[ids['train']].copy() for feature, frame in frames.items()}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'comparison_manifest.json', dict(
        dataset='Data_All4', model=model_name, descriptor=descriptor,
        cv=config['cv'], cv_seeds=args.cv_seeds, model_seed=config['seed'],
        model_seed_policy='fixed across both candidates and all CV seeds',
        top_k=config['top_k'], std_penalty=config['std_penalty'], params=params,
        input_sha256=hashes, source_sha256={str(p): digest(p) for p in
            (cfg_path, baseline_path, args.tuned_run / 'best_candidate.json',
             Path(__file__), Path(__file__).with_name('tune_data_all4.py'))},
        excluded_splits=['test', 'extra', 'pool'], train_ids=ids['train'],
        note='Seed 1 was used to select tuned params; seeds 12/42 are sensitivity checks, not independent test sets.'))
    predictions, summaries, fold_metrics, fold_counts = [], [], [], []
    for seed in args.cv_seeds:
        root = output / f'cv_seed_{seed}'
        folds = prepare_folds(master, ids, frames, config['cv'], seed, config['top_k'], root)
        memberships = json.loads((root / 'cv_splits.json').read_text())
        if seed == config['seed']:
            assert memberships == json.loads((args.tuned_run / 'cv_splits.json').read_text())
            for path in (root / 'fold_selectors').rglob('*.json'):
                assert json.loads(path.read_text()) == json.loads(
                    (args.tuned_run / path.relative_to(root)).read_text())
        seed_rows = []
        for fold, membership in zip(folds, memberships):
            fold_id = membership['fold']
            val_ids = membership['validation_ids']
            fit_ids = membership['train_ids']
            assert not set(val_ids) & set(fit_ids)
            assert set(val_ids + fit_ids) == set(ids['train'])
            x, v = fold_matrices(fold, descriptor)
            fold_counts.append(dict(cv_seed=seed, fold=fold_id,
                train_batch_0=int(master.loc[fit_ids, 'BATCH'].eq(0).sum()),
                train_batch_2=int(master.loc[fit_ids, 'BATCH'].eq(2).sum()),
                val_batch_0=int(master.loc[val_ids, 'BATCH'].eq(0).sum()),
                val_batch_2=int(master.loc[val_ids, 'BATCH'].eq(2).sum())))
            for label, model_params in params.items():
                model = build_model(model_name, config['seed'], args.n_cpu)
                model.set_params(**model_params)
                model.fit(x, fold['y_train'])
                pred = np.asarray(model.predict(v), dtype=float)
                if not np.isfinite(pred).all():
                    raise ValueError('Non-finite predictions')
                part = pd.DataFrame(dict(cv_seed=seed, fold=fold_id, variant=label,
                    DATA_ID=val_ids, BATCH=master.loc[val_ids, 'BATCH'].to_numpy(int),
                    true_DDG=fold['y_val'], pred_DDG=pred))
                seed_rows.append(part)
                for group, data in [('all', part), ('batch_0', part[part.BATCH.eq(0)]),
                                    ('batch_2', part[part.BATCH.eq(2)])]:
                    fold_metrics.append(dict(cv_seed=seed, fold=fold_id, variant=label,
                                             group=group, **summarize(data)))
        data = pd.concat(seed_rows, ignore_index=True)
        for label in params:
            part = data[data.variant.eq(label)]
            assert len(part) == 350 and part.DATA_ID.nunique() == 350
            assert set(part.DATA_ID) == set(ids['train'])
            for group, subset in [('all', part), ('batch_0', part[part.BATCH.eq(0)]),
                                  ('batch_2', part[part.BATCH.eq(2)])]:
                summaries.append(dict(cv_seed=seed, variant=label, group=group, **summarize(subset)))
        predictions.append(data)
        print(f'Completed paired 5-fold CV, seed={seed}', flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    summary = pd.DataFrame(summaries)
    folds = pd.DataFrame(fold_metrics)
    scores = []
    for (seed, variant), f in folds[folds.group.eq('all')].groupby(['cv_seed', 'variant']):
        mean, std = float(f.rmse.mean()), float(f.rmse.std(ddof=0))
        scores.append(dict(cv_seed=int(seed), variant=variant, mean_fold_rmse=mean,
                           std_fold_rmse=std, objective=mean + config['std_penalty'] * std))
        if seed == config['seed'] and variant == 'tuned':
            np.testing.assert_allclose(f.sort_values('fold').rmse, candidate['fold_rmse'], rtol=1e-9)
    aggregate = summary.groupby(['variant', 'group'], sort=False).agg(
        n_per_seed=('n', 'first'), seeds=('cv_seed', 'count'),
        mean_oof_rmse=('rmse', 'mean'), std_oof_rmse=('rmse', 'std'),
        mean_oof_mae=('mae', 'mean')).reset_index()
    for name, frame in [('oof_predictions', predictions), ('per_seed_metrics', summary),
                        ('per_fold_metrics', folds), ('cv_objectives', pd.DataFrame(scores)),
                        ('fold_batch_counts', pd.DataFrame(fold_counts)), ('summary', aggregate)]:
        frame.to_csv(output / f'{name}.csv', index=False)
    print(aggregate.to_string(index=False), flush=True)
    print(pd.DataFrame(scores).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
