#!/usr/bin/env python3
"""Compare four models on common train, added 24 rows, fixed test and extra."""
import argparse
import json
import pickle
import sys
import tomllib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from util.feature_transform import transform_label_payload_from_raw, flatten_label_payload
from util.train_tools import build_model
from run_data_all4_experiment import metrics, save_predictions, sha256
from tune_data_all4 import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    base = ROOT / 'DataSet/Data_All4'
    cfg_path = ROOT / 'config/train/ddg/hyper_seed_1_test_0-2/search_optuna/seed_1_test_0-2/train_ml_xgb_rdkit_xtb_acsf.toml'
    cfg = tomllib.loads(cfg_path.read_text())
    old_dir = Path(cfg['Train']['data_x']).parent
    old_selector = json.loads((old_dir / 'selector.json').read_text())
    old_members = json.loads((old_dir.parent / 'rdkit/manifest.json').read_text())
    manifest = json.loads((base / 'manifest.json').read_text())
    master = pd.read_csv(manifest['merged_source']).set_index('DATA_ID', verify_integrity=True)
    old_ids = old_members['train_ids']
    assert len(old_ids) == 326 and master.loc[old_ids, 'BATCH'].eq(0).all()
    assert set(old_ids) <= set(manifest['train_ids'])
    new_ids = [name for name in manifest['train_ids'] if name not in set(old_ids)]
    assert len(new_ids) == 24 and master.loc[new_ids, 'BATCH'].eq(2).all()
    assert len(set(manifest['train_ids'])) == len(manifest['train_ids']) == 350
    assert old_members['test_ids'] == manifest['test_ids']
    assert len(manifest['extra_ids']) == 64
    assert master.loc[manifest['extra_ids'], 'BATCH'].eq(3).all()
    assert not set(old_ids) & set(manifest['test_ids'] + manifest['extra_ids'])
    assert not set(manifest['train_ids']) & set(manifest['test_ids'] + manifest['extra_ids'])
    # Ensure every component selector was fitted on the same original 326 rows.
    for path in old_selector['component_manifests']:
        component = json.loads(Path(path).read_text())
        assert component['train_ids'] == old_ids
        assert component['test_ids'] == manifest['test_ids']
    payload = old_selector['selected_label_payload']
    original = joblib.load(cfg['Train']['model_save'])
    labels = flatten_label_payload(payload)
    model_labels = original.aa_x_label
    assert (flatten_label_payload(model_labels) if isinstance(model_labels, dict) else model_labels) == labels
    assert original.aa_target == 'ddg'
    params = dict(cfg['Model']); assert params.pop('model_type') == 'xgb'
    for key, value in params.items():
        assert original.get_params()[key] == value
    with (old_dir / 'train_test_data_name.pkl').open('rb') as f:
        original_names = pickle.load(f)
    original_x = np.load(cfg['Train']['data_x'])
    original_y = np.load(cfg['Train']['data_y'])
    index = {str(name): i for i, name in enumerate(original_names)}
    train_indices = [index[name] for name in old_ids]
    np.testing.assert_allclose(original_y[train_indices], master.loc[old_ids, 'DDG'], rtol=1e-12)
    # Refit only the original 326 rows with the original, frozen feature selection.
    refit = build_model('xgb', cfg['Train']['seed'], cfg['Train']['n_cpu'])
    refit.set_params(**params)
    refit.fit(original_x[train_indices], original_y[train_indices])
    refit.aa_x_label, refit.aa_target = payload, 'ddg'
    np.testing.assert_allclose(refit.predict(original_x), original.predict(original_x), rtol=1e-7, atol=1e-8)
    raw_original = transform_label_payload_from_raw(base / '2_raw_features', payload, 'DDG', ids=original_names, require_target=True)
    np.testing.assert_allclose(raw_original['data_x'], original_x, rtol=1e-10, atol=1e-12)

    # Freeze the original feature columns/order; only add the 24 training rows.
    frozen_train = transform_label_payload_from_raw(
        base / '2_raw_features', payload, 'DDG', ids=manifest['train_ids'], require_target=True)
    np.testing.assert_allclose(frozen_train['data_y'], master.loc[manifest['train_ids'], 'DDG'], rtol=1e-12)
    frozen_index = {name: i for i, name in enumerate(manifest['train_ids'])}
    np.testing.assert_allclose(frozen_train['data_x'][[frozen_index[name] for name in old_ids]],
                               original_x[train_indices], rtol=1e-10, atol=1e-12)
    frozen = build_model('xgb', cfg['Train']['seed'], cfg['Train']['n_cpu'])
    frozen.set_params(**params)
    assert frozen.get_params() == refit.get_params()
    frozen.fit(frozen_train['data_x'], frozen_train['data_y'])
    frozen.aa_x_label, frozen.aa_target = payload, 'ddg'

    added_dir = ROOT / 'train/output/Data_All4/xgb_rdkit_xtb_acsf'
    added_payload = json.loads((base / '3_data_for_train/ddg/seed_1_test_0-2/rdkit_xtb_acsf/selector.json').read_text())['selected_label_payload']
    tuned_dir = ROOT / 'train/output/Data_All4/tuned_20261105_xgb_rdkit_xtb_acsf/final'
    tuned_selector = json.loads((tuned_dir / 'selector.json').read_text())
    tuned_payload = {f'label{i}_{feature}': [c for c in selector['selected_features'] if c not in ['TEMP', 'PRESSURE']]
                     for i, (feature, selector) in enumerate(tuned_selector['components'].items(), 1)}
    tuned_payload['label4_rdkit'] = ['TEMP', 'PRESSURE']
    candidates = [
        ('old_params_326', refit, payload, 326, None),
        ('old_params_350', joblib.load(added_dir / 'model_xgb_rdkit_xtb_acsf.pkl'), added_payload, 350, added_dir),
        ('tuned_params_350', joblib.load(tuned_dir / 'model.pkl'), tuned_payload, 350, tuned_dir),
        ('old_params_frozen_features_350', frozen, payload, 350, None),
    ]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results, sources = [], [cfg_path, Path(cfg['Train']['model_save']), old_dir / 'selector.json',
                            base / 'manifest.json', Path(manifest['merged_source']),
                            added_dir / 'model_xgb_rdkit_xtb_acsf.pkl', tuned_dir / 'model.pkl']
    prediction_deltas = {}
    splits = dict(train_common=old_ids, added_24=new_ids, test=manifest['test_ids'], extra=manifest['extra_ids'])
    aligned = master.loc[new_ids, ['BATCH', 'DDG']].rename(columns={'DDG': 'true_DDG'}).copy()
    for name, model, feature_payload, n_train, previous in candidates:
        actual_labels = model.aa_x_label
        assert (flatten_label_payload(actual_labels) if isinstance(actual_labels, dict) else actual_labels) == flatten_label_payload(feature_payload)
        assert model.aa_target == 'ddg'
        dest = output / name; dest.mkdir()
        write_json(dest / 'feature_labels.json', feature_payload)
        for split, names in splits.items():
            data = transform_label_payload_from_raw(base / '2_raw_features', feature_payload, 'DDG', ids=names, require_target=True)
            true = master.loc[names, 'DDG'].to_numpy(float)
            np.testing.assert_allclose(data['data_y'], true, rtol=1e-12)
            pred = np.asarray(model.predict(data['data_x']), dtype=float)
            if previous:
                previous_split = 'train' if split in ['train_common', 'added_24'] else split
                before = pd.read_csv(previous / f'{previous_split}_predictions.csv')
                if split in ['train_common', 'added_24']:
                    assert before.DATA_ID.is_unique
                    assert set(before.DATA_ID) == set(manifest['train_ids'])
                    before = before.set_index('DATA_ID').loc[names].reset_index()
                assert before.DATA_ID.tolist() == names
                np.testing.assert_allclose(before.true_DDG, true, rtol=1e-12)
                np.testing.assert_allclose(pred, before.pred_DDG, rtol=1e-7, atol=1e-8)
            elif name == 'old_params_326':
                old_pred = original.predict(data['data_x'])
                np.testing.assert_allclose(pred, old_pred, rtol=1e-7, atol=1e-8)
                prediction_deltas[split] = float(np.max(np.abs(pred - old_pred)))
            save_predictions(dest / f'{split}_predictions.csv', split, names, data['data_batch'], true, pred)
            seen = split == 'train_common' or (split == 'added_24' and n_train == 350)
            results.append(dict(variant=name, n_train=n_train, split=split,
                                seen_in_training=seen, **metrics(true, pred)))
            if split == 'added_24':
                aligned[f'{name}_pred_DDG'] = pred
                aligned[f'{name}_error'] = pred - true
                aligned[f'{name}_seen_in_training'] = seen
            sources.extend(Path(v) for v in data['source_files'].values())
    joblib.dump(refit, output / 'old_params_326/model.pkl')
    joblib.dump(frozen, output / 'old_params_frozen_features_350/model.pkl')
    aligned.to_csv(output / 'added_24_aligned_predictions.csv', index=True)
    frame = pd.DataFrame(results)
    frame.to_csv(output / 'comparison.csv', index=False)
    write_json(output / 'metrics.json', results)
    sources.extend(Path(v) for v in old_selector['component_manifests'])
    sources.extend([old_dir / 'train_test_data_name.pkl', Path(cfg['Train']['data_x']), Path(cfg['Train']['data_y']), Path(__file__),
                    base / '3_data_for_train/ddg/seed_1_test_0-2/rdkit_xtb_acsf/selector.json', tuned_dir / 'selector.json'])
    write_json(output / 'manifest.json', dict(
        old_train_ids=old_ids, full_train_ids=manifest['train_ids'],
        **{f'{split}_ids': ids for split, ids in splits.items()},
        old_params=params, seed=cfg['Train']['seed'], source_sha256={str(path): sha256(path) for path in set(sources)},
        refit_vs_saved_model_max_abs_prediction_difference=prediction_deltas,
        feature_policy='old_params_326 and old_params_frozen_features_350 share original 326-fitted columns/order; other models use their own 350-fitted selectors',
        frozen_feature_labels_identical=True,
        added_24_policy='Unseen by old_params_326; in-sample for the three 350-row models. Not a fair generalization comparison.',
        train_common_policy='In-sample predictions on the same original 326 BATCH=0 rows; not OOF or generalization metrics',
        hyperparameter_search=False))
    print(frame.to_string(index=False))
    print('Refit matches original model:', prediction_deltas)


if __name__ == '__main__':
    main()
