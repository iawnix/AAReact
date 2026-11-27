#!/usr/bin/env python3
"""Paired interventional TreeSHAP for frozen-feature 326/350-row models."""
import argparse
import json
import platform
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from util.feature_transform import transform_label_payload_from_raw, flatten_label_payload, ordered_label_items
from run_data_all4_experiment import sha256

VARIANTS = ['old_params_326', 'old_params_frozen_features_350']
SPLITS = ['extra', 'test', 'added_24']


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def table(frame, columns, digits=4):
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join(['---'] * len(columns)) + '|']
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append('| ' + ' | '.join(f'{v:.{digits}f}' if isinstance(v, float) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def feature_metadata(payload):
    rows = []
    for key, labels in ordered_label_items(payload):
        for label in labels:
            family = 'condition' if label in ['TEMP', 'PRESSURE'] else key.split('_', 1)[1]
            role = 'condition' if family == 'condition' else label.split('_', 1)[0]
            rows.append(dict(feature=label, family=family, role=role))
    return pd.DataFrame(rows)


def save_figure(fig, out, name):
    fig.savefig(out / f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(out / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def make_figures(out, extra, feature_stats, group_stats, sv, delta, base_delta, x, train_x, added_x, labels):
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
                         'font.size': 10, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False})
    blue, orange = '#3975A8', '#DC7D36'
    top = feature_stats.sort_values('mean_abs_delta_shap', ascending=False).head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout='constrained')
    yy = np.arange(len(top))
    axes[0].barh(yy - .18, top.mean_abs_shap_326, .35, label='326 条模型', color=blue)
    axes[0].barh(yy + .18, top.mean_abs_shap_350, .35, label='350 条模型', color=orange)
    axes[0].set_yticks(yy, top.feature); axes[0].legend()
    axes[0].set_xlabel('平均 |SHAP|（kcal/mol）')
    axes[0].set_title('同一批 extra 样本：特征贡献大小')
    axes[1].barh(yy, top.mean_abs_delta_shap, color='#528D82')
    axes[1].set_yticks(yy, top.feature)
    axes[1].set_xlabel('平均 |SHAP350 − SHAP326|（kcal/mol）')
    axes[1].set_title('贡献变化最大的 15 个特征（不等同于误差来源）')
    save_figure(fig, out, 'extra_feature_contributions')

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    ax = axes[0, 0]
    ax.scatter(extra.error_326, extra.error_350, c=np.where(extra.delta_se > 0, orange, blue), alpha=.8)
    lim = max(abs(extra[['error_326', 'error_350']].to_numpy()).max() * 1.08, .1)
    ax.plot([-lim, lim], [-lim, lim], color='gray', linestyle='--')
    ax.axhline(0, color='gray', lw=.5); ax.axvline(0, color='gray', lw=.5)
    ax.set(xlabel='326 条模型误差（预测 − 真实）', ylabel='350 条模型误差（预测 − 真实）',
           title='extra 误差：橙色为绝对误差增大')
    ordered = extra.sort_values('delta_se', ascending=False)
    axes[0, 1].bar(np.arange(len(ordered)), ordered.delta_se,
                   color=np.where(ordered.delta_se > 0, orange, blue))
    axes[0, 1].axhline(0, color='gray', lw=.7)
    axes[0, 1].set(xlabel='extra 样本（按平方误差增量排序）', ylabel='平方误差增量', title='下降集中在哪些样本')
    roles = group_stats[(group_stats.dimension == 'role') | (group_stats.dimension == 'reference')]
    axes[1, 0].barh(roles.group, roles.delta_mse_allocation,
                    color=np.where(roles.delta_mse_allocation > 0, orange, blue))
    axes[1, 0].axvline(0, color='gray', lw=.7)
    axes[1, 0].set(xlabel='MSE 增量的代数分摊（非因果效应）', title='按分子角色汇总（含基准值与数值残差）')
    ranked = feature_stats.sort_values('delta_mse_allocation', ascending=False).head(10).iloc[::-1]
    axes[1, 1].barh(ranked.feature, ranked.delta_mse_allocation, color=orange)
    axes[1, 1].set(xlabel='MSE 增量的代数分摊', title='正向误差增量分摊最大的特征')
    save_figure(fig, out, 'extra_error_changes')

    worst = np.argsort(-extra.delta_se.to_numpy())[:3]
    for rank, i in enumerate(worst, 1):
        chosen = np.argsort(-abs(delta[i]))[:10]
        display = [labels[j] for j in chosen] + ['其余特征合计', '基准值变化']
        old = list(sv[0][i, chosen]) + [float(sv[0][i].sum() - sv[0][i, chosen].sum()), 0.0]
        new = list(sv[1][i, chosen]) + [float(sv[1][i].sum() - sv[1][i, chosen].sum()), base_delta]
        shifts = np.array(new) - np.array(old)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout='constrained')
        yy = np.arange(len(display))
        axes[0].barh(yy - .18, old, .35, color=blue, label='326 条模型')
        axes[0].barh(yy + .18, new, .35, color=orange, label='350 条模型')
        axes[0].set_yticks(yy, display); axes[0].invert_yaxis(); axes[0].legend()
        axes[0].set_xlabel('SHAP；基准行单独显示基准差（kcal/mol）')
        axes[1].barh(yy, shifts, color=np.where(shifts >= 0, orange, blue))
        axes[1].set_yticks(yy, display); axes[1].invert_yaxis()
        axes[1].set_xlabel('对预测变化的贡献（350 − 326，kcal/mol）')
        for ax in axes: ax.axvline(0, color='gray', lw=.7)
        row = extra.iloc[i]
        fig.suptitle(f'{row.DATA_ID} | 真实 {row.true_DDG:.3f} | 预测 {row.pred_326:.3f} → {row.pred_350:.3f}\n'
                     f'平方误差增量 {row.delta_se:.3f}；右侧所有条目之和 = 预测变化 {row.delta_prediction:.3f}', fontsize=13)
        save_figure(fig, out, f'case_{rank}_{row.DATA_ID}')

    chosen = feature_stats.sort_values('delta_mse_allocation', ascending=False).head(6).index.to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    rng = np.random.default_rng(1)
    for ax, j in zip(axes.flat, chosen):
        vals = [train_x[:, j], added_x[:, j], x[:, j]]
        ax.boxplot(vals, tick_labels=['原 train 326', '新增 24', 'extra 64'], showfliers=False)
        for k, (v, color) in enumerate(zip(vals, [blue, orange, '#528D82']), 1):
            ax.scatter(k + rng.uniform(-.14, .14, len(v)), v, color=color, alpha=.35, s=9)
        ax.set_title(labels[j]); ax.set_ylabel('原始特征值')
    fig.suptitle('正向误差增量分摊前六个特征的取值分布（描述性对照）', fontsize=13)
    save_figure(fig, out, 'feature_distributions')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison-dir', type=Path, default=ROOT / 'train/output/Data_All4/four_way_comparison_20261105')
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    comparison, out = args.comparison_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'status.json', {'status': 'running'})
    manifest_path = comparison / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    model_paths = [comparison / v / 'model.pkl' for v in VARIANTS]
    models = [joblib.load(path) for path in model_paths]
    payload = models[0].aa_x_label
    assert payload == models[1].aa_x_label
    assert all(model.aa_target == 'ddg' for model in models)
    for key, value in models[0].get_params().items():
        other = models[1].get_params()[key]
        assert value == other or (isinstance(value, float) and isinstance(other, float) and np.isnan(value) and np.isnan(other)), key
    labels = flatten_label_payload(payload)
    assert len(labels) == len(set(labels)) == 443
    meta = feature_metadata(payload)
    train_ids = manifest['train_common_ids']
    split_ids = {split: manifest[f'{split}_ids'] for split in SPLITS}
    assert len(train_ids) == 326
    all_ids = train_ids + sum(split_ids.values(), [])
    assert len(all_ids) == len(set(all_ids))
    raw = transform_label_payload_from_raw(ROOT / 'DataSet/Data_All4/2_raw_features', payload, 'DDG', ids=all_ids, require_target=True)
    dataset_manifest = ROOT / 'DataSet/Data_All4/manifest.json'
    master_path = Path(json.loads(dataset_manifest.read_text())['merged_source'])
    master = pd.read_csv(master_path).set_index('DATA_ID', verify_integrity=True)
    np.testing.assert_allclose(raw['data_y'], master.loc[all_ids, 'DDG'], rtol=1e-12)
    train_x, eval_x = raw['data_x'][:326], raw['data_x'][326:]
    eval_ids = all_ids[326:]
    truth = raw['data_y'][326:]
    masker = shap.maskers.Independent(train_x, max_samples=len(train_x))
    values, bases, predictions, residuals = [], [], [], []
    sources = [manifest_path, dataset_manifest, master_path, Path(__file__), *model_paths,
               *[Path(path) for path in raw['source_files'].values()]]
    for variant, model in zip(VARIANTS, models):
        print(f'Computing {variant}: {len(eval_x)} explained rows, 326 shared background rows', flush=True)
        explainer = shap.TreeExplainer(model, data=masker, feature_perturbation='interventional', model_output='raw')
        np.testing.assert_array_equal(explainer.data, train_x)
        sv = np.asarray(explainer.shap_values(eval_x, check_additivity=True), dtype=float)
        base = float(explainer.expected_value)
        pred = np.asarray(model.predict(eval_x), dtype=float)
        assert sv.shape == eval_x.shape and np.isfinite(sv).all()
        resid = pred - (base + sv.sum(axis=1))
        np.testing.assert_allclose(resid, 0, atol=1e-5, rtol=0)
        np.testing.assert_allclose(base, np.asarray(model.predict(train_x), dtype=float).mean(), atol=1e-5, rtol=0)
        offset = 0
        for split, ids in split_ids.items():
            previous_path = comparison / variant / f'{split}_predictions.csv'
            before = pd.read_csv(previous_path)
            assert before.DATA_ID.tolist() == ids
            np.testing.assert_allclose(pred[offset:offset+len(ids)], before.pred_DDG, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(truth[offset:offset+len(ids)], before.true_DDG, atol=1e-12, rtol=1e-12)
            offset += len(ids)
            sources.append(previous_path)
        pd.DataFrame(sv, index=pd.Index(eval_ids, name='DATA_ID'), columns=labels).to_csv(out / f'{variant}_shap.csv')
        values.append(sv); bases.append(base); predictions.append(pred); residuals.append(resid)
    delta = values[1] - values[0]
    base_delta = bases[1] - bases[0]
    residual_delta = residuals[1] - residuals[0]
    pred_delta = predictions[1] - predictions[0]
    np.testing.assert_allclose(base_delta + delta.sum(axis=1) + residual_delta, pred_delta, atol=1e-12, rtol=1e-12)
    pd.DataFrame(delta, index=pd.Index(eval_ids, name='DATA_ID'), columns=labels).to_csv(out / 'delta_shap.csv')
    errors = [pred - truth for pred in predictions]
    multiplier = errors[1] + errors[0]
    allocation = delta * multiplier[:, None]
    base_allocation = base_delta * multiplier
    residual_allocation = residual_delta * multiplier
    delta_se = errors[1]**2 - errors[0]**2
    np.testing.assert_allclose(allocation.sum(axis=1) + base_allocation + residual_allocation, delta_se, atol=1e-12, rtol=1e-12)
    sample = master.loc[eval_ids, ['BATCH', 'REA_NAME', 'CAT_NAME', 'SOL_NAME', 'TEMP', 'PRESSURE']].reset_index()
    sample['split'] = sum(([split] * len(ids) for split, ids in split_ids.items()), [])
    for key, value in dict(true_DDG=truth, pred_326=predictions[0], pred_350=predictions[1],
                           error_326=errors[0], error_350=errors[1], delta_prediction=pred_delta,
                           delta_abs_error=abs(errors[1])-abs(errors[0]), delta_se=delta_se,
                           base_delta=base_delta, sum_delta_shap=delta.sum(axis=1),
                           numerical_residual=residual_delta).items(): sample[key] = value
    sample.to_csv(out / 'sample_changes.csv', index=False)
    feature_frames, group_rows, summaries = [], [], []
    for split in SPLITS:
        mask = sample.split.eq(split).to_numpy()
        rows = sample.loc[mask]
        stats = meta.copy(); stats.insert(0, 'split', split)
        stats['mean_abs_shap_326'] = abs(values[0][mask]).mean(axis=0)
        stats['mean_abs_shap_350'] = abs(values[1][mask]).mean(axis=0)
        stats['mean_delta_shap'] = delta[mask].mean(axis=0)
        stats['mean_abs_delta_shap'] = abs(delta[mask]).mean(axis=0)
        stats['delta_mse_allocation'] = allocation[mask].mean(axis=0)
        feature_frames.append(stats)
        for dimension in ['family', 'role']:
            for group in meta[dimension].unique():
                columns = meta[dimension].eq(group).to_numpy()
                group_rows.append(dict(split=split, dimension=dimension, group=group,
                    n_features=int(columns.sum()),
                    mean_abs_group_shap_326=float(abs(values[0][mask][:, columns].sum(axis=1)).mean()),
                    mean_abs_group_shap_350=float(abs(values[1][mask][:, columns].sum(axis=1)).mean()),
                    mean_delta_shap=float(delta[mask][:, columns].sum(axis=1).mean()),
                    mean_abs_group_delta_shap=float(abs(delta[mask][:, columns].sum(axis=1)).mean()),
                    delta_mse_allocation=float(allocation[mask][:, columns].sum(axis=1).mean())))
        for group, contribution, change in [('baseline', base_allocation, np.full(len(sample), base_delta)),
                                             ('numerical residual', residual_allocation, residual_delta)]:
            group_rows.append(dict(split=split, dimension='reference', group=group,
                                   mean_delta_shap=float(change[mask].mean()), delta_mse_allocation=float(contribution[mask].mean())))
        summary = dict(split=split, n=int(mask.sum()), rmse_326=float(np.sqrt(np.mean(errors[0][mask]**2))),
            rmse_350=float(np.sqrt(np.mean(errors[1][mask]**2))),
            mae_326=float(abs(errors[0][mask]).mean()), mae_350=float(abs(errors[1][mask]).mean()),
            bias_326=float(errors[0][mask].mean()), bias_350=float(errors[1][mask].mean()),
            mean_prediction_delta=float(pred_delta[mask].mean()),
            mean_abs_prediction_delta=float(abs(pred_delta[mask]).mean()),
            worsened=int((rows.delta_se > 1e-12).sum()), improved=int((rows.delta_se < -1e-12).sum()),
            delta_mse=float(rows.delta_se.mean()), delta_sse=float(rows.delta_se.sum()),
            positive_sse_change=float(rows.delta_se.clip(lower=0).sum()),
            negative_sse_change=float(rows.delta_se.clip(upper=0).sum()),
            top5_positive_sse_share=float(rows.delta_se.nlargest(5).clip(lower=0).sum()/rows.delta_se.clip(lower=0).sum()) if (rows.delta_se > 0).any() else 0.0)
        summaries.append(summary)
    feature_stats = pd.concat(feature_frames, ignore_index=True)
    groups = pd.DataFrame(group_rows)
    feature_stats.to_csv(out / 'feature_contribution_changes.csv', index=False)
    groups.to_csv(out / 'group_contribution_changes.csv', index=False)
    pd.DataFrame(summaries).to_csv(out / 'split_summary.csv', index=False)
    write_json(out / 'summary.json', {'base_326': bases[0], 'base_350': bases[1], 'base_delta': base_delta, 'splits': summaries})
    extra_mask = sample.split.eq('extra').to_numpy()
    extra = sample.loc[extra_mask].reset_index(drop=True)
    extra.sort_values('delta_se', ascending=False).to_csv(out / 'extra_samples_ranked.csv', index=False)
    extra_stats = feature_frames[0]
    distribution_rows = []
    train_min, train_max, train_sd = train_x.min(axis=0), train_x.max(axis=0), train_x.std(axis=0)
    for split in ['added_24', 'extra', 'test']:
        mask = sample.split.eq(split).to_numpy(); xx = eval_x[mask]
        for j, label in enumerate(labels):
            distribution_rows.append(dict(split=split, feature=label, family=meta.iloc[j].family, role=meta.iloc[j].role,
                train_min=train_min[j], train_max=train_max[j], train_mean=train_x[:, j].mean(), train_std=train_sd[j],
                split_min=xx[:, j].min(), split_max=xx[:, j].max(), split_mean=xx[:, j].mean(),
                standardized_mean_shift=(xx[:, j].mean()-train_x[:, j].mean())/train_sd[j] if train_sd[j] > 0 else None,
                outside_train_range_fraction=float(((xx[:, j] < train_min[j]) | (xx[:, j] > train_max[j])).mean())))
    distributions = pd.DataFrame(distribution_rows)
    distributions.to_csv(out / 'feature_distributions.csv', index=False)
    coverage = []
    for split, ids in {'train_common': train_ids, **split_ids}.items():
        for field in ['REA_NAME', 'CAT_NAME', 'SOL_NAME', 'TEMP', 'PRESSURE']:
            for value, n in master.loc[ids, field].value_counts(dropna=False).items():
                coverage.append(dict(split=split, field=field, value=value, n=int(n),
                                     seen_in_original_train=bool(master.loc[train_ids, field].eq(value).any())))
    pd.DataFrame(coverage).to_csv(out / 'metadata_coverage.csv', index=False)
    for field in ['REA_NAME', 'CAT_NAME', 'SOL_NAME']:
        ag = extra.groupby(field).agg(n=('DATA_ID', 'size'), delta_sse=('delta_se', 'sum'),
            mean_prediction_delta=('delta_prediction', 'mean'), mean_abs_error_delta=('delta_abs_error', 'mean'))
        for variant in ['326', '350']:
            ag[f'rmse_{variant}'] = extra.groupby(field)[f'error_{variant}'].apply(lambda v: np.sqrt(np.mean(v**2)))
        ag['worsened'] = extra.groupby(field).delta_se.apply(lambda v: int((v > 1e-12).sum()))
        ag.sort_values('delta_sse', ascending=False).to_csv(out / f'extra_by_{field}.csv')
    worst_cat = extra.groupby('CAT_NAME').delta_se.sum().idxmax()
    subgroup_rows = []
    for name, rows in [(worst_cat, extra[extra.CAT_NAME.eq(worst_cat)]),
                       ('其余 extra', extra[~extra.CAT_NAME.eq(worst_cat)])]:
        subgroup_rows.append(dict(group=name, n=len(rows),
            rmse_326=float(np.sqrt(np.mean(rows.error_326**2))), rmse_350=float(np.sqrt(np.mean(rows.error_350**2))),
            worsened=int((rows.delta_se > 1e-12).sum()), delta_sse=float(rows.delta_se.sum())))
    subgroup_stats = pd.DataFrame(subgroup_rows)
    subgroup_stats.to_csv(out / 'worst_catalyst_subgroups.csv', index=False)
    matching_keys = ['REA_NAME', 'SOL_NAME', 'TEMP', 'PRESSURE']
    paired = extra[extra.CAT_NAME.eq(worst_cat)].merge(sample[sample.split.eq('added_24')],
        on=matching_keys, suffixes=('_extra', '_added'))
    paired.to_csv(out / 'matched_added_extra.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained', sharey=True)
    for ax, suffix, title in zip(axes, ['added', 'extra'], ['新增数据（350 条模型已训练）', 'extra（未参与训练）']):
        if len(paired):
            yy = np.arange(len(paired))
            for field, color, label in [('true_DDG', '#303030', '真实 DDG'), ('pred_326', '#3975A8', '326 条模型'), ('pred_350', '#DC7D36', '350 条模型')]:
                ax.plot(yy, paired[f'{field}_{suffix}'], 'o-', color=color, label=label, alpha=.85)
            ax.set_xticks(yy, paired.REA_NAME, rotation=45)
            cats = ', '.join(paired[f'CAT_NAME_{suffix}'].unique())
            ax.set_title(f'{title}：{cats}'); ax.legend(); ax.axhline(0, color='gray', lw=.7)
            ax.set_ylabel('DDG（kcal/mol）')
    fig.suptitle('相同反应物、溶剂、温度和压力，催化剂不同的配对对照', fontsize=13)
    # This plot precedes make_figures, so set the CJK font explicitly.
    from matplotlib import font_manager
    for artist in fig.findobj(matplotlib.text.Text):
        artist.set_fontproperties(font_manager.FontProperties(family='Noto Sans CJK JP', size=artist.get_fontsize()))
    save_figure(fig, out, 'matched_catalyst_predictions')
    top_ids = extra.nlargest(3, 'delta_se').DATA_ID.tolist()
    case_rows = []
    for data_id in top_ids:
        i = eval_ids.index(data_id)
        for j, label in enumerate(labels):
            case_rows.append(dict(DATA_ID=data_id, feature=label, family=meta.iloc[j].family, role=meta.iloc[j].role,
                feature_value=eval_x[i, j], shap_326=values[0][i,j], shap_350=values[1][i,j],
                delta_shap=delta[i,j], delta_squared_error_allocation=allocation[i,j]))
    pd.DataFrame(case_rows).to_csv(out / 'worst_cases_feature_details.csv', index=False)
    np.savez_compressed(out / 'analysis_arrays.npz', background_x=train_x, evaluation_x=eval_x,
                         shap_326=values[0], shap_350=values[1], baseline=np.array(bases),
                         predictions=np.array(predictions), truth=truth)
    write_json(out / 'manifest.json', dict(background_ids=train_ids, evaluation_ids=eval_ids,
        split_ids=split_ids, feature_labels=labels, variants=VARIANTS,
        method='TreeExplainer / interventional / model_output=raw; all 326 shared background rows, no subsampling',
        versions=dict(python=platform.python_version(), shap=shap.__version__, xgboost=xgboost.__version__, numpy=np.__version__),
        source_sha256={str(path): sha256(path) for path in sorted(set(sources))},
        max_abs_additivity_residual=[float(abs(r).max()) for r in residuals],
        error_allocation='delta_SHAP_j * (error_350 + error_326); algebraic decomposition, not causal or loss SHAP',
        models_retrained=False))
    make_figures(out, extra, extra_stats, groups[groups.split == 'extra'],
                 [v[extra_mask] for v in values], delta[extra_mask], base_delta,
                 eval_x[extra_mask], train_x, eval_x[sample.split.eq('added_24')], labels)
    s = summaries[0]
    positive = extra_stats.nlargest(8, 'delta_mse_allocation')
    report = f'''# 固定旧特征和旧参数：加入 24 条数据后的 SHAP 对照

## 核心结果

只比较 A（326 条训练）与 D（350 条训练），两组相同的 443 个特征及列顺序、参数和随机种子。
模型来自 `{comparison}`，本次仅解释已保存模型，没有重新训练或调参。

extra RMSE 从 {s['rmse_326']:.4f} 升至 {s['rmse_350']:.4f}，MAE 从 {s['mae_326']:.4f} 升至 {s['mae_350']:.4f}。
64 条中 {s['worsened']} 条绝对误差增大，{s['improved']} 条减小。
平均有符号误差（预测减真实）从 {s['bias_326']:.4f} 变为 {s['bias_350']:.4f}；
平均预测变化为 {s['mean_prediction_delta']:+.4f}，平均绝对预测变化为 {s['mean_abs_prediction_delta']:.4f}。
恶化最大的 5 条占所有正向平方误差增量的 {100*s['top5_positive_sse_share']:.1f}%，
此比例分母不包含改善样本的负增量，不是净增量比例。

{table(pd.DataFrame(summaries), ['split','n','rmse_326','rmse_350','mae_326','mae_350','worsened','improved'])}

新增 24 条在 A 中未见、在 D 中参与训练，其误差下降是训练内拟合变化，不能作泛化提升证据。

## 共同背景与分解方法

使用完整公共 326 条作为两组相同的背景，未抽样；显式设置 interventional TreeSHAP、raw DDG 输出。
两组基准值分别为 {bases[0]:.6f}、{bases[1]:.6f}，基准变化为 {base_delta:+.6f} kcal/mol。
每个样本满足：预测变化 = 基准变化 + 所有特征的 SHAP 变化 + 数值残差。
单模型重构最大绝对残差分别为 {abs(residuals[0]).max():.2e}、{abs(residuals[1]).max():.2e}，
源自树计算的浮点精度；预测同时核对了上一次实验保存文件。

为了把贡献变化与实际误差关联，令 eA/eD 为预测减真实，按恒等式分解：
`eD² − eA² = (eD + eA) × (预测D − 预测A)`。
每个特征的分摊为 `(eD + eA) × ΔSHAP`，另保留基准与数值残差项。
这是对已发生误差变化的代数分摊，不是因果效应，也不是对平方损失单独计算的 SHAP。
正数表示这一分量在本次分解中增加误差，负数表示抵消；各项可相互抵消。

## extra 特征变化

正向 MSE 增量分摊最大的八个特征：

{table(positive, ['feature','family','role','mean_abs_shap_326','mean_abs_shap_350','mean_delta_shap','delta_mse_allocation'])}

分子角色汇总（REA=反应物、CAT=催化剂、SOL=溶剂、condition=温度/压力）：

{table(groups[(groups.split == 'extra') & groups.dimension.isin(['role','reference'])], ['group','mean_delta_shap','delta_mse_allocation'])}

![特征贡献变化](extra_feature_contributions.png)
![误差变化及分摊](extra_error_changes.png)

## 恶化样本

按平方误差增量排序的前五条：

{table(extra.nlargest(5, 'delta_se'), ['DATA_ID','REA_NAME','CAT_NAME','SOL_NAME','true_DDG','pred_326','pred_350','delta_se'])}

'''
    for rank, data_id in enumerate(top_ids, 1):
        report += f'![{data_id} 的贡献对照](case_{rank}_{data_id}.png)\n\n'
    report += f'''## 重点定位：催化剂组合差异

按 extra 平方误差净增量排序，{worst_cat} 组最大。拆分后的指标如下：

{table(subgroup_stats, ['group','n','rmse_326','rmse_350','worsened','delta_sse'])}

这是观察结果后进行的诊断分组，未从原评估中剔除任何样本；整体 RMSE 仍报告全部 64 条。
组内多条样本共享催化剂和条件，不能当作互相独立的随机重复来推断统计显著性。

新增 24 条的催化剂为 {', '.join(sample[sample.split.eq('added_24')].CAT_NAME.unique())}，
extra 催化剂为 {', '.join(extra.CAT_NAME.unique())}。
两部分的反应物集合相同，但催化剂覆盖不同；每个新反应物只有三条新增训练记录。
在最差催化剂组与新增数据间，按反应物、溶剂、温度、压力匹配得到 {len(paired)} 对记录。

![不同催化剂的配对预测](matched_catalyst_predictions.png)

配对表记录了两组的真实值和预测，说明应检查同一新反应物在不同催化剂下的响应差异。
这与“模型在少量催化剂上学到的新反应物响应，没有稳定推广到其他催化剂组合”的解释相符，
但当前没有计算因果效应或 SHAP 交互值，不能证明某一特征或某一新增样本是唯一原因。

'''
    report += '''## 特征分布与解释边界

下图展示正向误差增量分摊前六个特征在原 326 条、新增 24 条和 extra 上的分布。
完整表包含均值、范围、相对原 train 标准差的均值偏移及超出原 train 范围的比例。
范围重合并不等于联合分布相同；超出范围也不自动意味着标签有误。
metadata_coverage.csv 记录反应物、催化剂、溶剂、温度、压力的覆盖，便于检查组合差异。

![特征分布](feature_distributions.png)

SHAP 描述模型如何使用特征，不证明化学因果关系。相关描述符会分摊贡献，
interventional 背景替换也可能形成实际未出现的特征组合；应优先结合角色/描述符家族汇总看。
这里的分组是逐列 SHAP 求和，不是重新计算的分组 Shapley 值。
报告针对本次固定划分和两个已拟合模型，不推广为“新数据必然有害”。
extra 已被多次查看，当前为诊断分析，不是未接触的盲测；本次未用 extra 重新选择模型或特征。

## 文件与复现

- sample_changes.csv / extra_samples_ranked.csv：预测、真实值、误差及变化，包含化学分组信息。
- feature_contribution_changes.csv / group_contribution_changes.csv：三类评估集的特征/组贡献变化及误差代数分摊。
- *_shap.csv / delta_shap.csv：逐样本、逐特征 SHAP 与差值。
- worst_cases_feature_details.csv：最差三例的全部特征值、两模型 SHAP 和误差分摊。
- feature_distributions.csv / metadata_coverage.csv / extra_by_*.csv：分布和分组结果。
- worst_catalyst_subgroups.csv / matched_added_extra.csv：最大误差增量催化剂组与新增数据的配对诊断。
- analysis_arrays.npz / manifest.json：完整背景与解释矩阵、样本 ID、特征顺序、版本、源文件哈希及加和核对。
- PNG/SVG：可直接查看或导出的图。

```bash
MPLCONFIGDIR=/tmp/aareact-mpl \\
/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python \\
  train/script/analyze_data_all4_shap.py \\
  --output-dir train/analysis/Data_All4/shap_frozen_features_repeat
```

输出目录须不存在；原模型及其预测文件保持不变。
'''
    (out / 'README.md').write_text(report)
    write_json(out / 'status.json', {'status': 'complete'})
    print(json.dumps({'base_delta': base_delta, 'extra': s, 'top_features': positive.feature.tolist()}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
