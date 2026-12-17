#!/usr/bin/env python3
"""从原始表及明确的结构映射重建清洗表；不推测 CONV 或产物名称。"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def prepare(output_dir: Path):
    raw = pd.read_csv(ROOT / 'raw/2026-11-27-478.csv')
    raw = raw.rename(columns={raw.columns[0]: 'DATA_ID'})
    if raw.DATA_ID.isna().any() or raw.DATA_ID.duplicated().any():
        raise ValueError('DATA_ID 必须唯一且非空')
    if not raw.BATCH.isin([0, 1]).all():
        raise ValueError('BATCH 必须为 0 或 1')
    if not np.isfinite(raw.EE).all() or not raw.EE.abs().lt(1).all():
        raise ValueError('EE 必须是 (-1,1) 内的小数')
    if not np.isfinite(raw.TEMP).all() or not raw.TEMP.gt(-273.15).all():
        raise ValueError('TEMP 必须是有效摄氏温度')
    data = raw.copy()
    entities = pd.read_csv(ROOT / 'data/entity_catalog.csv').set_index('name')
    extra = pd.read_csv(ROOT / 'data/extra_structures.csv').set_index('REA_NAME')
    for kind in ['CAT','SOL','PRO_R','PRO_S','REA']:
        col = kind + '_SMI'
        data[col] = data[col].fillna(data[kind + '_NAME'].map(entities.smiles))
        if kind in ['REA','PRO_R','PRO_S']:
            data[col] = data[col].fillna(data.REA_NAME.map(extra[col]))
        if data[col].isna().any():
            raise ValueError(f'{col} 存在未解析的结构')
    data['REA_SMI_SOURCE'] = np.where(raw.REA_SMI.notna(), 'raw', np.where(data.BATCH == 1, 'curated_mapping', 'derived_from_sdf'))
    # EE = (S - R)/(S + R); DDG = G_R^‡ - G_S^‡. Positive values favor S.
    derived = 2 * .001987 * (data.TEMP + 273.15) * np.arctanh(data.EE)
    data['DDG_RAW'] = raw.DDG
    data['DDG_DERIVED'] = derived
    missing = data.DDG.isna()
    data.loc[missing, 'DDG'] = derived[missing]
    data['DDG_SOURCE'] = np.where(missing, 'derived_from_EE', 'measured')
    data['CONV_RAW'] = raw.CONV
    data['CONV_SOURCE'] = np.where(raw.CONV.isna(), 'missing', 'measured')
    data['SOURCE_FILE'] = 'raw/2026-11-27-478.csv'
    columns = ['DATA_ID','CAT_NAME','SOL_NAME','PRO_R_NAME','PRO_S_NAME','REA_NAME','CAT_SMI','SOL_SMI','PRO_R_SMI','PRO_S_SMI','REA_SMI','REA_SMI_SOURCE','TEMP','PRESSURE','EE','DDG','DDG_RAW','DDG_DERIVED','DDG_SOURCE','CONV','CONV_RAW','CONV_SOURCE','BATCH','SOURCE_FILE']
    output_dir.mkdir(parents=True, exist_ok=True)
    data[columns].to_csv(output_dir / 'full_data_478.csv', index=False)
    data[list(raw.columns)].to_csv(output_dir / 'feature_input.csv', index=False)
    report = {'rows':len(data),'batch_counts':data.BATCH.value_counts().sort_index().to_dict(), 'ddg_filled':int(missing.sum()),'ddg_formula':'2 * 0.001987 * (TEMP + 273.15) * atanh(EE)', 'missing_conv':int(data.CONV.isna().sum()), 'measured_ddg_vs_derived_max_abs_diff':float(np.max(np.abs(data.loc[~missing,'DDG']-derived[~missing])))}
    (output_dir / 'preparation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data')
    prepare(parser.parse_args().output_dir)
