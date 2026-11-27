#!/usr/bin/env python3
"""Export Data_All3 REA-1 training and REA-2/3/4 test predictions plus metrics."""
from __future__ import annotations
import argparse, json, pickle, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from util.RegressMetrics import r_score, spearmanr_score

def metric_row(split, subgroup, true, pred):
    true = np.asarray(true, float); pred = np.asarray(pred, float)
    nonzero = np.abs(true) > 1e-12
    return {
        'split': split, 'group': subgroup, 'n': int(len(true)),
        'rmse': float(np.sqrt(mean_squared_error(true, pred))),
        'mae': float(mean_absolute_error(true, pred)),
        'r2': float(r2_score(true, pred)),
        'pearson_r': float(r_score(pred, true)),
        'spearman_r': float(spearmanr_score(pred, true)),
        'sign_accuracy_nonzero': float(np.mean(np.sign(true[nonzero]) == np.sign(pred[nonzero]))) if nonzero.any() else np.nan,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, default=ROOT/'DataSet/Data_All3/3_data_for_train/ddg/rea1_train_rea234_test/rdkit_xtb_acsf')
    ap.add_argument('--source-csv', type=Path, default=ROOT/'DataSet/Data_All3/full_data_rea1_train_rea234_test-20260922.csv')
    ap.add_argument('--model', type=Path, default=ROOT/'train/output/Data_All3/rea1_train_rea234_test/model_xgb_rdkit_xtb_acsf.pkl')
    args=ap.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    model=joblib.load(args.model)
    source=pd.read_csv(args.source_csv, low_memory=False); source['DATA_ID']=source['DATA_ID'].astype(str); source=source.set_index('DATA_ID', verify_integrity=True)
    rows=[]; metrics=[]
    for split, prefix in [('train','train'),('test','test')]:
        X=np.load(args.data_dir/f'{prefix}_data_x.npy'); y=np.load(args.data_dir/f'{prefix}_data_y.npy').reshape(-1)
        with (args.data_dir/f'{prefix}_data_name.pkl').open('rb') as f: ids=[str(x) for x in pickle.load(f)]
        pred=np.asarray(model.predict(X), dtype=float)
        meta=source.loc[ids].reset_index()
        frame=meta[['DATA_ID','REA_NAME','CAT_NAME','SOL_NAME','TEMP','PRESSURE','BATCH']].copy()
        frame.insert(0,'split',split); frame['DDG_experimental']=y; frame['DDG_predicted']=pred
        frame['error_pred_minus_experimental']=pred-y; frame['absolute_error']=abs(pred-y)
        frame.to_csv(out/f'{split}_predictions.csv', index=False)
        rows.append(frame)
        metrics.append(metric_row(split, 'pooled', y, pred))
        if split=='test':
            for rea in ['REA-2','REA-3','REA-4']:
                mask=meta.REA_NAME.eq(rea).to_numpy(); metrics.append(metric_row(split, rea, y[mask], pred[mask]))
    predictions=pd.concat(rows, ignore_index=True)
    predictions.to_csv(out/'all_predictions.csv', index=False)
    metrics_frame=pd.DataFrame(metrics); metrics_frame.to_csv(out/'metrics_table.csv', index=False)
    summary={
      'source_csv':str(args.source_csv), 'data_dir':str(args.data_dir), 'model':str(args.model),
      'train_rows':int((predictions.split=='train').sum()), 'test_rows':int((predictions.split=='test').sum()),
      'metrics':metrics,
    }
    (out/'table_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(metrics_frame.to_string(index=False))
    print('output:',out)
if __name__=='__main__': main()
