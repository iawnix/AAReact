#!/usr/bin/env python3
"""核对已保存模型的划分误差，并固定划分对照模型随机种子；不覆盖模型。"""
from pathlib import Path
import sys,pickle,json,tomllib
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split
from sklearn.base import clone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'train/script'))
from predict_new_data import flatten_labels
out=ROOT/'train/analysis/DataSet/seed_diagnosis';out.mkdir(parents=True,exist_ok=True)
src=pd.read_csv(ROOT/'DataSet/data/full_data_478.csv').set_index('DATA_ID')
metrics=pd.read_csv(ROOT/'train/analysis/DataSet/train_metrics/training_metrics.csv')
records=[];samples=[];cache={};features={}
for row in metrics.itertuples():
 d=ROOT/'DataSet/3_data_for_train/ddg'/row.split/row.descriptor
 x=np.load(d/'train_test_data_x.npy');y=np.load(d/'train_test_data_y.npy');names=np.array(pickle.loads((d/'train_test_data_name.pkl').read_bytes()))
 batches=pickle.loads((d/'train_test_data_batch.pkl').read_bytes());assert set(batches)=={0}
 tr,te=train_test_split(np.arange(len(y)),test_size=row.test_size,random_state=row.seed)
 man=json.loads((d.parent/'rdkit/manifest.json').read_text());assert names[tr].tolist()==man['train_ids'];assert names[te].tolist()==man['test_ids']
 m=joblib.load(ROOT/'train/runs/DataSet/models/ddg/hyper_seed_1_test_0-2/search_optuna'/row.split/'xgb_rdkit_xtb_acsf.pkl')
 labels=flatten_labels(pickle.loads((d/'train_test_x_label.pkl').read_bytes()));assert labels==flatten_labels(m.aa_x_label)
 p=m.predict(x);err=(p[te]-y[te])**2
 rmse=float(np.sqrt(err.mean()));assert abs(rmse-row.RMSE_test)<1e-6,(row.split,rmse,row.RMSE_test)
 z=src.loc[names[te],['CAT_NAME','SOL_NAME','REA_NAME','TEMP','PRESSURE','CONV']].copy();z['split']=row.split;z['truth']=y[te];z['pred']=p[te];z['abs_error']=np.abs(p[te]-y[te]);z['squared_error']=err;z['SSE_share']=err/err.sum()
 z['same_cat_in_train']=z.CAT_NAME.map(src.loc[names[tr],'CAT_NAME'].value_counts()).fillna(0).astype(int)
 samples.append(z.reset_index());features[row.split]=set(labels)
 record=dict(split=row.split,seed=row.seed,test_size=row.test_size,n_train=len(tr),n_test=len(te),n_features=x.shape[1],RMSE_train=float(np.sqrt(np.mean((p[tr]-y[tr])**2))),RMSE_test=rmse,MAE_test=float(np.sqrt(err).mean()),top5_SSE_share=float(np.sort(err)[-5:].sum()/err.sum()),test_abs_error_gt_1=int((np.sqrt(err)>1).sum()),test_unseen_cat=int((z.same_cat_in_train==0).sum()),test_y_mean=float(y[te].mean()),test_y_std=float(y[te].std()),train_y_mean=float(y[tr].mean()),train_y_std=float(y[tr].std()))
 records.append(record);cache[row.split]=(x,y,tr,te,m)
 print(row.split,'rmse',round(rmse,4),'top5share',round(record['top5_SSE_share'],3),'unseen cat',record['test_unseen_cat'])
 if row.test_size==.2 or row.seed==42:
  print(z.sort_values('abs_error',ascending=False).head(8).to_string())
pd.DataFrame(records).to_csv(out/'split_summary.csv',index=False)
all_samples=pd.concat(samples,ignore_index=True);all_samples.to_csv(out/'test_predictions.csv',index=False)
print('BASELINE same combination:')
b=pd.read_csv(ROOT/'train/analysis/baseline/train_metrics/training_metrics.csv');print(b[(b.model=='xgb')&(b.descriptor=='rdkit_xtb_acsf')][['seed','test_size','RMSE_test']].to_string(index=False))
print('Feature overlaps with seed1 at .2:')
a=features['seed_1_test_0-2']
for seed in [12,42]:
 f=features[f'seed_{seed}_test_0-2'];print(seed,len(a&f),len(a-f),len(f-a))
# Fix data split/selected features/hyperparameters, vary estimator RNG only.
res=[]
for split,(x,y,tr,te,m) in cache.items():
 if not split.endswith('test_0-2'):continue
 for model_seed in [1,12,42]:
  mm=clone(m).set_params(random_state=model_seed,n_jobs=1);mm.fit(x[tr],y[tr]);p=mm.predict(x[te]);rmse=float(np.sqrt(np.mean((p-y[te])**2)))
  res.append(dict(split=split,model_seed=model_seed,RMSE_test=rmse))
pd.DataFrame(res).to_csv(out/'model_seed_control.csv',index=False);print('MODEL RNG CONTROL',pd.DataFrame(res).to_string(index=False))
