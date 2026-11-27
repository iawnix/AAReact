import json,sys,pickle
from pathlib import Path
import pandas as pd,numpy as np,joblib
from sklearn.model_selection import train_test_split
r=Path(__file__).resolve().parents[2];run=r/'train/runs/baseline'
metrics=pd.read_csv(r/'train/analysis/baseline/train_metrics/training_metrics.csv')
rows=[]
for row in metrics.itertuples():
 d=run/'inputs'/row.target/row.split/row.descriptor
 x=np.load(d/'train_test_data_x.npy');y=np.load(d/'train_test_data_y.npy')
 train,test=train_test_split(np.arange(len(y)),random_state=int(row.seed),test_size=row.test_size)
 m=joblib.load(run/'models'/row.target/f'hyper_{row.hyper_split}'/f'search_{row.search_method}'/row.split/f'{row.model}_{row.descriptor}.pkl')
 m.set_params(n_jobs=1)
 pred=m.predict(x)
 rmse=float(np.sqrt(np.mean((pred[test]-y[test])**2)))
 rows.append(abs(rmse-row.RMSE_test))
 if row.split=='seed_1_test_0-2' and row.model=='xgb' and row.descriptor=='rdkit_xtb_acsf':
  ids=pickle.loads((d/'train_test_data_name.pkl').read_bytes())
  saved=pd.read_csv(r/'train/analysis/baseline/primary_model/selected_model_train_test_predictions.csv')
  current=pd.Series(pred,index=ids).loc[saved.DATA_ID].to_numpy()
  primary_error=float(np.max(np.abs(current-saved.y_pred.to_numpy())))
assert len(rows)==405
assert max(rows)<1e-7,(max(rows),primary_error)
assert primary_error<1e-7,primary_error
report={'models_verified':len(rows),'maximum_test_rmse_difference':max(rows),'primary_maximum_prediction_difference':primary_error,'status':'passed','note':'使用配套的 BATCH=0 输入快照验证，保留原模型数值。'}
(r/'train/analysis/baseline/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
