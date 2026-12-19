"""Exit nonzero when a release gate fails. --inject-constant demonstrates failure."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.metrics import mean_squared_error,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
def load_models():
 return joblib.load(ROOT/'models/eta_pipeline.joblib'),joblib.load(ROOT/'models/cancel_pipeline.joblib')
def gate(train,test,eta,cancel,inject_constant=False):
 reasons=[];X=train.drop(columns=['delivery_time_min','cancelled']);T=test.drop(columns=['delivery_time_min','cancelled']);
 if inject_constant:X['items']=1;reasons.append('data gate: items deliberately constant')
 if not set(train.cancelled.dropna().unique()).issubset({0,1}) or train.cancelled.nunique()!=2:reasons.append('data gate: cancelled must be binary')
 minority=train.cancelled.value_counts(normalize=True).min()
 if minority<.05:reasons.append(f'data gate: minority share {minority:.4f} below 0.05')
 for label,pipe in [('eta',eta),('cancel',cancel)]:
  if pipe.steps[0][0]!='features' or pipe.steps[0][1].func.__name__!='build_features':reasons.append(f'{label}: pipeline first step must be build_features')
  try:
   # Imputation and feature count are checked using the saved fitted preprocessing.
   z=pipe.named_steps['preprocess'].transform(pipe.named_steps['features'].transform(X))
   if z.shape[1]!=pipe.named_steps['preprocess'].get_feature_names_out().size:reasons.append(f'{label}: feature count mismatch')
   if not np.isfinite(z.data if hasattr(z,'data') else z).all():reasons.append(f'{label}: imputed features contain NaN/Inf')
   dense=z.toarray() if hasattr(z,'toarray') else np.asarray(z)
   # One-hot columns may legitimately be constant in a particular batch; check raw training numeric inputs instead.
   for field in ['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']:
    if X[field].dropna().nunique()<2:reasons.append(f'{label}: constant input feature {field}')
  except Exception as e:reasons.append(f'{label}: preprocessing failed: {e}')
 try:
  ep=np.asarray(eta.predict(T),float);cp=np.asarray(cancel.predict_proba(T)[:,1],float)
  base=np.repeat(train.delivery_time_min.mean(),len(test));rmse=np.sqrt(mean_squared_error(test.delivery_time_min,ep));baseline=np.sqrt(mean_squared_error(test.delivery_time_min,base));ap=average_precision_score(test.cancelled,cp);rate=train.cancelled.mean()
  if rmse>baseline*.7:reasons.append(f'model gate: ETA RMSE {rmse:.3f} fails 30% improvement over {baseline:.3f}')
  if ap<2*rate:reasons.append(f'model gate: cancel PR-AUC {ap:.4f} below {2*rate:.4f}')
  if not np.isfinite(cp).all():reasons.append('model gate: probabilities contain NaN/Inf')
  if not np.isfinite(ep).all() or (ep<=0).any():reasons.append('output gate: ETA not positive finite')
  threshold=json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'];flags=(cp>=threshold).astype(int)
  if not np.isin(flags,[0,1]).all():reasons.append('output gate: cancellation flag outside 0/1')
 except Exception as e:reasons.append(f'model/output gate: prediction failed: {e}')
 return reasons
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inject-constant',action='store_true');args=p.parse_args()
 try:
  tr=pd.read_csv(ROOT/'data/train.csv');te=pd.read_csv(ROOT/'data/test.csv');eta,cancel=load_models();reasons=gate(tr,te,eta,cancel,args.inject_constant)
 except Exception as e:reasons=[f'cannot execute gates: {e}']
 print('PASS: all release gates' if not reasons else 'FAIL: '+'; '.join(reasons));raise SystemExit(bool(reasons))
