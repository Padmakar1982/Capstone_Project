"""Generate measured Part E report and model cards with existing saved models."""
from pathlib import Path
import json
import joblib,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,mean_squared_error,precision_score,recall_score,confusion_matrix
from mlops.drift import compare,shifted
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data';OUT=ROOT/'reports';DOC=ROOT/'docs';OUT.mkdir(exist_ok=True);DOC.mkdir(exist_ok=True)
train=pd.read_csv(D/'train.csv');test=pd.read_csv(D/'test.csv');eta=joblib.load(ROOT/'models/eta_pipeline.joblib');cancel=joblib.load(ROOT/'models/cancel_pipeline.joblib');threshold=float(json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'])
X=test.drop(columns=['cancelled','delivery_time_min']);ep=eta.predict(X);p=cancel.predict_proba(X)[:,1];y=test.cancelled.to_numpy();flags=p>=threshold
baseline=np.sqrt(mean_squared_error(test.delivery_time_min,np.repeat(train.delivery_time_min.mean(),len(test))));rmse=np.sqrt(mean_squared_error(test.delivery_time_min,ep));ap=average_precision_score(y,p)
# Drift: every requested numeric input is included, even if excluded from model.
feature_cols=set(eta.named_steps['preprocess'].transformers_[0][2]);regular=compare(train,test,feature_cols);stress=compare(train,shifted(test),feature_cols)
assert stress.loc[stress.feature=='distance_km','psi'].iloc[0]>.2
# fairness by city
fair=[]
for city,g in test.assign(prob=p,flag=flags).groupby('city'):
 yy=g.cancelled.to_numpy();ff=g.flag.to_numpy();tn,fp,fn,tp=confusion_matrix(yy,ff,labels=[0,1]).ravel()
 fair.append([city,len(g),int((yy==1).sum()),ff.mean(),tp/(tp+fn) if tp+fn else np.nan,fp/(fp+tn) if fp+tn else np.nan,tp/(tp+fp) if tp+fp else np.nan])
fair=pd.DataFrame(fair,columns=['city','n','positive_count','selection_rate','TPR','FPR','precision']);dp=fair.selection_rate.max()-fair.selection_rate.min();eo=fair.TPR.max()-fair.TPR.min();sr=fair.selection_rate.min()/fair.selection_rate.max() if fair.selection_rate.max()>0 else np.nan
# oversight: low < threshold/2; medium until threshold; high >= threshold
bands=np.select([p<threshold/2,p<threshold],['low','medium'],default='high');actions={'low':'no action','medium':'proactive confirmation message','high':'human support call'};unitcost={'low':0,'medium':15,'high':15}
oversight=[]
for band in ['low','medium','high']:
 mask=bands==band;rate=1000*mask.mean();oversight.append([band,f'<{threshold/2:.3f}' if band=='low' else (f'{threshold/2:.3f} to <{threshold:.3f}' if band=='medium' else f'>={threshold:.3f}'),actions[band],rate,rate*unitcost[band]])
oversight=pd.DataFrame(oversight,columns=['band','risk_probability','action','expected_orders_per_1000','contact_cost_inr_per_1000'])
# Privacy dictionary for all eight original generated files. Types are based on fields, not synthetic IDs being real people.
files={
 'orders.csv':['order_id','customer_id','restaurant_id','order_ts','city','items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used','delivery_time_min','cancelled','refund_issued'],
 'restaurants.csv':['restaurant_id','cuisine','rating','avg_prep_min','price_tier'],
 'customers.csv':['customer_id','city','monthly_orders','avg_order_value_inr','promo_share','late_night_share'],
 'anomaly_truth.csv':['order_id'],
 'interactions.csv':['user_id','restaurant_id','rating'],
 'tickets.csv':['ticket_id','text','category'],
 'help_center.json':['doc_id','text'],
 'golden_set.json':['question','expected_doc_id']}
identifiers={'order_id','customer_id','restaurant_id','user_id','ticket_id'};quasi={'order_ts','city','text','question','payment_mode','order_value_inr','distance_km','monthly_orders','avg_order_value_inr','promo_share','late_night_share'}
privacy=pd.DataFrame([[file,col,'direct identifier' if col in identifiers else 'quasi-identifier' if col in quasi else 'non-identifying',('Exclude from logs; use only where operationally necessary' if col in identifiers else 'Avoid raw logging; aggregate or minimise' if col in quasi else 'Keep only if needed for modelling or audit')] for file,cols in files.items() for col in cols],columns=['file','column_or_key','classification','handling'])
# Model cards include actual by-city performance.
eta_city=test.assign(pred=ep).groupby('city').apply(lambda g:pd.Series({'n':len(g),'RMSE':np.sqrt(mean_squared_error(g.delivery_time_min,g.pred))}),include_groups=False).reset_index()
cancel_city=fair[['city','n','precision','TPR','FPR']]
(DOC/'model_card_eta.md').write_text(f'''# ETA Model Card\n\nIntended use: estimate delivery time at order/dispatch time; not a guaranteed arrival promise.\n\nTraining data: Part A stratified 80/20 split, 9,568 training rows; restaurant metadata joined inside the pipeline.\n\nOverall held-out RMSE: **{rmse:.4f} minutes**; baseline RMSE **{baseline:.4f} minutes**; improvement **{100*(1-rmse/baseline):.2f}%**.\n\nBy city:\n{eta_city.to_markdown(index=False)}\n\nLimitations: synthetic training distribution, missing or stale live preparation/load estimates, weather shifts, and longer-distance uncertainty.\n\nEthical considerations: present ranges where appropriate; monitor geography and avoid overstating precision.\n''')
(DOC/'model_card_cancel_risk.md').write_text(f'''# Cancellation Risk Model Card\n\nIntended use: proactive order confirmation, not automatic rejection of orders.\n\nTraining data: same Part A train/test split; threshold chosen in Part B using training-only out-of-fold business cost.\n\nTest PR-AUC: **{ap:.4f}**; positive rate **{y.mean():.4f}**; threshold **{threshold:.4f}**; precision **{precision_score(y,flags,zero_division=0):.4f}**, recall **{recall_score(y,flags,zero_division=0):.4f}**.\n\nBy city:\n{cancel_city.to_markdown(index=False)}\n\nLimitations: rare positives, uncertain subgroup rates, and changes in payment/weather mix.\n\nEthical considerations: do not deny service solely because of a flag; route high-risk orders to human support.\n''')
report=f'''# Part E: Serving, MLOps, Monitoring and Responsible AI\n\n## Model evaluation\nETA test RMSE **{rmse:.4f}** versus baseline **{baseline:.4f}**, improvement **{100*(1-rmse/baseline):.2f}%**. Cancellation PR-AUC **{ap:.4f}**, positive rate **{y.mean():.4f}**, threshold **{threshold:.4f}**.\n\n## Drift: unshifted test versus train\n{regular.to_markdown(index=False)}\n\n## Drift: shifted test versus train\n{stress.to_markdown(index=False)}\n\nRetraining rule: Investigate PSI >=0.1 with slice-level diagnostics and source-data checks; prioritise PSI >0.2 for review. Retrain only after data validation, a fresh time-based holdout, fairness checks and release-gate approval.\n\n## Fairness at fixed cancellation threshold\n{fair.to_markdown(index=False)}\n\nDemographic parity difference **{dp:.4f}**; equal-opportunity difference **{eo:.4f}**; selection ratio **{sr:.4f}** ({'flagged below 0.80' if sr<.8 else 'not below 0.80'}). Small positive counts per city make TPR unstable; investigate uncertainty and consider targeted calibration, trading off operating cost and equal treatment.\n\n## Privacy classification\n{privacy.to_markdown(index=False)}\n\nPrediction logs should store no order/customer identifiers at all. Pseudonymisation replaces identifiers with reversible or linkable tokens; anonymisation irreversibly prevents reasonable re-identification.\n\n## Human oversight\n{oversight.to_markdown(index=False)}\n\nThe three bands use the Part B cost threshold and a midpoint operational subdivision; the midpoint is a proposed oversight rule, not an independently cost-optimised threshold. Contact costs are illustrative based on INR 15 per proactive contact; false negatives incur INR 120 when realised.\n\n## Operational limitations\nLatency, API parity, logs, release-gate pass/fail and Docker evidence must be appended to `docs/verification_log.md` after running against local `.joblib` artifacts.\n'''
(OUT/'partE_serving_and_responsible_ai.md').write_text(report)
print(f'PART E report: ETA RMSE={rmse:.4f}; cancel PR-AUC={ap:.4f}; drift distance PSI={stress.loc[stress.feature=="distance_km","psi"].iloc[0]:.4f}; fairness ratio={sr:.4f}')
