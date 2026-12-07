"""Stage 2 cancellation-risk modelling. Run from repository root with PYTHONPATH=."""
from pathlib import Path
import json,joblib,numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import StratifiedKFold,cross_validate,cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import *
from xgboost import XGBClassifier
from src.features import build_features,make_preprocessor,feature_names
from src.model_utils import cls_metrics,business_cost,sha256
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'; SEED=42
train=pd.read_csv(DATA/'train.csv'); test=pd.read_csv(DATA/'test.csv'); y=train.cancelled; yt=test.cancelled
freq=train.restaurant_id.value_counts().to_dict(); X=train.drop(columns=['cancelled']); Xt=test.drop(columns=['cancelled']); cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
def pipe(model,drop=True): return Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False)),('preprocess',make_preprocessor(drop)),('model',model)])
# baselines and leakage evidence
dummy_acc=max(yt.mean(),1-yt.mean()); no_skill=y.mean()
leak=LogisticRegression(max_iter=2000).fit(train[['refund_issued','delivery_time_min']],y); leak_auc=roc_auc_score(yt,leak.predict_proba(test[['refund_issued','delivery_time_min']])[:,1])
# default and weighted logistic
log=pipe(LogisticRegression(max_iter=3000)); log.fit(X,y); p_log=log.predict_proba(Xt)[:,1]; m_log=cls_metrics(yt,p_log)
cm=m_log['cm']; tn,fp,fn,tp=cm.ravel(); hp=tp/(tp+fp) if tp+fp else 0; hr=tp/(tp+fn); hf=2*hp*hr/(hp+hr) if hp+hr else 0
assert np.allclose([hp,hr,hf],[m_log['precision'],m_log['recall'],m_log['f1']])
weighted=pipe(LogisticRegression(max_iter=3000,class_weight='balanced')); weighted.fit(X,y); m_weight=cls_metrics(yt,weighted.predict_proba(Xt)[:,1])
# five CV approaches. SMOTE is imported here so resampling occurs inside each training fold only.
scoring={'precision':'precision','recall':'recall','f1':'f1','pr_auc':'average_precision','roc_auc':'roc_auc'}
approaches={'logistic_default':log,'logistic_balanced':weighted,'rf_balanced':pipe(RandomForestClassifier(n_estimators=140,max_depth=10,min_samples_leaf=8,class_weight='balanced',n_jobs=-1,random_state=SEED),False)}
ratio=(y==0).sum()/(y==1).sum(); approaches['xgboost_weighted']=pipe(XGBClassifier(n_estimators=250,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.85,scale_pos_weight=ratio,eval_metric='logloss',n_jobs=1,random_state=SEED),False)
try:
 from imblearn.pipeline import Pipeline as ImbPipeline
 from imblearn.over_sampling import SMOTE
 smote=ImbPipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False)),('preprocess',make_preprocessor(True)),('smote',SMOTE(random_state=SEED)),('model',LogisticRegression(max_iter=3000))]); approaches['logistic_SMOTE']=smote
except ImportError as e: raise RuntimeError('Install imbalanced-learn; SMOTE must run inside imblearn Pipeline folds') from e
rows=[]
for name,model in approaches.items():
 s=cross_validate(model,X,y,cv=cv,scoring=scoring,n_jobs=-1)
 rows.append([name,*[s['test_'+k].mean() for k in ['precision','recall','f1','pr_auc','roc_auc']],s['test_pr_auc'].std()])
cvtab=pd.DataFrame(rows,columns=['approach','precision','recall','f1','pr_auc','roc_auc','pr_auc_std']).sort_values('pr_auc',ascending=False)
best_name=cvtab.iloc[0].approach; chosen=approaches[best_name]; near=(cvtab.iloc[0].pr_auc-cvtab.iloc[1].pr_auc)<cvtab.iloc[0].pr_auc_std
# trees and hand root Gini
full=pipe(DecisionTreeClassifier(random_state=SEED),False); pruned=pipe(DecisionTreeClassifier(max_depth=4,min_samples_leaf=25,random_state=SEED),False)
full.fit(X,y); pruned.fit(X,y)
def aptr(m,Z,t): return average_precision_score(t,m.predict_proba(Z)[:,1])
fulltr,fullte=aptr(full,X,y),aptr(full,Xt,yt); ptr,pte=aptr(pruned,X,y),aptr(pruned,Xt,yt)
root=1-sum((y.value_counts(normalize=True)**2)); lib=pruned.named_steps.model.tree_.impurity[0]; assert abs(root-lib)<1e-9
rules=export_text(pruned.named_steps.model,feature_names=list(feature_names(pruned.named_steps.preprocess)),max_depth=4)
# OOF cost tuning only on train
oof=cross_val_predict(chosen,X,y,cv=cv,method='predict_proba',n_jobs=-1)[:,1]; sweep=[]
for t in np.arange(.05,.951,.01): sweep.append([t,business_cost(y,oof,t)[0]])
threshold=min(sweep,key=lambda z:z[1])[0]; chosen.fit(X,y); pt=chosen.predict_proba(Xt)[:,1]
mc=cls_metrics(yt,pt,threshold); m05=cls_metrics(yt,pt,.5); costc,cmc=business_cost(yt,pt,threshold); cost05,cm05=business_cost(yt,pt,.5)
MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True); joblib.dump(chosen,MODELS/'cancel_pipeline.joblib',compress=3); size=(MODELS/'cancel_pipeline.joblib').stat().st_size/2**20; assert size<25
(MODELS/'cancel_threshold.json').write_text(json.dumps({'threshold':float(threshold),'false_negative_cost_inr':120,'false_positive_cost_inr':15},indent=2))
# SHAP on XGBoost candidate, three rows, raw-margin additivity
import shap
xp=approaches['xgboost_weighted']; xp.fit(X,y); transformed=xp.named_steps.preprocess.transform(xp.named_steps.features.transform(Xt)); transformed=transformed.toarray() if hasattr(transformed,'toarray') else transformed
expl=shap.TreeExplainer(xp.named_steps.model); sv=expl.shap_values(transformed); base=float(np.asarray(expl.expected_value).reshape(-1)[0]); raw=xp.named_steps.model.predict(transformed,output_margin=True); assert np.allclose(base+sv.sum(1),raw,atol=1e-4)
names=feature_names(xp.named_steps.preprocess); glob=pd.DataFrame({'feature':names,'mean_abs_shap':np.abs(sv).mean(0)}).nlargest(5,'mean_abs_shap')
risk=xp.predict_proba(Xt)[:,1]; ids=[int(np.argmax(risk)),int(np.argsort(risk)[len(risk)//2]),int(np.argmin(risk))]; local=[]
for label,i in zip(['highest risk','median risk','lowest risk'],ids):
 ii=np.argsort(np.abs(sv[i]))[-3:][::-1]; local.append([label,int(test.iloc[i].order_id),risk[i],base,'; '.join(f'{names[j]}={sv[i,j]:+.4f}' for j in ii),raw[i]])
examples=pd.DataFrame({'order_id':test.head().order_id,'probability':p_log[:5],'prediction_at_0.5':(p_log[:5]>=.5).astype(int)})
report=f'''# Part B Stage 2: Cancellation Risk\n\nPositive class is `cancelled=1`. Train counts: {y.value_counts().to_dict()}; test counts: {yt.value_counts().to_dict()}. Never-cancel accuracy **{dummy_acc:.4f}**; no-skill PR-AUC **{no_skill:.4f}**. Accuracy hides false negatives under imbalance; ROC-AUC can look strong because negatives dominate. PR-AUC focuses on positive retrieval quality.\n\n## Leakage evidence\nA plain logistic model using post-outcome `refund_issued` and `delivery_time_min` achieved test ROC-AUC **{leak_auc:.4f}**. Both are unavailable at order time and excluded thereafter. `prep_time_min` and `rider_load` are retained under the same live-estimate/dispatch availability assumption used for ETA.\n\n## Logistic at 0.5\nConfusion matrix `{cm.tolist()}`; precision {m_log['precision']:.4f}, recall {m_log['recall']:.4f}, F1 {m_log['f1']:.4f}. Hand calculations equal library metrics (assertion passed).\n{examples.to_markdown(index=False)}\n\nBalanced logistic: confusion matrix `{m_weight['cm'].tolist()}`, precision {m_weight['precision']:.4f}, recall {m_weight['recall']:.4f}, F1 {m_weight['f1']:.4f}.\n\n## Stratified 5-fold comparison\n{cvtab.to_markdown(index=False)}\nChosen by mean PR-AUC: **{best_name}**. Near tie within one top-model fold SD: **{near}**. SMOTE is inside an `imblearn.pipeline.Pipeline`, so only fold-training rows are oversampled.\n\n## Tree pruning\nFull tree PR-AUC train/test: **{fulltr:.4f}/{fullte:.4f}**. Pruned tree: **{ptr:.4f}/{pte:.4f}**; gap changed from {fulltr-fullte:.4f} to {ptr-pte:.4f}. Root Gini hand/library: {root:.12f}/{lib:.12f} (assertion passed).\n\n```text\n{rules}\n```\n\n## Business-cost threshold\nOOF-train-selected threshold **{threshold:.2f}**. Test chosen-threshold cost **INR {costc:.2f}/1,000**, precision {mc['precision']:.4f}, recall {mc['recall']:.4f}, matrix `{cmc.tolist()}`. At 0.5: cost **INR {cost05:.2f}/1,000**, precision {m05['precision']:.4f}, recall {m05['recall']:.4f}, matrix `{cm05.tolist()}`.\n\n## SHAP\nGlobal top five:\n{glob.to_markdown(index=False)}\n\nLocal explanations (SHAP sum equals raw log-odds margin within 1e-4 for all rows):\n{pd.DataFrame(local,columns=['risk case','order_id','probability','base_value','top contributions','raw_margin']).to_markdown(index=False)}\nPositive contributions raise operational risk; negative contributions reduce it.\n\n## Artefact\n`cancel_pipeline.joblib` size {size:.2f} MB, SHA-256 `{sha256(MODELS/'cancel_pipeline.joblib')}`. Threshold is in `models/cancel_threshold.json`. Never load joblib files from untrusted sources.\n'''
(REPORTS/'partB_cancel_risk.md').write_text(report)
print(f'CANCEL FINAL: model={best_name} threshold={threshold:.2f} cost={costc:.2f}/1000 PR-AUC={mc["pr_auc"]:.4f}')
