from pathlib import Path
import json,joblib,numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import KFold,cross_val_score,train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from src.features import build_features,make_preprocessor,feature_names
from src.model_utils import sha256,reg_metrics
SEED=42; ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'; EXP=ROOT/'experiments'
MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True); EXP.mkdir(exist_ok=True)
train=pd.read_csv(DATA/'train.csv'); test=pd.read_csv(DATA/'test.csv'); y=train.delivery_time_min; yt=test.delivery_time_min
freq=train.restaurant_id.value_counts().to_dict(); X=train.drop(columns=['delivery_time_min']); Xt=test.drop(columns=['delivery_time_min'])
Xfit,Xval,yfit,yval=train_test_split(X,y,test_size=.2,random_state=SEED)
cv=KFold(5,shuffle=True,random_state=SEED); version=sha256(DATA/'train.csv'); rows=[]
def pipe(model,drop=True): return Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False)),('preprocess',make_preprocessor(drop)),('model',model)])
def score(name,p,params=None,notes=''):
 s=-cross_val_score(p,X,y,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=-1); p.fit(Xfit,yfit); vr=mean_squared_error(yval,p.predict(Xval))**.5
 rows.append(dict(run_id=f'ETA{len(rows)+1:02d}',model=name,data_version=version,params_json=json.dumps(params or {}),cv_rmse_mean=s.mean(),cv_rmse_std=s.std(),val_rmse=vr,test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes=notes)); return s.mean(),vr,p
baseline=np.repeat(y.mean(),len(yt)); baseline_m=reg_metrics(yt,baseline)
lin_cv,lin_val,lin=score('LinearRegression',pipe(LinearRegression()))
# rank and coefficients
Z=lin.named_steps['preprocess'].transform(lin.named_steps['features'].transform(X)); Z=Z.toarray() if hasattr(Z,'toarray') else Z
rank=np.linalg.matrix_rank(np.column_stack([np.ones(len(Z)),Z])); expected=Z.shape[1]+1; assert rank==expected
print(f'Linear design rank: {rank} / {expected}')
fn=feature_names(lin.named_steps['preprocess']); co=pd.DataFrame({'feature':fn,'coefficient':lin.named_steps['model'].coef_}); topcoef=co.reindex(co.coefficient.abs().sort_values(ascending=False).index).head(3)
# K table
krows=[]
for k in range(3,32,2):
 m,v,p=score(f'KNN_k{k}',pipe(KNeighborsRegressor(k)),{'n_neighbors':k}); krows.append([k,m])
# regularization >=8 grid
alphas=np.logspace(-4,2,9); regrows=[]; bestreg=None
for name,cls in [('Ridge',Ridge),('Lasso',lambda alpha:Lasso(alpha=alpha,max_iter=20000)),('ElasticNet',lambda alpha:ElasticNet(alpha=alpha,l1_ratio=.5,max_iter=20000))]:
 vals=[]
 for a in alphas:
  m,v,p=score(name,pipe(cls(alpha=a)),{'alpha':float(a)}); vals.append((m,a,v,p))
 b=min(vals); regrows.append([name,b[1],b[0],b[2]]); bestreg=min([bestreg,b] if bestreg else [b])
# RF fixed/OOB on common split
rf=pipe(RandomForestRegressor(n_estimators=60,max_depth=14,min_samples_leaf=4,oob_score=True,n_jobs=-1,random_state=SEED),False); rf.fit(Xfit,yfit); rf_val=reg_metrics(yval,rf.predict(Xval)); rf_test=reg_metrics(yt,rf.predict(Xt)); oob=rf.named_steps.model.oob_score_
rows.append(dict(run_id='ETA_RF',model='RandomForest',data_version=version,params_json=json.dumps({'n_estimators':60,'max_depth':14,'min_samples_leaf':4}),cv_rmse_mean=np.nan,cv_rmse_std=np.nan,val_rmse=rf_val['rmse'],test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes='OOB and validation fit'))
rf_names=feature_names(rf.named_steps.preprocess); imp=pd.DataFrame({'feature':rf_names,'importance':rf.named_steps.model.feature_importances_}).nlargest(5,'importance')
perm=permutation_importance(rf,Xval,yval,n_repeats=5,random_state=SEED,scoring='neg_root_mean_squared_error',n_jobs=-1); pimp=pd.DataFrame({'feature':Xval.columns,'importance':perm.importances_mean}).nlargest(5,'importance')
# exhaustive RF and randomized XGB
rfgrid=GridSearchCV(pipe(RandomForestRegressor(n_jobs=-1,random_state=SEED),False),{'model__n_estimators':[30,50],'model__max_depth':[8,12],'model__min_samples_leaf':[4,8]},cv=cv,scoring='neg_root_mean_squared_error',n_jobs=-1); print('Starting RF grid...',flush=True); rfgrid.fit(Xfit,yfit); rfgrid_val=mean_squared_error(yval,rfgrid.predict(Xval))**.5
rows.append(dict(run_id='ETA_RF_GRID',model='RF GridSearch',data_version=version,params_json=json.dumps(rfgrid.best_params_),cv_rmse_mean=-rfgrid.best_score_,cv_rmse_std=rfgrid.cv_results_['std_test_score'][rfgrid.best_index_],val_rmse=rfgrid_val,test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes='exhaustive grid'))
xgbbase=pipe(XGBRegressor(objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=SEED),False)
params={'model__n_estimators':[80,120,180,250],'model__max_depth':[2,3,4,5],'model__learning_rate':[.02,.04,.07,.1],'model__subsample':[.7,.85,1.0],'model__colsample_bytree':[.7,.85,1.0],'model__min_child_weight':[1,4,8]}
rs=RandomizedSearchCV(xgbbase,params,n_iter=20,verbose=1,cv=cv,scoring='neg_root_mean_squared_error',random_state=SEED,n_jobs=-1); print('Starting XGB random search...',flush=True); rs.fit(Xfit,yfit); xval=mean_squared_error(yval,rs.predict(Xval))**.5
rows.append(dict(run_id='ETA_XGB_RANDOM',model='XGB RandomizedSearch',data_version=version,params_json=json.dumps(rs.best_params_),cv_rmse_mean=-rs.best_score_,cv_rmse_std=rs.cv_results_['std_test_score'][rs.best_index_],val_rmse=xval,test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes='20 sampled configurations'))
# explicit same validation early stopping fit for reporting
pre=make_preprocessor(False); F=FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False); A=pre.fit_transform(F.transform(Xfit)); B=pre.transform(F.transform(Xval))
xbest={k.replace('model__',''):v for k,v in rs.best_params_.items()}; xbest['n_estimators']=1000
xe=XGBRegressor(**xbest,objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=SEED,early_stopping_rounds=30); xe.fit(A,yfit,eval_set=[(B,yval)],verbose=False); bestiter=xe.best_iteration
# chosen by validation among tuned candidates, then full refit
chosen=rs.best_estimator_ if xval<=rfgrid_val else rfgrid.best_estimator_; chosen_name='XGBoost' if xval<=rfgrid_val else 'RandomForest'; chosen_val=min(xval,rfgrid_val); chosen.fit(X,y); pred=chosen.predict(Xt); final=reg_metrics(yt,pred)
rows.append(dict(run_id='FINAL',model=chosen_name,data_version=version,params_json=json.dumps(rs.best_params_ if chosen_name=='XGBoost' else rfgrid.best_params_),cv_rmse_mean=-rs.best_score_ if chosen_name=='XGBoost' else -rfgrid.best_score_,cv_rmse_std=rs.cv_results_['std_test_score'][rs.best_index_] if chosen_name=='XGBoost' else rfgrid.cv_results_['std_test_score'][rfgrid.best_index_],val_rmse=chosen_val,test_rmse=final['rmse'],test_mae=final['mae'],test_r2=final['r2'],notes='Single final test evaluation'))
log=pd.DataFrame(rows); log.to_csv(EXP/'experiment_log.csv',index=False)
joblib.dump(chosen,MODELS/'eta_pipeline.joblib',compress=3); mh=sha256(MODELS/'eta_pipeline.joblib'); size=(MODELS/'eta_pipeline.joblib').stat().st_size/1024/1024; assert size<25
res=yt.to_numpy()-pred; seg=[]
for c,g in test.assign(pred=pred).groupby('city'): seg.append([c,mean_squared_error(g.delivery_time_min,g.pred)**.5,len(g)])
bands=pd.cut(test.distance_km,[0,3,7,np.inf],labels=['short (<=3)','medium (3-7)','long (>7)']); dist=[]
for b in bands.cat.categories:
 m=bands.eq(b); r=yt[m].to_numpy()-pred[m]; dist.append([str(b),mean_squared_error(yt[m],pred[m])**.5,r.std(ddof=1),int(m.sum())])
m=test.distance_km.isna(); r=yt[m].to_numpy()-pred[m]; dist.append(['distance missing',mean_squared_error(yt[m],pred[m])**.5,r.std(ddof=1),int(m.sum())])
zero=[]
for n in ['Lasso']:
 candidates=[r for r in rows if r['model']==n]; best=min(candidates,key=lambda q:q['cv_rmse_mean']); a=json.loads(best['params_json'])['alpha']; lp=pipe(Lasso(alpha=a,max_iter=20000)); lp.fit(X,y); names=feature_names(lp.named_steps.preprocess); zero=[z for z,c in zip(names,lp.named_steps.model.coef_) if abs(c)<1e-12]
leak=pd.DataFrame([['order_id','Identifier; no generalisable signal'],['customer_id','High-cardinality identity excluded'],['delivery_time_min','Target'],['cancelled','Outcome not available for ETA'],['refund_issued','Post-outcome leakage'],['order_ts','Replaced by derived hour features'],['restaurant_id','Replaced by train-only frequency and restaurant attributes'],['prep_time_min','Kept: assumed available as restaurant live estimate'],['rider_load','Kept: assumed available at dispatch/ETA display'] ],columns=['column','decision'])
report=f'''# Part B Stage 1: ETA Regression\n\n## Framing\nTarget: `delivery_time_min`; regression; headline metric: RMSE in minutes. Training-mean baseline test RMSE: **{baseline_m['rmse']:.3f}**. Success requires at least 30% reduction, target <= **{.7*baseline_m['rmse']:.3f}**. Final {chosen_name} test RMSE: **{final['rmse']:.3f}**, reduction **{100*(1-final['rmse']/baseline_m['rmse']):.1f}%**, so the criterion is **{'met' if final['rmse']<=.7*baseline_m['rmse'] else 'not met'}**.\n\n## Leakage register\n{leak.to_markdown(index=False)}\n\nRestaurant frequencies use no target and were computed once on the whole training set, embedded in the pipeline's first `FunctionTransformer`, and never recomputed at inference. All imputation, scaling and one-hot categories are fitted inside the pipeline. Linear-family one-hot encoding uses `drop="first"`. Design rank including intercept: **{rank}/{expected}**.\n\n## KNN 5-fold CV\n{pd.DataFrame(krows,columns=['k','mean_cv_rmse']).to_markdown(index=False)}\n\n## Linear coefficients\n{topcoef.to_markdown(index=False)}\nDummy coefficients are differences from the dropped baseline category; numeric coefficients are minute changes per one standardized unit, conditional on other features.\n\n## Regularisation\n{pd.DataFrame(regrows,columns=['model','chosen_alpha','cv_rmse','val_rmse']).to_markdown(index=False)}\nLasso zeroed **{len(zero)}** coefficients: {', '.join(zero) if zero else 'none'}. Lasso's L1 penalty can make coefficients exactly zero; Ridge's L2 penalty normally shrinks without exact zeros.\n\n## Tree ensembles\nRandom forest OOB R2 **{oob:.4f}**, validation R2 **{rf_val['r2']:.4f}**, reporting-only test R2 **{rf_test['r2']:.4f}**. XGBoost best early-stopping iteration on the common validation split: **{bestiter}**.\n\nImpurity importance:\n{imp.to_markdown(index=False)}\n\nRaw-column permutation importance:\n{pimp.to_markdown(index=False)}\n\nImpurity importance can favor continuous/high-cardinality splits, while permutation importance measures validation damage and reflects correlated-feature substitution.\n\n## Final residual analysis\nResidual mean **{res.mean():.3f}** min; SD **{res.std(ddof=1):.3f}** min. A typical estimate is off by about **{final['mae']:.2f} minutes** (MAE).\n\nBy city:\n{pd.DataFrame(seg,columns=['city','rmse','n']).to_markdown(index=False)}\n\nDistance bands (missing distance is excluded from bands):\n{pd.DataFrame(dist,columns=['segment','rmse','residual_sd','n']).to_markdown(index=False)}\n\nError spread should be communicated as a range, especially in the least reliable segment shown above. Limitations: synthetic relationships may not transfer to production, and estimates rely on prep time and rider load being available consistently.\n\n## Artefact\n`models/eta_pipeline.joblib`: **{size:.2f} MB**, SHA-256 `{mh}`. Never load a model file from an untrusted source because joblib/pickle deserialization can execute code.\n'''
(REPORTS/'partB_eta_model.md').write_text(report)
print(f'ETA FINAL: model={chosen_name} rmse={final["rmse"]:.3f} mae={final["mae"]:.3f} r2={final["r2"]:.4f}; size={size:.2f}MB')
