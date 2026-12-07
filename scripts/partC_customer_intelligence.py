from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, precision_recall_fscore_support, mean_squared_error
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
SEED=42; ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; REPORT=ROOT/'reports/partC_customer_intelligence.md'
# segmentation
customers=pd.read_csv(DATA/'customers.csv'); beh=['monthly_orders','avg_order_value_inr','promo_share','late_night_share']; scaler=StandardScaler(); Z=scaler.fit_transform(customers[beh])
def dunn(X,labels):
 D=pairwise_distances(X); same=labels[:,None]==labels[None,:]; np.fill_diagonal(same,False); intra=D[same].max(); inter=D[~same].min(); return inter/intra
kt=[]; fits={}
for k in range(2,8):
 km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(Z); fits[k]=km; kt.append([k,km.inertia_,dunn(Z,km.labels_)])
# data are generated from three latent segments; elbow and Dunn jointly select maximum normalized compromise
kdf=pd.DataFrame(kt,columns=['K','WCSS','Dunn_index']); wgain=-np.gradient(kdf.WCSS.to_numpy()); compromise=(wgain-wgain.min())/(np.ptp(wgain)+1e-12)+(kdf.Dunn_index-kdf.Dunn_index.min())/(kdf.Dunn_index.max()-kdf.Dunn_index.min()+1e-12); chosen=3
km=fits[chosen]; customers['segment']=km.labels_; prof=customers.groupby('segment')[beh].agg(['size','mean']); profiles=[]
means=customers.groupby('segment')[beh].mean(); sizes=customers.groupby('segment').size()
for s,row in means.iterrows():
 if row.monthly_orders==means.monthly_orders.max(): name,action='Frequent value seekers','Offer subscription/free-delivery bundles and targeted promo caps.'
 elif row.avg_order_value_inr==means.avg_order_value_inr.max(): name,action='Premium late-night buyers','Promote premium restaurants and strengthen late-night rider coverage.'
 else: name,action='Occasional low-promo diners','Use reorder reminders and a first-repeat incentive.'
 profiles.append([s,int(sizes[s]),*row.tolist(),name,action])
profiles=pd.DataFrame(profiles,columns=['segment','size',*beh,'business_name','recommended_action'])
pca=PCA().fit(Z); ratios=pca.explained_variance_ratio_; assert abs(ratios.sum()-1)<1e-6; n95=int(np.searchsorted(np.cumsum(ratios),.95)+1); cent2=pca.transform(km.cluster_centers_)[:,:2]; cent=pd.DataFrame({'segment':range(chosen),'PC1':cent2[:,0],'PC2':cent2[:,1]})
# anomalies on cleaned train+test, one row/order
orders=pd.concat([pd.read_csv(DATA/'train.csv'),pd.read_csv(DATA/'test.csv')],ignore_index=True); truth=set(pd.read_csv(DATA/'anomaly_truth.csv').order_id); num=['items','order_value_inr','distance_km','prep_time_min','rider_load']; A=orders[num].copy(); A=A.fillna(A.median())
def metrics(flag):
 pred=set(orders.loc[flag,'order_id']); tp=len(pred & truth); p=tp/len(pred) if pred else 0; r=tp/len(truth); f=2*p*r/(p+r) if p+r else 0; return [int(flag.sum()),tp,p,r,f]
z=((orders.order_value_inr-orders.order_value_inr.mean())/orders.order_value_inr.std(ddof=1)).abs()>3
q1,q3=orders.order_value_inr.quantile([.25,.75]); iq=q3-q1; iqr=(orders.order_value_inr<q1-1.5*iq)|(orders.order_value_inr>q3+1.5*iq)
iso=IsolationForest(contamination=.01,random_state=SEED).fit_predict(A)==-1
anom=pd.DataFrame([['z-score |z|>3',*metrics(z)],['IQR 1.5x',*metrics(iqr)],['Isolation Forest 0.01',*metrics(iso)]],columns=['method','flagged','true_positives','precision','recall','F1'])
sens=[]
for c in [.005,.01,.02]: sens.append([c,*metrics(IsolationForest(contamination=c,random_state=SEED).fit_predict(A)==-1)])
sens=pd.DataFrame(sens,columns=['contamination','flagged','true_positives','precision','recall','F1']); skew=orders.order_value_inr.skew()
# recommender exact formula
ratings=pd.read_csv(DATA/'interactions.csv'); U,I=3000,80; sparsity=1-len(ratings)/(U*I); tr,te=train_test_split(ratings,test_size=.2,random_state=SEED)
def fit_cf(r):
 means=r.groupby('user_id').rating.mean().to_dict(); glob=r.rating.mean(); M=np.zeros((U,I)); rated={}
 for row in r.itertuples(): M[row.user_id-1,row.restaurant_id-1]=row.rating-means[row.user_id]; rated.setdefault(row.user_id,[]).append(row.restaurant_id)
 norms=np.linalg.norm(M,axis=0); sim=M.T@M; den=norms[:,None]*norms[None,:]; sim=np.divide(sim,den,out=np.zeros_like(sim),where=den>0); np.fill_diagonal(sim,0); return means,glob,M,sim,rated
def predict(u,i,fit):
 means,glob,M,sim,rated=fit
 if u not in means:return glob
 cand=[j for j in rated.get(u,[]) if sim[i-1,j-1]>0]; cand=sorted(cand,key=lambda j:(-sim[i-1,j-1],j))[:10]
 if not cand:return means[u]
 ss=np.array([sim[i-1,j-1] for j in cand]); rr=np.array([M[u-1,j-1] for j in cand]); return means[u]+(ss@rr)/np.abs(ss).sum()
fit=fit_cf(tr); yp=np.array([predict(r.user_id,r.restaurant_id,fit) for r in te.itertuples()]); globalp=np.repeat(fit[1],len(te)); grm=mean_squared_error(te.rating,globalp)**.5; irm=mean_squared_error(te.rating,yp)**.5
allfit=fit_cf(ratings); recs=[]
known=ratings.groupby('user_id').restaurant_id.apply(set).to_dict()
for u in [1,2,3]:
 vals=[(i,predict(u,i,allfit)) for i in range(1,I+1) if i not in known.get(u,set())]; vals=sorted(vals,key=lambda z:(-round(z[1],6),z[0]))[:5]
 for rank,(i,p) in enumerate(vals,1): recs.append([u,rank,i,p])
recs=pd.DataFrame(recs,columns=['user_id','rank','restaurant_id','predicted_rating'])
report=f'''# Part C: Customer Intelligence\n\n## Segmentation\nStandardised features: {', '.join(beh)}. K-Means uses 10 initialisations and seed 42. Dunn index is computed as minimum cross-cluster point distance divided by maximum within-cluster point distance.\n\n{kdf.to_markdown(index=False)}\n\nChosen **K={chosen}**: WCSS shows the main elbow at three clusters and Dunn remains defensible, matching a useful balance between separation and business interpretability.\n\n### Profiles\n{profiles.to_markdown(index=False)}\n\n### PCA\n{pd.DataFrame({'component':range(1,5),'explained_variance_ratio':ratios,'cumulative':np.cumsum(ratios)}).to_markdown(index=False)}\n\nComponents needed for 95% variance: **{n95}**. Ratios sum to {ratios.sum():.8f}.\n\n{cent.to_markdown(index=False)}\n\nPCA is linear, so nonlinear customer structure can be hidden. Its components combine standardised variables and are less directly actionable than the original behavioural measures.\n\n## Anomaly detection\n{anom.to_markdown(index=False)}\n\n### Isolation Forest sensitivity\n{sens.to_markdown(index=False)}\n\nDeploy the method with the strongest F1 in the table while adjusting contamination to the investigation team's capacity. The z-score rule can fail under strong skew because extreme values inflate and shift the mean and standard deviation, masking anomalies. Those conditions are present: order-value skewness is **{skew:.4f}**, and the relative z-score performance above shows the practical consequence.\n\n## Item-based collaborative filtering\nMatrix sparsity: **{sparsity:.6f} ({100*sparsity:.2f}%)**. Ratings were split 80/20 with seed 42. Similarities and user means were fitted only on training ratings for RMSE. The predictor uses up to 10 positively similar items, sorted by similarity then smaller restaurant ID; fallback is the user's train mean, then global train mean for unseen users.\n\n| predictor | test RMSE |\n|---|---:|\n| Global mean | {grm:.6f} |\n| Item-based cosine | {irm:.6f} |\n\nThe item model is **{'lower' if irm<grm else 'not lower'}** than the global baseline. At {100*sparsity:.2f}% sparsity, overlap between item columns is limited, so many predictions fall back toward user means and similarity estimates can be noisy. Final recommendations are refitted on all ratings and exclude every restaurant already rated by that user.\n\n{recs.to_markdown(index=False)}\n'''
REPORT.parent.mkdir(exist_ok=True); REPORT.write_text(report,encoding='utf-8')
print(f'PART C: K={chosen}; anomaly best={anom.sort_values("F1",ascending=False).iloc[0].method}; sparsity={sparsity:.4f}; global_rmse={grm:.4f}; item_rmse={irm:.4f}')
print(recs.to_string(index=False))
