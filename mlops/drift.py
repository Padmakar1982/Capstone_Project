"""KS and PSI with reference-derived quantile bins; missing weather is a category."""
import numpy as np,pandas as pd
from scipy.stats import ks_2samp
NUMERIC=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
WEATHER=['clear','rain','heavy_rain','missing']
def _psi(a,b):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);return float(np.sum((b-a)*np.log(b/a)))
def numeric_psi(reference,actual):
 ref=pd.to_numeric(reference,errors='coerce').dropna().to_numpy(float);cur=pd.to_numeric(actual,errors='coerce').dropna().to_numpy(float)
 if not len(ref) or not len(cur):return float('nan'),0
 edges=np.unique(np.quantile(ref,np.linspace(0,1,11)))
 if len(edges)<3:return 0.,1
 # Include out-of-range values in outer bins.
 edges[0]=-np.inf;edges[-1]=np.inf
 a=np.histogram(ref,bins=edges)[0].astype(float);b=np.histogram(cur,bins=edges)[0].astype(float)
 a=np.maximum(a,1e-4);b=np.maximum(b,1e-4);a/=a.sum();b/=b.sum()
 return _psi(a,b),len(edges)-1
def weather_psi(reference,actual):
 def shares(s):
  v=s.fillna('missing').replace('NA','missing').value_counts();a=np.array([v.get(c,0) for c in WEATHER],float);a=np.maximum(a,1e-4);return a/a.sum()
 return _psi(shares(reference),shares(actual))
def level(v):
 if not np.isfinite(v):return 'unavailable'
 return 'no drift' if v<.1 else 'monitor' if v<=.2 else 'significant drift'
def compare(reference,actual,model_features=None):
 out=[]
 for col in NUMERIC:
  a=pd.to_numeric(reference[col],errors='coerce').dropna();b=pd.to_numeric(actual[col],errors='coerce').dropna();psi,bins=numeric_psi(a,b);ks=ks_2samp(a,b)
  out.append({'feature':col,'bins':bins,'ks_stat':ks.statistic,'ks_p':ks.pvalue,'psi':psi,'status':level(psi),'model_feature':col in model_features if model_features is not None else 'unknown'})
 psi=weather_psi(reference.weather,actual.weather)
 out.append({'feature':'weather','bins':4,'ks_stat':float('nan'),'ks_p':float('nan'),'psi':psi,'status':level(psi),'model_feature':'categorical'})
 return pd.DataFrame(out)
def shifted(test,seed=42):
 x=test.copy();x['distance_km']=x['distance_km']+4
 target=round(.25*len(x));current=int(x.weather.eq('heavy_rain').sum());needed=max(0,target-current)
 rng=np.random.default_rng(seed);candidates=np.flatnonzero(~x.weather.eq('heavy_rain').to_numpy());chosen=rng.choice(candidates,size=min(needed,len(candidates)),replace=False)
 x.iloc[chosen,x.columns.get_loc('weather')]='heavy_rain';assert int(x.weather.eq('heavy_rain').sum())==target
 return x
