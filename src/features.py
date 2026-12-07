# """Shared feature helpers for later project parts."""
# def add_time_features(df):
#     out = df.copy()
#     out["order_hour"] = out["order_ts"].dt.hour
#     out["is_peak"] = out["order_hour"].between(19, 21).astype(int)
#     return out
"""Leak-free feature construction and shared Part B preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
ROOT=Path(__file__).resolve().parents[1]
RESTAURANTS=pd.read_csv(ROOT/'data/restaurants.csv')
EXCLUDED=['order_id','customer_id','cancelled','refund_issued','delivery_time_min','order_ts','restaurant_id']
NUMERIC=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used','is_value_outlier','rating','avg_prep_min','price_tier','order_hour','is_peak','hour_sin','hour_cos','restaurant_frequency','distance_rain']
CATEGORICAL=['city','weather','payment_mode','cuisine','distance_band']
def build_features(df,freq_counts):
    x=df.copy(); x['order_ts']=pd.to_datetime(x['order_ts'],format='%Y-%m-%d %H:%M:%S',errors='raise')
    x=x.merge(RESTAURANTS,on='restaurant_id',how='left',validate='many_to_one')
    assert x['cuisine'].notna().all()
    x['order_hour']=x.order_ts.dt.hour; x['is_peak']=x.order_hour.between(19,21).astype(int)
    x['hour_sin']=np.sin(2*np.pi*x.order_hour/24); x['hour_cos']=np.cos(2*np.pi*x.order_hour/24)
    x['restaurant_frequency']=x.restaurant_id.map(freq_counts).fillna(0).astype(float)
    x['distance_rain']=x.distance_km*(x.weather.eq('rain')|x.weather.eq('heavy_rain')).astype(float)
    x['distance_band']=pd.cut(x.distance_km,[-np.inf,3,7,np.inf],labels=['short','medium','long']).astype(object)
    x['distance_band_code']=pd.cut(x.distance_km,[-np.inf,3,7,np.inf],labels=[0,1,2]).astype(float)
    return x.drop(columns=EXCLUDED,errors='ignore')
def make_preprocessor(drop_first=True):
    num=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    cat=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(drop='first' if drop_first else None,handle_unknown='ignore',sparse_output=True))])
    return ColumnTransformer([('num',num,NUMERIC),('cat',cat,CATEGORICAL)],remainder='drop')
def feature_names(pre): return pre.get_feature_names_out()
