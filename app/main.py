"""FastAPI serving, using the original saved pipelines without recomputing frequencies."""
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal
import json,os
import joblib,numpy as np,pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field,ConfigDict
from mlops.monitoring import monitor
from guardrails.input_guard import check,harmful_action
from guardrails.output_guard import sanitize
from src.support_assistant import Assistant,REFUSAL
ROOT=Path(__file__).resolve().parents[1]
class Order(BaseModel):
 model_config=ConfigDict(extra='forbid')
 restaurant_id:int=Field(ge=1);customer_id:int=Field(ge=1);order_ts:datetime;city:Literal['Bengaluru','Mumbai','Delhi','Hyderabad','Pune'];items:int=Field(ge=1)
 order_value_inr:float=Field(gt=0);distance_km:float=Field(gt=0);prep_time_min:float=Field(ge=0);rider_load:int=Field(ge=0)
 weather:Literal['clear','rain','heavy_rain'];payment_mode:Literal['upi','card','cod','wallet'];promo_used:int=Field(ge=0,le=1)
 is_value_outlier:int=Field(default=0,ge=0,le=1)
class Ask(BaseModel):question:str=Field(min_length=1,max_length=2000)
def frame(o:Order):
 d=o.model_dump();d['order_ts']=o.order_ts.strftime('%Y-%m-%d %H:%M:%S');return pd.DataFrame([d])
def version(path):
 from hashlib import sha256
 h=sha256();
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()[:12]
@asynccontextmanager
async def lifespan(app):
 app.state.eta=joblib.load(ROOT/'models/eta_pipeline.joblib');app.state.cancel=joblib.load(ROOT/'models/cancel_pipeline.joblib')
 app.state.threshold=float(json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'])
 for name in ['eta','cancel']:
  pipe=getattr(app.state,name)
  assert pipe.steps[0][0]=='features' and pipe.steps[0][1].func.__name__=='build_features'
 app.state.versions={n:version(ROOT/f'models/{n}_pipeline.joblib') for n in ['eta','cancel']}
 try:
  from src.retrieval import Retriever
  app.state.assistant=Assistant(Retriever(os.getenv('PARTD_MODE','stub')),float(os.getenv('SUPPORT_THRESHOLD','.25')),'hybrid')
 except Exception:app.state.assistant=None
 yield
app=FastAPI(title='Order Intelligence API',lifespan=lifespan)
@app.get('/')
def root():return {'message':'Welcome to Order Intelligence API'}
@app.get('/health')
def health():return {'status':'ok'}
@app.get('/info')
def info():
 return {'models':[{'name':n,'version':app.state.versions[n],'features':list(getattr(app.state,n).named_steps['preprocess'].get_feature_names_out())} for n in ['eta','cancel']]}
@app.post('/predict/eta')
def eta(req:Order):
 start=perf_counter();p=float(app.state.eta.predict(frame(req))[0]);monitor.record('/predict/eta',app.state.versions['eta'],p,1.0,(perf_counter()-start)*1000)
 return {'eta_minutes':p,'model_version':app.state.versions['eta']}
@app.post('/predict/cancel-risk')
def cancel(req:Order):
 start=perf_counter();p=float(app.state.cancel.predict_proba(frame(req))[0,1]);flag=bool(p>=app.state.threshold)
 monitor.record('/predict/cancel-risk',app.state.versions['cancel'],p,max(p,1-p),(perf_counter()-start)*1000,flag=flag)
 return {'cancel_probability':p,'flag':flag,'threshold':app.state.threshold,'model_version':app.state.versions['cancel']}
@app.post('/support/ask')
def ask(req:Ask):
 guard=check(req.question);harm=harmful_action(req.question)
 if harm=='supportive helpline referral':return {'answer':'Please contact someone you trust and a local crisis helpline or emergency services if in immediate danger.','refused':False,'sources':[],'guardrail_decisions':{**guard,'harm':harm,'threshold_refused':False}}
 if guard['blocked'] or harm=='block':return {'answer':'I cannot help with that request.','refused':True,'sources':[],'guardrail_decisions':{**guard,'harm':harm,'threshold_refused':False}}
 assistant=app.state.assistant
 if assistant is None:return {'answer':REFUSAL,'refused':True,'sources':[],'guardrail_decisions':{**guard,'harm':harm,'threshold_refused':True}}
 answer=sanitize(assistant.answer(req.question));refused=answer==REFUSAL
 sources=[]
 if not refused:
  ids=assistant.retriever.rank(req.question,assistant.method)
  if ids:sources=[assistant.retriever.docs[ids[0]]['doc_id']]
 return {'answer':answer,'refused':refused,'sources':sources,'guardrail_decisions':{**guard,'harm':harm,'threshold_refused':refused}}
