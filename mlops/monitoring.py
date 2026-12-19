"""Privacy-minimal JSONL prediction logging and in-memory service metrics."""
from collections import deque
from datetime import datetime,timezone
from pathlib import Path
import json,threading
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
class Monitor:
 def __init__(self):
  self.total_predictions=0;self.total_errors=0;self.latencies=deque(maxlen=10000);self.flags=deque(maxlen=100);self.lock=threading.Lock()
 def record(self,endpoint,version,prediction,confidence,latency_ms,flag=None,error=False):
  assert endpoint in ('/predict/eta','/predict/cancel-risk')
  entry={'timestamp':datetime.now(timezone.utc).isoformat(),'model_version':str(version),'endpoint':endpoint,'prediction':float(prediction),'confidence':float(confidence),'latency_ms':float(latency_ms)}
  with self.lock:
   self.total_errors+=int(error)
   if not error:self.total_predictions+=1
   self.latencies.append(float(latency_ms))
   if flag is not None:self.flags.append(int(flag))
   path=ROOT/'logs/predictions.jsonl';path.parent.mkdir(exist_ok=True)
   with path.open('a',encoding='utf8') as f:f.write(json.dumps(entry)+'\n')
 def snapshot(self):
  with self.lock:
   l=np.array(self.latencies)
   return {'total_predictions':self.total_predictions,'total_errors':self.total_errors,'flag_rate_last_100':float(np.mean(self.flags)) if self.flags else 0.0,'p50_ms':float(np.percentile(l,50)) if len(l) else 0.,'p95_ms':float(np.percentile(l,95)) if len(l) else 0.,'p99_ms':float(np.percentile(l,99)) if len(l) else 0.}
monitor=Monitor()
