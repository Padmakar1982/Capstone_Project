"""Four retrieval methods, optional local embedding and reranking models."""
import json,re,math
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def tokens(s): return re.findall(r'[a-z0-9]+',s.lower())
def corpus(): return json.loads((ROOT/'data/help_center.json').read_text())
def indexed(d): return f"{d['doc_id']}: {d['text']}"
class Retriever:
 def __init__(self,mode='stub'):
  self.docs=corpus();self.texts=[indexed(d) for d in self.docs];self.mode=mode
  self.toks=[tokens(t) for t in self.texts];self.df=Counter(w for t in self.toks for w in set(t));self.avg=sum(map(len,self.toks))/len(self.toks)
  if mode=='local':
   from sentence_transformers import SentenceTransformer,CrossEncoder
   self.embedder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2');self.cross=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2');self.vec=self.embedder.encode(self.texts,normalize_embeddings=True)
  else:
   from sklearn.feature_extraction.text import TfidfVectorizer
   self.tfidf=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2),norm='l2');self.vec=self.tfidf.fit_transform(self.texts).toarray()
  assert np.allclose(np.linalg.norm(self.vec,axis=1),1,atol=1e-6)
 def embed(self,q):
  if self.mode=='local':return self.embedder.encode([q],normalize_embeddings=True)[0]
  return self.tfidf.transform([q]).toarray()[0]
 def dense_scores(self,q):return self.vec@self.embed(q)
 def dense(self,q):return list(np.argsort(-self.dense_scores(q))[:10])
 def bm25(self,q):
  qtok=tokens(q);scores=[];n=len(self.docs)
  for t in self.toks:
   tf=Counter(t);s=0.
   for w in qtok:
    if not tf[w]:continue
    idf=math.log(1+(n-self.df[w]+.5)/(self.df[w]+.5));s+=idf*tf[w]*2.2/(tf[w]+1.2*(.25+.75*len(t)/self.avg))
   scores.append(s)
  return [i for i in np.argsort(-np.array(scores)) if scores[i]>0][:10]
 def hybrid(self,q):
  scores=Counter()
  for ranking in [self.dense(q),self.bm25(q)]:
   for rank,i in enumerate(ranking,1):scores[int(i)]+=1/(60+rank)
  return sorted(scores,key=lambda i:(-scores[i],i))[:10]
 def rerank(self,q):
  ids=self.hybrid(q)
  if self.mode=='local':s=self.cross.predict([(q,self.texts[i]) for i in ids]);return [i for _,i in sorted(zip(s,ids),key=lambda p:(-p[0],p[1]))]
  # Explicitly labelled lexical fallback, not a trained cross-encoder.
  b=self.bm25(q);return sorted(ids,key=lambda i:(b.index(i) if i in b else 100, self.hybrid(q).index(i)))
 def rank(self,q,method):return getattr(self,method)(q)
 def top_similarity(self,q):return float(np.max(self.dense_scores(q)))
