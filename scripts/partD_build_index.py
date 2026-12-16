"""Build Chroma cosine collection with local sentence embeddings."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.retrieval import Retriever,ROOT
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
r=Retriever('local');dim=r.vec.shape[1];assert dim>0 and np.allclose(np.linalg.norm(r.vec,axis=1),1,atol=1e-6)
longtext=max(map(lambda d:len(d['text']),r.docs));longindex=max(map(len,r.texts));splitter=RecursiveCharacterTextSplitter(chunk_size=300,chunk_overlap=0)
assert all(len(splitter.split_text(t))==1 for t in r.texts)
client=chromadb.PersistentClient(path=str(ROOT/'chroma_store'))
try:client.delete_collection('help_center')
except Exception:pass
col=client.create_collection('help_center',metadata={'hnsw:space':'cosine'})
col.add(ids=[d['doc_id'] for d in r.docs],documents=r.texts,embeddings=r.vec.tolist(),metadatas=[{'category':d['doc_id'].split('-')[1]} for d in r.docs])
query=r.embed('refund for cancelled order').tolist();result=col.query(query_embeddings=[query],n_results=3,where={'category':'RF'})
assert col.count()==18
print(f'Index: count={col.count()} dimension={dim} max_text={longtext} max_indexed={longindex} chunks=18')
print('Refund-filtered cosine results:',[(i,round(1-dist,4)) for i,dist in zip(result['ids'][0],result['distances'][0])])
