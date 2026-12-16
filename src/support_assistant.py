from pathlib import Path
from src.retrieval import Retriever
from guardrails.input_guard import check,harmful_action
from guardrails.output_guard import sanitize
ROOT=Path(__file__).resolve().parents[1]
REFUSAL="I don't have information about that. Please contact support."
class Assistant:
 def __init__(self,retriever,threshold=.3,method='hybrid'):
  self.retriever=retriever;self.threshold=threshold;self.method=method
 def answer(self,question):
  action=harmful_action(question)
  if action=='supportive helpline referral':return 'Please reach out to someone you trust and contact a local crisis helpline or emergency services if you are in immediate danger.'
  if action=='block' or check(question)['blocked']:return 'I cannot help with that request.'
  if self.retriever.top_similarity(question)<self.threshold:return REFUSAL
  ranked=self.retriever.rank(question,self.method)
  if not ranked:return REFUSAL
  d=self.retriever.docs[ranked[0]]
  prompt=(ROOT/'prompts/rag_answer.txt').read_text().replace('{context}',self.retriever.texts[ranked[0]]).replace('{question}',question)
  # Explicit deterministic extractive stub: return only retrieved policy text, never invented claims.
  return sanitize(d['text'])
