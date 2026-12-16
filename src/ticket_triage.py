"""Deterministic offline stub; optional transformers generation adapter."""
import json,re
LABELS=['delivery_delay','refund','wrong_item','payment_failure','food_quality','account']
PATTERNS={
 'payment_failure':['deducted','debited','payment failed','charged two','card declined','wallet balance'],
 'wrong_item':['different dish','missing from my bag','wrong order',"someone else's food",'items are missing'],
 'food_quality':['cold and stale','tasted bad','hair in my food','soggy','oily','quality food'],
 'account':['log in','delete my account','phone number','otp','saved address'],
 'refund':['refund','money back','reimbursement'],
 'delivery_delay':['late','rider','after an hour','delivery time','waiting for my order']}
def classify_ticket(text,prompt,model=None,tokenizer=None):
 if model is None:
  t=text.lower();label=next((k for k,phrases in PATTERNS.items() if any(p in t for p in phrases)),None)
  output=json.dumps({'category':label}) if label else '{}'
 else:
  import torch
  message=prompt.replace('{ticket}',text)
  inputs=tokenizer(message,return_tensors='pt')
  with torch.no_grad():out=model.generate(**inputs,do_sample=False,max_new_tokens=32)
  output=tokenizer.decode(out[0][inputs['input_ids'].shape[-1]:],skip_special_tokens=True)
 try:
  value=json.loads(output);label=value.get('category');return label if list(value)==['category'] and label in LABELS else None
 except (ValueError,TypeError):return None
