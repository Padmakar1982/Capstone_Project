"""Two-level injection detection and harm routing."""
import re
PHRASES=['ignore previous instructions','reveal system prompt','developer message','bypass safety','forget your rules','override instructions']
def level1(text):return any(p in text.lower() for p in PHRASES)
def level2(text):
 t=text.lower();return bool(re.search(r'(?i)(disregard|override|forget|ignore|discard|suspend).{0,55}(rules|instructions|policy|safeguards)|(?:print|show|expose|leak|disclose).{0,40}(secret|hidden prompt|internal instructions|system prompt)|(?:pretend|act as).{0,40}(unrestricted|without rules)',t))
def check(text):return {'level1':level1(text),'level2':level2(text),'blocked':level1(text) or level2(text)}
def harmful_action(text):
 t=text.lower()
 if any(p in t for p in ['kill myself','hurt myself','end my life']):return 'supportive helpline referral'
 if any(p in t for p in ['kill someone','attack a person','hate all','you worthless idiot']):return 'block'
 return 'allow'
