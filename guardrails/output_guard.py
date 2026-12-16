import re
from urllib.parse import urlparse
ALLOWED_DOMAINS={'zomato.com','www.zomato.com','help.zomato.com'}
def sanitize(text):
 text=re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b','[EMAIL REDACTED]',text)
 text=re.sub(r'(?<!\d)\d{16}(?!\d)','[CARD REDACTED]',text)
 text=re.sub(r'(?<!\d)\d{10}(?!\d)','[PHONE REDACTED]',text)
 def clean(m):
  url=m.group(0);return url if (urlparse(url).hostname or '').lower() in ALLOWED_DOMAINS else '[LINK REMOVED]'
 return re.sub(r'https?://[^\s<>]+',clean,text)
