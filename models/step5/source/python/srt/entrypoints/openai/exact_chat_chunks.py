"""Reuse exactly encoded, unchanged text segments across growing Step5 chats."""
from array import array
from collections import OrderedDict
from itertools import chain
import json,os,re,sys,threading,weakref

from sglang.srt.entrypoints.openai.parallel_prompt_encode import _added_spans,_alternation

_DIGITS=r'\p{N}{1,3}'
_IDEO=r'[一-龥぀-ゟ゠-ヿ]+'
_WORDS='[!"#$%&\'()*+,\\-./:;<=>?@\\[\\\\\\]^_\x60{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+'
_CUT=re.compile(r'(?<=[A-Za-z])(?= [A-Za-z])')
_LOCK=threading.RLock()
_STATES=weakref.WeakKeyDictionary()
_PID=os.getpid()
_LIMIT=128*1024*1024

def _build(tok):
    backend=getattr(tok,'_tokenizer',None)
    if not getattr(tok,'is_fast',False) or backend is None:return None
    config=json.loads(backend.to_str())
    pre=config.get('pre_tokenizer') or {}
    parts=pre.get('pretokenizers',[])
    if config.get('normalizer') not in (None,{'type':'Sequence','normalizers':[]}):return None
    if pre.get('type')!='Sequence' or len(parts)!=4:return None
    if any(p.get('type')!='Split' or p.get('behavior')!='Isolated' or p.get('invert') or p.get('pattern')!={'Regex':regex} for p,regex in zip(parts[:3],(_DIGITS,_IDEO,_WORDS))):return None
    if parts[3].get('type')!='ByteLevel' or parts[3].get('add_prefix_space') or parts[3].get('use_regex'):return None
    if config['model'].get('type')!='BPE' or config['model'].get('dropout') is not None:return None
    if getattr(tok,'split_special_tokens',False):return None
    added=list(backend.get_added_tokens_decoder().values())
    if any(t.lstrip or t.rstrip or t.single_word for t in added):return None
    raw=_alternation(t.content for t in added if not t.normalized and t.content)
    norm=_alternation(t.content for t in added if t.normalized and t.content)
    # The reference tokenizer must agree with the backend before using the fast path.
    sample='A small example. 3021 中文 Ａ e\u0301 <｜begin▁of▁sentence｜> word.'
    if list(tok.encode(sample,add_special_tokens=False))!=backend.encode(sample,add_special_tokens=False).ids:return None
    return dict(backend=backend,raw=raw,norm=norm,cache=OrderedDict(),bytes=0,hits=0,misses=0,chars_hit=0,chars_miss=0)

def _split(text,state,target=8192):
    # The first two splits isolate digits and ideographs. For the verified final
    # expression, ASCII "letter| space letter" ends the preceding word. The space
    # belongs to the next pre-token. Added-token spans may contain arbitrary text.
    n=len(text);start=pos=0;result=[]
    for s,e in _added_spans(text,state['raw'],state['norm'])+[(n,n)]:
        while start+target<s:
            match=_CUT.search(text,max(start+target,pos+1),s)
            if match is None:break
            cut=match.start();result.append(text[start:cut]);start=cut
        if e-start>=target and e<n:
            result.append(text[start:e]);start=e
        pos=e
    result.append(text[start:])
    return result

def state_for(tok):
    global _PID,_STATES
    with _LOCK:
        if _PID!=os.getpid():
            _STATES=weakref.WeakKeyDictionary();_PID=os.getpid()
        if tok not in _STATES:_STATES[tok]=_build(tok)
        return _STATES[tok]

def try_encode(tok,text,kwargs):
    if not isinstance(text,str) or len(text)<8192 or (kwargs or {}).get('add_special_tokens',True) or set(kwargs or {})-{'add_special_tokens'}:return None
    state=state_for(tok)
    if state is None:return None
    backend=state['backend']
    if backend.padding is not None or backend.truncation is not None or backend.encode_special_tokens:return None
    chunks=_split(text,state)
    ids=[];missing={}
    with _LOCK:
        cache=state['cache']
        for i,part in enumerate(chunks):
            val=cache.get(part)
            if val is None:
                missing.setdefault(part,[]).append(i);state['misses']+=1;state['chars_miss']+=len(part)
            else:
                cache.move_to_end(part);state['hits']+=1;state['chars_hit']+=len(part)
            ids.append(val)
    if missing:
        encoded=backend.encode_batch(list(missing),add_special_tokens=False)
        for (part,positions),enc in zip(missing.items(),encoded,strict=True):
            val=array('I',enc.ids)
            for i in positions:ids[i]=val
            size=sys.getsizeof(part)+sys.getsizeof(val)+128
            with _LOCK:
                if size<=_LIMIT and part not in cache:
                    while state['bytes']+size>_LIMIT and cache:
                        k,v=cache.popitem(last=False)
                        state['bytes']-=sys.getsizeof(k)+sys.getsizeof(v)+128
                    cache[part]=val;state['bytes']+=size
    return list(chain.from_iterable(ids))

