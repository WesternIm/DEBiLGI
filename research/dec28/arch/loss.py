"""Сколько слов теряется на каждом этаже: разбор слов -> сырая мысль -> мысль после проверки. 400 фраз Википедии."""
import sys,json,glob,re,collections as C
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language.structured_utterance import analyze_structured_utterance as A
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/rd-?.txt')) for l in open(f)]
print({k:str(v)[:200] for k,v in R[1].items()})
n=C.Counter();U=C.Counter()
for x in R:
    a=A(x['s'],whole=True);side='прочитано' if x['r'] else 'пусто'
    n[side]+=1;n[side,'предложений внутри >1']+=len(a.clauses)>1;n[side,'связки между предложениями']+=bool(a.clause_links);n[side,'поправки слов']+=bool(a.corrections)
    n[side,'помечено неподдержанным']+=any(c.unsupported for c in a.clauses)
    n[side,'из них есть связь у каждого слова']+=len({d.dependent_index for d in getattr(a,'dependencies',())})>0
    if not x['r']:
        for c in a.clauses:
            for u in c.unsupported:U[u]+=1
for k in sorted(n,key=str):print(k,n[k])
print(U.most_common(15));print([k for k in dir(a) if not k.startswith('_')])
