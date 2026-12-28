import sys,json,re,random,time,signal,collections as C
from debilgi.config import apply_thought_profile; apply_thought_profile()
import debilgi.language.soundness as S
import debilgi.language.semantic_graph as SG
from debilgi.language.semantic_graph import read_thoughts
import pymorphy3;M=pymorphy3.MorphAnalyzer()
k,n,N=map(int,sys.argv[1:4]);A=[]
for art in json.load(open('/tmp/sq/ru.json'))['data']:
    for p in art['paragraphs']:
        c=p['context'];e=[0]+[m.end() for m in re.finditer(r'[.!?]\s+(?=[^\W\d_a-zа-я]|\d)',c)]+[len(c)];A+=[c[i:j].strip() for i,j in zip(e,e[1:]) if j-i>15]
random.Random(9).shuffle(A);A=A[:N][k::n]
class TO(Exception):pass
signal.signal(signal.SIGALRM,lambda *a:(_ for _ in ()).throw(TO()))
orig=S.sound
def g(t):return ('НЕ ' if t.negated else '')+t.predicate.lemma,[(d.role,((d.argument.preposition or '')+' '+d.argument.head.lemma).strip()) for d in t.dependencies]
def rd(s,raw=False):
    S.sound=(lambda th,*a,**k:th) if raw else orig
    signal.setitimer(signal.ITIMER_REAL,4)
    try:return [g(t) for t in read_thoughts(s)]
    except TO:return None
    except Exception as e:return ['ERR '+type(e).__name__]
    finally:signal.setitimer(signal.ITIMER_REAL,0);S.sound=orig
def verbs(s):return [w for w in re.findall(r'\w+',s) if M.parse(w.lower())[0].tag.POS in('VERB','PRTS')]
for s in A:
    t=time.time();r=rd(s);dt=time.time()-t;raw=rd(s,True) if not r else None
    print(json.dumps(dict(s=s,r=r,raw=raw,t=round(dt,2),v=verbs(s)),ensure_ascii=False),flush=True)
