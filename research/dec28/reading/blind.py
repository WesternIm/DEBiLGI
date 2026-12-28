"""Слепое пятно: фраза не читается целиком -> читается без одного слова, и так по очереди. Дальше бот отвечает по чтению, где больше участников вопроса."""
import sys;a=sys.argv[:];sys.argv=['x','duo-0','1','0','1']
src=open('/tmp/s/part.py').read().split("async def go():")[0];exec(src);sys.argv=a
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language.semantic_graph import read_thoughts
import glob
f,k,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);D=json.load(open(f'/tmp/s/duo-{f}.json'));random.Random(5).shuffle(D)
if f!='0':
    sn={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))};D=[x for x in D if x['q'] not in sn]
R=sorted(json.loads(l) for g in glob.glob(f'/tmp/s/part{f}-?.txt') for l in open(g));R=[r for r in R if silent(r[4])]
def views(line,q):
    T=line.split();qw=[w for w in q.split() if len(w)>3];out=[]
    for i in range(len(T)):
        if any(near(T[i],w) for w in qw):continue
        s=' '.join(T[:i]+T[i+1:])
        try:th=read_thoughts(s)
        except Exception:continue
        hs=[x for t in th for x in [t.predicate.lemma]+[d.argument.head.lemma for d in t.dependencies if d.role!='unread']]
        if hs:out.append((sum(any(near(w,h_) for h_ in hs) for w in qw),len(hs),s,T[i]))
    out.sort(key=lambda o:(-o[0],-o[1]));res=[]
    for o in out:
        if o[0] and len(res)<2 and all(o[:2]!=p[:2] for p in res):res.append(o)
    return res
async def go():
    for r in R[k::n]:
        x=D[r[0]];z=None;w='молчит';u=''
        for hit,_,s,drop in views(x['line'],x['q']):
            for q in [x['q']]+[p[1] for p in plans(x['q'],s)[:1]]:
                z=await ask(s,q)
                if not silent(z):w='слепое пятно';u=drop+' // '+q;break
            if not silent(z):break
        print(json.dumps([r[0],w,x['okline'],x['q'],z,x['want'],u],ensure_ascii=False),flush=True)
asyncio.run(go())
