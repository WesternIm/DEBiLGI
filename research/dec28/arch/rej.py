import sys,json,glob,random,signal
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language import semantic_graph as G,soundness as S
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/veto-?.txt')) for l in open(f)];R=[x for x in R if x[1]==0 and x[4]];random.Random(4).shuffle(R)
old=S.doubts;log=[]
def d(t,*a,**b):
    r=old(t,*a,**b);log.append((r,t));return r
S.doubts=d
signal.signal(signal.SIGALRM,lambda *a:(_ for _ in()).throw(TimeoutError()))
for x in R[:32]:
    log.clear();signal.alarm(8)
    try:G.read_thoughts(x[0])
    except TimeoutError:pass
    signal.alarm(0);seen=set()
    print('*',x[0][:230])
    for r,t in log:
        s=(t.predicate.surface,tuple((q.role,(q.argument.preposition or '')+' '+' '.join(m.surface for m in q.argument.modifiers)+' '+q.argument.head.surface) for q in t.dependencies))
        if s in seen or not r:continue
        seen.add(s);print('     ',r,s)
        if len(seen)>1:break
