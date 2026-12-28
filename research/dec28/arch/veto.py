"""Кто вычёркивает: сырая мысль не построена вовсе или построена и забракована проверкой, и чем именно. Настоящие фразы, которые остались пустыми."""
import sys,json,glob,time,signal,collections as C
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language import semantic_graph as G,soundness as S
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/rd-?.txt')) for l in open(f)];R=[x for x in R if not x['r']]
k,n=map(int,sys.argv[1:]);old=S.doubts;log=[]
def d(*a,**b):
    r=old(*a,**b);log.append(tuple(x.split(':')[0] for x in r));return r
S.doubts=d
def al(*a):raise TimeoutError
signal.signal(signal.SIGALRM,al)
G.read_thoughts('Пушкин умер в январе.')
for i,x in enumerate(R):
    if i%n!=k:continue
    log.clear();signal.alarm(8)
    try:r=len(G.read_thoughts(x['s']))
    except TimeoutError:r=-1
    signal.alarm(0)
    print(json.dumps([x['s'],r,sorted({y for z in log for y in z}),sum(bool(z) for z in log),len(log),[list(z) for z in log][:12]],ensure_ascii=False),flush=True)
