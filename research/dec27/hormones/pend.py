"""Дофамин в Маятнике, настоящий BlindMind бота, игра на чутьё. Д1: у каждой приметы своя разница с ожиданием. Д2: разница с тем, чего ждал от всех примет вместе."""
import sys,json,random;sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/src')
from debilgi.play import blind as B
from debilgi.games.pendulum import Pendulum
class Dop(B.Feel):
    def __init__(s,kind,a): super().__init__();s.k,s.a=kind,a
    def learn(s,seen,way,more):
        s.learned+=1;s.usual+=(more-s.usual)/s.learned;more-=s.usual;e=s.of(seen,[way])[0] if s.k==2 else 0
        for p in s.parts(seen):
            g=s.told.setdefault(p,{}).setdefault(way,[0.,0.,0.]);g[0]+=1;g[1]+=more
            r=max(1/(g[0]+B._HEARD),s.a) if s.k==1 else s.a
            g[2]+=r*((more-g[2]) if s.k==1 else (more-e))
mode,seed,T,M=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
G=Pendulum(2)
def grow(kind,a,seed):
    m=B.BlindMind(seed=seed)
    if kind: m.feels[B.named(G)]=Dop(kind,a)
    m.practise(G,T);return m.feels[B.named(G)]
def match(x,y,n,seed):
    d=random.Random(seed);w=0
    for i in range(n):
        F=(x,y) if i%2 else (y,x);s=G.start(d)
        while (g:=G.end(s)) is None:
            c={}
            for who in G.choosers(s):
                v=G.seen(s,who);W=G.moves(s,who);c[who]=d.choices(W,B._by_feel(F[who].of(v,W)))[0]
            s=G.after(s,c,d)
        w+=g[0 if i%2 else 1]
    return w/n
base=grow(0,0,seed+500)
class Zero(B.Feel): pass
arms=[(1,.01),(1,.03),(2,.003),(2,.01),(2,.03)] if mode=='dev' else [(0,0),(int(mode[0]),float(mode[2:]))]
for k,a in arms:
    f=grow(k,a,seed);print(json.dumps([mode,seed,k,a,match(f,base,M,seed),match(f,Zero(),M,seed)]),flush=True)
