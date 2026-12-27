"""Сон в Маятнике, настоящий BlindMind, игра на чутьё. Бодрый и поспавший прожили ОДНИ И ТЕ ЖЕ партии; поспавший потом заново проходит их в памяти и чинит, где ожидал не то. Новых партий во сне нет."""
import sys,json,random,copy;sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/src')
from debilgi.play import blind as B
from debilgi.games.pendulum import Pendulum
class Rem(B.Feel):
    def __init__(s):super().__init__();s.mem=[]
    def learn(s,seen,way,more):super().learn(seen,way,more);s.mem.append((seen,way,more))
    def sleep(s,times,rate,seed):
        d=random.Random(seed);M=list(s.mem);u=s.usual
        for t in range(times):
            d.shuffle(M)
            for seen,way,more in M:
                P=[s.told[p][way] for p in s.parts(seen) if p in s.told and way in s.told[p]]
                if not P:continue
                e=more-u-sum(g[2] for g in P)
                for g in P:g[2]+=rate/(1+t)*e/len(P)
seed,T,M,arms=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),json.loads(sys.argv[4]);G=Pendulum(2)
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
m=B.BlindMind(seed=seed);f=m.feels[B.named(G)]=Rem();m.practise(G,T);z=B.Feel()
m2=B.BlindMind(seed=seed);f2=m2.feels[B.named(G)]=Rem();m2.practise(G,2*T)
print(json.dumps([seed,T,'бодрый',.5,match(f,z,M,seed)]));print(json.dumps([seed,T,'вдвое больше партий',match(f2,f,M,seed),match(f2,z,M,seed)]))
for k,r in arms:
    g=copy.deepcopy(f);g.sleep(k,r,seed);print(json.dumps([seed,T,f'сон {k}x{r}',match(g,f,M,seed),match(g,z,M,seed)]),flush=True)
