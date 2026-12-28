import sys;sys.path.insert(0,'/tmp/s')
from lens import *
class L2(Lens):
    """block='луч': у каждого луча своя память, сколько раз тянул к ответу и сколько мимо; ненадёжный тухнет сам."""
    def __init__(s,ray=False,**k):
        super().__init__(**k);s.ray=ray;s.h=defaultdict(lambda:[0.,0.]);s.sum=defaultdict(float);s.t=0;s.final=None
    def score(s,R):
        w=s.final if s.final is not None else s.w
        tot=[]
        for r in R:
            if r is None:tot.append(None);continue
            z=0
            for key,v in r:
                x=w[key] if key in w else 0
                if s.ray and x:
                    a,b=s.h[key] if key in s.h else (0,0);x*=abs(a-b+0.)/(a+b+2) if (a-b)*x>0 else 0
                z+=x*v
            tot.append(z)
        return tot,[None if r is None else {} for r in R]
    def step(s,q,t,ok,learn=True):
        if not learn:return super().step(q,t,ok,False)
        s.t+=1;R=s.rays(q,t);tot,_=s.score(R);I=[i for i in range(len(t)) if tot[i] is not None]
        g=max(ok,key=lambda i:tot[i]);rest=[i for i in I if i not in ok]
        if rest:
            r=max(rest,key=lambda i:tot[i])
            G=dict(R[g]);B=dict(R[r])
            if s.ray:
                for k,v in G.items():
                    if k not in B:s.h[k][0]+=v
                for k,v in B.items():
                    if k not in G:s.h[k][1]+=v
            if tot[g]<tot[r]+1:
                for k,v in R[g]:s.w[k]+=s.rate*v;s.sum[k]+=s.t*s.rate*v
                for k,v in R[r]:s.w[k]-=s.rate*v;s.sum[k]-=s.t*s.rate*v
        for x in {x.lower() for x in q}:s.df[x]+=1
        s.N+=1
    def rest_(s):s.final={k:v-s.sum[k]/max(1,s.t) for k,v in s.w.items()}
def go(l,seed,**k):
    D=load(l);r=random.Random(100+seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];out=[]
    r.shuffle(tr)
    for n in(50,200,len(tr)):
        L=L2(**k)
        for ep in range(4):
            for d in tr[:n]:L.step(*d[1:])
        L.rest_();ans=[L.step(*x[1:],learn=False) for x in ts];out.append(100*sum(ans)/len(ts))
    return out,[(x[1],a) for x,a in zip(ts,ans)]
if __name__=='__main__':
    l=sys.argv[1];C=defaultdict(lambda:[0,0])
    for name,k in(('прямые',dict(bend=0)),('гнутся',dict(bend=1)),('гнутся, каждый луч тухнет сам',dict(bend=1,ray=True))):
        X=[go(l,s,block=0,focus=0,**k) for s in range(5)]
        print(l,name,' '.join('%.1f'%(sum(x[0][i] for x in X)/5) for i in range(3)),'по прогонам',[round(x[0][2]) for x in X],flush=True)
        if l=='ru':
            C.clear()
            for x in X:
                for q,a in x[1]:
                    for w in {z.lower() for z in q}&{'где','куда','откуда','когда','кто','сколько','что','какой','почему'}:C[w][0]+=a;C[w][1]+=1
            print({w:f'{100*a/b:.0f}% из {b}' for w,(a,b) in C.items()})
