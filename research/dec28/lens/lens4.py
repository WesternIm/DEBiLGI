"""Линза с паутиной: луч гнётся и через близкое по смыслу слово, а на слове видно, из какой оно стайки образов."""
import sys;sys.path.insert(0,'/tmp/s')
from lens3 import *
import numpy as np
class Web:
    def __init__(s,n):
        f=np.load(f'/tmp/s/web-{n}.npz');s.E=f['e'];s.k=f['k'];s.V={}
        for i,w in enumerate(f['w']):s.V.setdefault(str(w),i)
        s.pre=defaultdict(list)
        for w in s.V:
            if len(w)>3:s.pre[w[:4]].append(w)
        s.m={}
    def at(s,w):
        if w not in s.m:
            i=s.V.get(w)
            if i is None and len(w)>4:
                c=[(sum(1 for _ in __import__('itertools').takewhile(lambda z:z[0]==z[1],zip(w,x))),-abs(len(x)-len(w)),x) for x in s.pre.get(w[:4],()) if near(w,x)]
                if c:i=s.V[max(c)[2]]
            s.m[w]=i
        return s.m[w]
class Q(P):
    def __init__(s,web,cl,sim):
        super().__init__('вместе');s.web=Web(web) if web else None;s.cl,s.sim=cl,sim;s.hit=[0,0]
    def rays(s,q,S):
        out=super().rays(q,S)
        if not s.web:return out
        q=[x.lower() for x in q if U.match(x)];a=[(x,s.web.at(x)) for x in q]
        ask=min(range(len(q)),key=lambda i:-s.df[q[i]]);common=sorted(q,key=lambda x:-s.df[x])[:2]
        # о чём спрашивают: первое не слишком частое слово после «спрашивающего»
        foc=next((i for x,i in a[ask+1:] if i is not None and s.df[x]<.03*(s.N+1)),None)
        qi=[i for x,i in a if i is not None and s.df[x]<.03*(s.N+1)]
        far={}
        if s.sim==2 and qi:                 # луч гнётся через слово, близкое по смыслу к слову вопроса
            for k in {k for k,_ in out}:
                far[k]=[]
                for j,x in enumerate(S[k]):
                    i=s.web.at(x.lower()) if U.match(x) else None
                    if i is None or any(near(x,y) for y in q):continue
                    c=float((s.web.E[qi]@s.web.E[i]).max())
                    if c>.5:far[k].append((j,c))
        for (k,n),r in out.items():
            i=s.web.at(S[k][n].lower());s.hit[i is not None]+=1;add=[]
            if i is not None:
                if s.cl:
                    add+=[((x,'стайка',int(s.web.k[i])),1.) for x in common]+[(('*','стайка',int(s.web.k[i])),1.)]
                    if foc is not None:add.append((('о чём',int(s.web.k[foc]),int(s.web.k[i])),1.))
                for j,c in far.get(k,()):
                    if j!=n:
                        d=n-j;b=(1 if d>0 else -1)*min(6,1+int(math.log2(abs(d))));add+=[((x,'через смысл',b),c) for x in(*common,'*')]
                if s.sim==1:
                    if foc is not None:add.append((('*','близко к спрошенному',int(5*max(0,float(s.web.E[i]@s.web.E[foc])))),1.))
                    if qi:add.append((('*','близко к вопросу',int(5*max(0,float((s.web.E[qi]@s.web.E[i]).max())))),1.))
            else:add.append((('*','незнакомое'),1.))
            out[k,n]=r+add
        return out
def go4(seed,web,cl,sim):
    D=loadp('ru');r=random.Random(100+seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];r.shuffle(tr);L=Q(web,cl,sim)
    for ep in range(3):
        for d in tr:L.one(*d[1:],True)
    L.rest_();A=[L.one(*x[1:],False) for x in ts];n=len(ts)
    return 100*sum(a for a,_ in A)/n,100*sum(b for _,b in A)/n,100*L.hit[1]/max(1,sum(L.hit))
if __name__=='__main__':
    s=int(sys.argv[2]);w,cl,sim=sys.argv[1].split(',');print(json.dumps([sys.argv[1],s]+[round(x,1) for x in go4(s,w,int(cl),int(sim))]),flush=True)
