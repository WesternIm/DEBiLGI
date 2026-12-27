"""Голый текст -> семьи слов -> паутина. Разметка в учёбу не попадает, она только судит результат.
Семья: у двух слов общее начало, их пара хвостов встречается у многих других слов (адрес), и живут они в похожей компании (паутина).
Проверка: в невиданной настоящей фразе прячем слово, даём 5 вариантов одной частоты."""
import sys,glob,random,time,math
import numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import svds
from collections import Counter,defaultdict
from tree import sents,norm
U=__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/ud/';T0=time.time();R=random.Random(4);j=sys.argv[1]
pat={'ru':(['UD_Russian-*/*train*.conllu'],['UD_Russian-*/*test.conllu']),'en':(['UD_English-EWT/*train.conllu'],['UD_English-EWT/*test.conllu']),'tr':(['UD_Turkish-*/*train.conllu'],['UD_Turkish-*/*test.conllu']),'zh':(['UD_Chinese-GSDSimp/*train.conllu'],['UD_Chinese-GSDSimp/*test.conllu'])}[j]
read=lambda ps:[s for p in ps for f in sorted(glob.glob(U+p)) for s in sents([f])]
trn=read(pat[0]);tst=read(pat[1]);seen={' '.join(w[0] for w in s) for s in trn};tst=[s for s in tst if ' '.join(w[0] for w in s) not in seen]
gold=defaultdict(Counter)
for s in trn+tst:
    for f,l,p in s: gold[norm(f)][norm(l)]+=1
bare=lambda S:[[norm(w[0]) for w in s if any(c.isalpha() for c in w[0])] for s in S]
X,Q=bare(trn),bare(tst);C=Counter(w for s in X for w in s);TOT=sum(C.values())
print(j,'слов в голом тексте',TOT,'разных',len(C),'| проверочных фраз',len(Q),flush=True)
def web(S,unit,minc=3,dim=150,win=5):
    c=Counter(unit(w) for s in S for w in s);V={w:i for i,(w,n) in enumerate((w,n) for w,n in c.most_common() if n>=minc)};n=len(V);a=[];b=[]
    for s in S:
        I=[V.get(unit(w),-1) for w in s]
        for i,x in enumerate(I):
            if x<0: continue
            for y in I[i+1:i+1+win]:
                if y>=0 and y!=x: a.append(x);b.append(y)
    a,b=np.array(a),np.array(b);M=sp.coo_matrix((np.ones(2*len(a),dtype=np.float32),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
    r=np.asarray(M.sum(1)).ravel()+1e-9;q=r**.75;q/=q.sum();M=M.tocoo();v=np.log(M.data/(r[M.row]*q[M.col]));k=v>0
    P=sp.csr_matrix((v[k],(M.row[k],M.col[k])),shape=(n,n)).astype(np.float32)
    u,s,_=svds(P,k=min(dim,n-2),random_state=0);E=u*np.sqrt(s);E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
    return V,E,c
V,E,_=web(X,lambda w:w);print('паутина форм',len(V),f'{time.time()-T0:.0f}с',flush=True)
W=[w for w in V if len(w)>1 and w.isalpha()]
cuts=lambda w:range(max(min(3,len(w)),len(w)-5),len(w)+1)
stem=defaultdict(list)
for w in C:
    if w.isalpha():
        for k in cuts(w): stem[w[:k]].append(w)
def pairs(w):
    for k in cuts(w):
        ws=stem.get(w[:k],())
        if len(ws)<=60:
            for b in ws:
                x,y=w[k:],b[k:]
                if b!=w and not(x and y and x[0]==y[0]): yield b,x,y,k
sup=Counter()
for w in C:
    if w.isalpha():
        for b,x,y,k in pairs(w): sup[x,y]+=1
K=20 if len(C)>60000 else 8
rnd=np.array([E[V[R.choice(W)]]@E[V[R.choice(W)]] for _ in range(20000)]);thr=float(np.quantile(rnd,.95))
def fam(us,uw):
    h={}
    for w in sorted(W,key=lambda w:-C[w]):
        best=None
        for b,x,y,k in pairs(w):
            s=sup[x,y]
            if b not in h or us and s<K: continue
            c=float(E[V[w]]@E[V[b]])
            if uw and c<thr: continue
            z=(math.log(s+1) if us else 0)+(6*c if uw else 0)+.5*k
            if best is None or z>best[0]: best=(z,b)
        h[w]=h[best[1]] if best else w
    return h
top={w:gold[w].most_common(1)[0][0] for w in W};S0=R.sample(W,min(6000,len(W)))
def judge(h):
    g=defaultdict(set);f=defaultdict(set)
    for w in W: g[top[w]].add(w);f[h.get(w,w)].add(w)
    p=r=0
    for w in S0:
        a=g[top[w]];b=f[h.get(w,w)];x=len(a&b);p+=x/len(b);r+=x/len(a)
    p/=len(S0);r/=len(S0);return f'чистота {100*p:.0f}, полнота {100*r:.0f}, общий счёт {200*p*r/(p+r):.0f}'
for n,a in (('каждое слово само',None),('только адрес',(1,0)),('только паутина',(0,1)),('адрес + паутина',(1,1))):
    h=fam(*a) if a else {};print(f'  семьи, {n:18}: {judge(h)}',flush=True)
um={}
def uu(w):
    if w in h: return h[w]
    if w not in um:
        b=max(((math.log(sup[x,y])+.8*k,b) for b,x,y,k in pairs(w) if b in h and sup[x,y]>=K),default=None);um[w]=h[b[1]] if b else w
    return um[w]
V2,E2,c2=web(X,uu);print('узлов в паутине семей',len(V2),f'{time.time()-T0:.0f}с',flush=True)
hid=[(s,i) for s in Q for i,w in enumerate(s) if len(w)>=(2 if j=='zh' else 4) and w.isalpha() and len(s)>=5 and C[w]<TOT/3000];R.shuffle(hid);hid=hid[:6000]
bucket=defaultdict(list)
for w in sorted({s[i] for s,i in hid}): bucket[int(math.log2(C[w]+1))].append(w)
def both(s,i,o):
    z=[0]*5;ok=0
    for V_,E_,u in ((V,E,lambda w:w),(V2,E2,uu)):
        I=[V_[u(w)] for k,w in enumerate(s) if k!=i and abs(k-i)<=8 and u(w) in V_]
        if not I: continue
        m=E_[I].sum(0);m/=np.linalg.norm(m)+1e-9
        for k,w in enumerate(o):
            if u(w) in V_: z[k]+=float(E_[V_[u(w)]]@m);ok|=k==0
    return bool(ok and z[0]>=max(z[1:]))
def pick(V,E,u,s,i,o):
    I=[V[u(w)] for k,w in enumerate(s) if k!=i and abs(k-i)<=8 and u(w) in V]
    if not I or u(o[0]) not in V: return None
    m=E[I].sum(0);z=[E[V[u(w)]]@m if u(w) in V else -9e9 for w in o];return z[0]>=max(z[1:]) and z[0]>-9e8
G=defaultdict(lambda:[0]*6);bad=[]
for s,i in hid:
    b=[w for w in bucket[int(math.log2(C[s[i]]+1))] if w!=s[i]]
    if len(b)<4: continue
    o=[s[i]]+R.sample(b,4);A=pick(V,E,lambda w:w,s,i,o);B=pick(V2,E2,uu,s,i,o);D=both(s,i,o)
    for g in ('все','не видел такой формы' if not C[s[i]] else 'видел 1-10 раз' if C[s[i]]<=10 else 'видел часто'):
        x=G[g];x[0]+=1;x[1]+=A is True or bool(A);x[2]+=A is None;x[3]+=bool(B);x[4]+=B is None;x[5]+=D
    if B is not None and not B: bad.append(' '.join(s[max(0,i-6):i]+['['+s[i]+']']+s[i+1:i+7])+'   варианты: '+', '.join(o[1:]))
for g,x in G.items(): print(f'  спрятанное слово, {g}: n={x[0]}; формы {100*x[1]/x[0]:.0f}% (молчит {100*x[2]/x[0]:.0f}%), семьи {100*x[3]/x[0]:.0f}% (молчит {100*x[4]/x[0]:.0f}%); форма+семья вместе {100*x[5]/x[0]:.0f}%; наугад 20%')
N={v:k for k,v in V2.items()};F=defaultdict(list)
for w in W: F[h[w]].append(w)
for w in R.sample([w for w in V2 if c2[w]>=60 and len(w)>3 and TOT/c2[w]>1500] if j!='zh' else [],14 if j=='ru' else 0 if j=='zh' else 5):
    q=np.argsort(-(E2@E2[V2[w]]))[1:7];print('  ',w,F.get(w,[])[:5],'->',[N[x] for x in q])
print('промахи:',*R.sample(bad,min(10,len(bad))),sep='\n');print('секунд',round(time.time()-T0))
