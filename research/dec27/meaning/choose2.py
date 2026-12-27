"""Одна жизнь без помощи. Команда -> сделал по-своему -> увидел, что было надо -> дальше. Каждая команда один раз, счёт идёт с первой.
Виды перемен не даны: из каждой увиденной перемены сам вынимает «выкройку» (какие места изменились и из каких кусков старого мира собраны) и примеряет её потом куда угодно.
Дано: глаза (места по порядку, что в них лежит, соседи, где трогали только что). Слова это номера."""
import sys,json,random,math,itertools,time
import numpy as np
from collections import Counter,defaultdict
world,seed,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);MEM=sys.argv[4]=='память' if len(sys.argv)>4 else False;HIST=[];P=__import__('os').environ.get('DEBILGI_LAB','/tmp')+f'/scone/scone/data/{world}/'
def row(s): return tuple(c.split(':')[1] if c.split(':')[1]!='_' else '' for c in s.split())
def load(p):
    o=[]
    for q in json.load(open(P+p)):
        st=[row(q['initial_env'])]+[row(u['after_env']) for u in q['utterances']];U=[u['instruction'].lower().replace(',',' , ').split() for u in q['utterances']]
        o.append([(st[:k+1],u,st[k+1]) for k,u in enumerate(U) if u])
    return o
def pieces(v,b,i,ch):
    """из каких кусков старого мира собрано новое содержимое места i"""
    o=[];k=0
    while k<len(v):
        best=None
        for j in [i]+[x for x in ch if x!=i]:
            x=b[j];n=0
            while n<len(x) and k+n<len(v) and x[n]==v[k+n]:n+=1
            if n and (best is None or n>best[1]):best=(j,n)
        r=1
        while k+r<len(v) and v[k+r]==v[k]:r+=1
        if best and best[1]>=r and not(best[1]<len(b[best[0]]) and best[0]!=i):o.append(('к',best[0],best[1]));k+=best[1]
        else:o.append(('б',v[k],r));k+=r
    return o
def cut(b,a):
    """выкройка: роли мест R0,R1.. и букв c0,c1.., и как собрать новый мир"""
    R=[];L=[];rl=lambda i:R.index(i) if i in R else (R.append(i),len(R)-1)[1];ll=lambda c:L.index(c) if c in L else (L.append(c),len(L)-1)[1]
    if len(a)==len(b):
        ch=[i for i in range(len(b)) if a[i]!=b[i]]
        if not 0<len(ch)<=2:return None
        ch.sort(key=lambda i:len(a[i])-len(b[i]));[rl(i) for i in ch];t=[]
        for i in ch:
            q=[]
            for p in pieces(a[i],b,i,ch):
                if p[0]=='к':
                    n=len(b[p[1]]);q.append(('к',rl(p[1]),'всё' if p[2]==n else p[2]-n))
                else:q.append(('б',ll(p[1]),'столько же' if p[2]==len(b[i]) else p[2]))
            t.append((rl(i),tuple(q)))
        return ('место',tuple(t),len(R),len(L)),tuple(R),tuple(L)
    if len(a)==len(b)-1:
        for i in range(len(b)):
            if b[:i]+b[i+1:]==a:return ('меньше',(),1,0),(i,),()
    if len(a)==len(b)+1:
        for i in range(len(a)):
            if a[:i]+a[i+1:]==b and len(a[i])==1:return ('больше',(),1,1),(i,),(a[i],)
    return None
def sew(T,b,R,L):
    k,t,_,_=T
    if k=='меньше':return b[:R[0]]+b[R[0]+1:]
    if k=='больше':return b[:R[0]]+(L[0],)+b[R[0]:]
    o=list(b)
    for i,q in t:
        v=''
        for p in q:
            if p[0]=='к':
                x=b[R[p[1]]];n=len(x) if p[2]=='всё' else len(x)+p[2]
                if n<=0:return None
                v+=x[:n]
            else:
                n=len(b[R[i]]) if p[2]=='столько же' else p[2]
                if n<=0:return None
                v+=L[p[1]]*n
        o[R[i]]=v
    return tuple(o)
TM=Counter();LET=set()
def options(b):
    o={}
    al=sum(TM.values())
    for T,c_ in TM.most_common(14):
        if al>60 and c_<al*.01:break
        n=len(b)+(T[0]=='больше')
        for R in itertools.permutations(range(n),T[2]):
            for L in itertools.product(sorted(LET),repeat=T[3]):
                a=sew(T,b,R,L)
                if a is not None and a!=b and a not in o:o[a]=(T,R,L)
    return o
def feats(h,c,last):
    T,R,L=c;b=h[-1];n=len(b);f=[('вид',T),('повтор',bool(last) and last[0]==T)]
    for r,v in enumerate(R):
        g=[('слева',v),('справа',n-1-v)]
        if T[0]!='больше':
            x=b[v];g+=[('цвет',z) for z in set(x)]+[('размер',len(x))]+([('верх',x[0]),('низ',x[-1])] if x else [])
            for d,w in((-1,'сосед слева'),(1,'сосед справа')):
                if 0<=v+d<n:g+=[(w,z) for z in set(b[v+d])]
        if last:g+=[('где трогали',q) for q,w in enumerate(last[1]) if w==v]
        for k,z in g:f+=[(k,z),(k,r,z)]
    if len(R)==2:f+=[('сдвиг',R[0]-R[1]),('сторона',R[0]>R[1])]
    for r,c_ in enumerate(L):
        f+=[('буква',c_),('буква',r,c_)]+[('пропало на шаге',s) for s in range(1,len(h)) if c_ in set(''.join(h[s-1]))-set(''.join(h[s]))]
        if len(h)>1 and c_ in set(''.join(h[-2]))-set(''.join(h[-1])):f.append(('пропало','только что'))
    if MEM:
        # как то, что я собираюсь сделать, относится к тому, что я уже делал
        a=sew(T,b,R,L)
        for s in range(len(h)-1):
            if h[s]==a:f+=[('вернул как было',len(h)-1-s),('вернул как было','когда-то')]
        for s,(T2,R2,L2) in enumerate(HIST):
            back=len(HIST)-s
            for w in((('шагов назад',back),) + ((('шаг номер',s+1),) if s<4 else ())):
                if T2==T:f+=[('то же действие',w)]
                if T2==T and R2==R and L2==L:f+=[('то же самое целиком',w)]
                if T2==T and L2==L and R2!=R:f+=[('то же, другое место',w)]
                if T2!=T and set(R2)&set(R):f+=[('другое, то же место',w)]
                if R2 and R and R2[-1]==R[0]:f+=[('с тем, куда делал',w)]
                if R2 and R and R2[0]==R[-1] and len(R)>1:f+=[('туда, откуда брал',w)]
        if HIST and not any(set(R2)&set(R) for _,R2,_ in HIST):f+=[('место ещё не трогал',True)]
    return f
FI,TI,WC={},{},Counter();V=9000;FM=2200
W=np.zeros((FM,V),np.float32);n_=np.zeros((FM,V),np.float32);cf=np.zeros(FM);tc=np.zeros(V);tot=0;G=np.ones((FM,V),np.float32);kinds=[]
def fid(x):
    if x not in FI and len(FI)<FM:FI[x]=len(FI);kinds.append(x[0])
    return FI.get(x,FM-1)
def toks(u):
    o=[];g='^';big={w for w,_ in WC.most_common(25)}
    for i,w in enumerate(u):
        o+=[w,(u[i-1] if i else '^')+' '+w,g+'~'+w]
        if w in big:g=w
    if MEM:o.append('#коротко %d'%min(len(u),6))
    r=set()
    for t in o:
        if t not in TI and len(TI)<V:TI[t]=len(TI)
        if t in TI:r.add(TI[t])
    return np.array(sorted(r))
def regate():
    F,Tn=len(FI),len(TI);pw=(n_[:F,:Tn]+cf[:F,None]/max(tot,1)*2)/(tc[:Tn]+2);pf=(cf[:F]/max(tot,1)+1e-6)[:,None];mi=np.where(pw>0,pw*np.log(np.maximum(pw,1e-9)/pf),0);k=np.array(kinds[:F]);M={q:np.maximum(mi[k==q].sum(0),0) for q in set(kinds)};top=np.maximum.reduce(list(M.values()))+1e-6
    for q in M:G[np.ix_(k==q,np.arange(Tn))]=(M[q]/top)**2

HOW,DREAM=(sys.argv[5].split('+')+[''])[:2];OLD=[]
flat=lambda p:[x for q in load(p) for x in [(h,u,a,cut(h[-2],h[-1]) if len(h)>1 else None) for h,u,a in q]]
pool=flat('train_sequences.json');rnd=random.Random(seed);rnd.shuffle(pool);ex=flat('test_sequences.json');random.Random(7).shuffle(ex);ex=ex[:400]
HEAR=Counter()
def think(x):
    h,u,a,PL=x;t=toks(u);o=options(h[-1]);A=list(o)
    if not A:return t,A,o,[],0,0
    F=[[fid(y) for y in feats(h,o[x_],PL)] for x_ in A];M=(W[:len(FI)][:,t]*G[:len(FI)][:,t]).sum(1);z=np.array([M[np.minimum(f,len(M)-1)].sum() for f in F]);g=int(z.argmax());s=np.sort(z)
    return t,A,o,F,g,((s[-1]-s[-2])/(abs(s[-1])+1e-6) if len(s)>1 and s[-1]>0 else 0)
def new(u):
    # сколько незнакомого, и часто ли он это слышит вокруг
    g=set(u)|{a+' '+b for a,b in zip(u,u[1:])};return sum(HEAR[w]/(1+ASK[w])**2 for w in g)/len(g)
ASK=Counter();curve={};p=0;k=0
while k<N:
    B=pool[p:p+8];p+=8
    for x in B:HEAR.update(set(x[1])|{a+' '+b for a,b in zip(x[1],x[1][1:])})
    if HOW=='наугад':c_=B[0]
    elif HOW=='сомнение':c_=min(B,key=lambda x:think(x)[5])
    elif HOW=='новое':c_=max(B,key=lambda x:new(x[1]))
    else:
        r1={id(x):i for i,x in enumerate(sorted(B,key=lambda x:think(x)[5]))};r2={id(x):i for i,x in enumerate(sorted(B,key=lambda x:-new(x[1])))};c_=min(B,key=lambda x:r1[id(x)]+r2[id(x)])
    h,u,a,PL=c_;t,A,o,F,g,_=think(c_);k+=1;ok=bool(A) and A[g]==a;c=cut(h[-1],a);ASK.update(set(u)|{x+' '+y for x,y in zip(u,u[1:])})
    if c:
        TM[c[0]]+=1;LET.update(x for y in a+h[-1] for x in y);ft=[fid(x) for x in feats(h,c,PL)]
        if not ok:
            d=Counter(ft);d.subtract(Counter(F[g])) if A else None
            for f,v in d.items():
                if v:W[f,t]+=v*G[f,t]
        fs=list(set(ft));n_[np.ix_(fs,t)]+=1;cf[fs]+=1;tc[t]+=1;tot+=1
    if c:OLD.append((c_,c))
    if DREAM and k in(25,50,100,200,300,400,600):
        # сон: заново решает то, на что ответы уже получил, новых не берёт
        regate()
        for ps in range(4):
            rnd.shuffle(OLD)
            for (h2,u2,a2,P2),c2 in OLD:
                t2,A2,o2,F2,g2,_=think((h2,u2,a2,P2))
                if A2 and A2[g2]!=a2:
                    d=Counter(fid(x) for x in feats(h2,c2,P2));d.subtract(Counter(F2[g2]))
                    for f,v in d.items():
                        if v:W[f,t2]+=v*G[f,t2]
    WC.update(u)
    if k in(20,50,100,200,300,400,600):regate()
    if k in(25,50,100,200,400,600):
        r=0
        for x in ex:
            _,A,_,_,g,_=think(x);r+=bool(A) and A[g]==x[2]
        curve[k]=round(100*r/len(ex),1)
print(json.dumps([world,HOW,seed,curve],ensure_ascii=False))
