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
data=load('train_sequences.json')+load('test_sequences.json');random.Random(seed).shuffle(data)
LAST=None;res=[];k=0;t0=time.time();found=[]
for q in data:
    last=None;HIST=[]
    for h,u,a in q:
        if k>=N:break
        k+=1;t=toks(u);b=h[-1];o=options(b);A=list(o);PL=LAST;F=[[fid(x) for x in feats(h,o[x_],PL)] for x_ in A]
        if A:
            M=(W[:len(FI)][:,t]*G[:len(FI)][:,t]).sum(1) if len(FI)<=FM else 0;z=np.array([M[np.minimum(f,len(M)-1)].sum() for f in F]);g=int(z.argmax());s=np.sort(z);mg=(s[-1]-s[-2])/(abs(s[-1])+1e-6) if len(s)>1 and s[-1]>0 else 0
        ok=bool(A) and A[g]==a;res.append((ok,mg if A else 0,len(A),len(u),' '.join(u)))
        c=cut(b,a);last=None
        if c:
            if c[0] not in TM:found.append((k,c[0]))
            TM[c[0]]+=1;LET.update(x for y in a+b for x in y);ft=[fid(x) for x in feats(h,c,PL)]
            if not ok:
                d=Counter(ft);d.subtract(Counter(F[g])) if A else None
                for f,v in d.items():
                    if v:W[f,t]+=v*G[f,t]
            fs=list(set(ft));n_[np.ix_(fs,t)]+=1;cf[fs]+=1;tc[t]+=1;tot+=1;last=c
        LAST=last;WC.update(u);HIST.append(c or (None,(),()))
        if k in(20,50,100,200,400,800) or k%800==0:regate()
    LAST=None
m=lambda v:100*sum(v)/max(1,len(v));e=[0,50,100,200,500,1000,2000,4000,8000]
print(json.dumps([world,seed,{f'{x+1}-{y}':round(m([r[0] for r in res[x:y]]),1) for x,y in zip(e,e[1:]) if len(res)>=y}],ensure_ascii=False))
z=res[-1500:];z=sorted(z,key=lambda r:-r[1])
print('  сомнения: самые уверенные 50%',f'{m([r[0] for r in z[:750]]):.0f}%, остальные {m([r[0] for r in z[750:]]):.0f}% | вариантов в среднем {sum(r[2] for r in z)/len(z):.0f} | сам нашёл выкроек {len(TM)}, секунд {time.time()-t0:.0f}')
if seed==1:
    for T,n in TM.most_common(7):print('   выкройка',n,T,'впервые на',next(x for x,y in found if y==T))

z=res[len(res)//2:]
print('ДЛИНА '+json.dumps({n:[sum(1 for r in z if lo<=r[3]<=hi),sum(r[0] for r in z if lo<=r[3]<=hi)] for n,lo,hi in(('1-2',1,2),('3-4',3,4),('5-7',5,7),('8+',8,99))}))
W2=Counter(r[4] for r in z if r[3]<=4);print('ФРАЗЫ '+json.dumps({p:[n,sum(r[0] for r in z if r[4]==p)] for p,n in W2.most_common(25)},ensure_ascii=False))
