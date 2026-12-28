"""Одна жизнь без помощи. Команда -> сделал по-своему -> увидел, что было надо -> дальше. Каждая команда один раз, счёт идёт с первой.
Виды перемен не даны: из каждой увиденной перемены сам вынимает «выкройку» (какие места изменились и из каких кусков старого мира собраны) и примеряет её потом куда угодно.
Дано: глаза (места по порядку, что в них лежит, соседи, где трогали только что). Слова это номера."""
import sys,json,random,math,itertools,time
import numpy as np
MODE=sys.argv[6];SEEN={};STEP=0
from collections import Counter,defaultdict
FIRST,world,seed,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[5]);MEM=False;N1=int(sys.argv[4]);HIST=[];P=''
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
            for L in itertools.product(sorted(x for x in LET if STEP-SEEN.get(x,-999)<200),repeat=T[3]):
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
FI,TI,WC={},{},Counter();V=9000;FM=6000
kinds=[]
class Voice:
    """один опыт: чему равны слова, и насколько ему сейчас верить"""
    def __init__(s):s.W=np.zeros((FM,V),np.float32);s.n=np.zeros((FM,V),np.float32);s.cf=np.zeros(FM);s.tc=np.zeros(V);s.tot=0;s.G=np.ones((FM,V),np.float32);s.e=.1;s.age=0
    def z(s,F,t):
        L=len(FI);M=(s.W[:L][:,t]*s.G[:L][:,t]).sum(1);return np.array([M[np.minimum(f,L-1)].sum() for f in F])
    def gate(s):
        F,Tn=len(FI),len(TI);pw=(s.n[:F,:Tn]+s.cf[:F,None]/max(s.tot,1)*2)/(s.tc[:Tn]+2);pf=(s.cf[:F]/max(s.tot,1)+1e-6)[:,None];mi=np.where(pw>0,pw*np.log(np.maximum(pw,1e-9)/pf),0);k=np.array(kinds[:F]);M={q:np.maximum(mi[k==q].sum(0),0) for q in set(kinds)};top=np.maximum.reduce(list(M.values()))+1e-6
        for q in M:s.G[np.ix_(k==q,np.arange(Tn))]=(M[q]/top)**2
VO=[Voice()];FAST,SLOW=.1,.1;BORN=[]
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
def live(w,N):
    global P,k,LAST,HIST,STEP,FAST,SLOW
    P=f'/tmp/scone/scone/data/{w}/'
    data=load('train_sequences.json')+load('test_sequences.json');random.Random(seed).shuffle(data)
    LAST=None;res=[];k=0;found=[]
    for q in data:
        last=None;HIST=[]
        for h,u,a in q:
            if k>=N:break
            k+=1;t=toks(u);b=h[-1];o=options(b);A=list(o);PL=LAST;F=[[fid(x) for x in feats(h,o[x_],PL)] for x_ in A]
            STEP+=1
            if A:
                Z=[v.z(F,t) for v in VO];w_=np.exp(8*np.array([v.e for v in VO]));z=sum(x*q/(q.std()+1e-6) for x,q in zip(w_/w_.sum(),Z));g=int(z.argmax());mg=0
            ok=bool(A) and A[g]==a;res.append((ok,mg if A else 0,len(A),len(u),' '.join(u)))
            c=cut(b,a);last=None
            if c:
                if c[0] not in TM:found.append((k,c[0]))
                
                for y in TM:TM[y]*=.985
                TM[c[0]]+=1;LET.update(x for y in a+b for x in y);SEEN.update({x:STEP for y in a+b for x in y});ft=[fid(x) for x in feats(h,c,PL)]
                fs=list(set(ft))
                for i_,v in enumerate(VO):
                    gi=int(Z[i_].argmax()) if A else 0;good=bool(A) and A[gi]==a;v.e+=.05*(good-v.e);v.age+=1
                    if not good:
                        d=Counter(ft);d.subtract(Counter(F[gi])) if A else None
                        for f,x in d.items():
                            if x:v.W[f,t]+=x*v.G[f,t]
                    v.n[np.ix_(fs,t)]+=1;v.cf[fs]+=1;v.tc[t]+=1;v.tot+=1
                last=c
            FAST+=(ok-FAST)/12;SLOW+=(ok-SLOW)/150
            if 'свежий' in MODE and SLOW-FAST>.3 and VO[-1].age>100:
                # перестал понимать: завести свежий голос рядом, старый не выбрасывать
                VO.append(Voice());BORN.append(k)
                if len(VO)>3:VO.pop(int(np.argmin([v.e for v in VO[:-1]])))
            LAST=last;WC.update(u);HIST.append(c or (None,(),()))
            for v in VO:
                if v.age in(20,50,100,200,400,800) or v.age and v.age%800==0:v.gate()
        LAST=None
    return [r[0] for r in res]
if FIRST!='новичок':live(FIRST,N1)
r=live(world,N);e=[0,25,50,100,200,400,800,1500];print(json.dumps([FIRST+' '+MODE,world,seed,{f'{x+1}-{y}':round(100*sum(r[x:y])/(y-x),1) for x,y in zip(e,e[1:]) if len(r)>=y},BORN],ensure_ascii=False))
