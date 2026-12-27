"""Кто что сделал, с голого текста. Разметка только судит.
Деятель: хвост слова ходит вместе с хвостом действия. Предмет: хвост слова зависит от корня действия. Ничего про падежи и роды не сказано.
Связи: какие слова во фразе держатся друг за друга; сравнение с «каждое слово держится за соседа»."""
import sys,glob,random,time,math
import numpy as np
from collections import Counter,defaultdict
from tree import norm
U=__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/ud/';T0=time.time();j=sys.argv[1]
P={'ru':'UD_Russian-*/*','en':'UD_English-EWT/*','tr':'UD_Turkish-*/*','zh':'UD_Chinese-GSDSimp/*'}[j]
def read(p):
    o=[]
    for f in sorted(glob.glob(U+p)):
        s=[]
        for l in open(f,encoding='utf8'):
            if l=='\n':
                if s:o.append(s)
                s=[]
            elif l[0]!='#':
                c=l.split('\t')
                if c[0].isdigit(): s.append((norm(c[1]),c[3],int(c[6]),c[7].split(':')[0]))
    return o
A=read(P+'train*.conllu');B=read(P+'test.conllu');key=lambda s:' '.join(w[0] for w in s);sn={key(s) for s in A};B=[s for s in B if key(s) not in sn]
C=Counter(w[0] for s in A for w in s);big={w for w,_ in C.most_common(300)}
TL=1 if j=='zh' else 2
tl=lambda w:'='+w if w in big else '-'+w[-TL:]
# семьи по одному адресу: общее начало + пара хвостов, которая есть у многих
al=[w for w in C if w.isalpha()];st=defaultdict(list);cuts=lambda w:range(max(min(3,len(w)),len(w)-4),len(w)+1)
for w in al:
    for k in cuts(w): st[w[:k]].append(w)
def prs(w):
    for k in cuts(w):
        for b in st.get(w[:k],())[:60]:
            x,y=w[k:],b[k:]
            if b!=w and not(x and y and x[0]==y[0]): yield b,(x,y),k
sup=Counter(p for w in al for _,p,_ in prs(w));KK=20 if len(C)>60000 else 8;h={}
for w in sorted(al,key=lambda w:(-C[w],w)):
    b=max(((math.log(sup[p])+.5*k,b) for b,p,k in prs(w) if b in h and sup[p]>=KK),default=None);h[w]=h[b[1]] if b else w
fm={}
def root(w):
    if w in h: return h[w]
    if w not in fm:
        b=max(((math.log(sup[p])+.5*k,b) for b,p,k in prs(w) if b in h and sup[p]>=KK),default=None);fm[w]=h[b[1]] if b else w
    return fm[w]
tc=Counter();[tc.update({tl(w):n}) for w,n in C.items()];TI={t:i+1 for i,(t,n) in enumerate(tc.most_common(1400))};NT=len(TI)+1
RI={}
def ids(S):
    t,r,s=[],[],[]
    for n,x in enumerate(S):
        for w in x: t.append(TI.get(tl(w[0]),0));r.append(RI.setdefault(root(w[0]),len(RI)));s.append(n)
    return np.array(t),np.array(r,dtype=np.int64),np.array(s)
t,r,s=ids(A);H=1<<24;bk=np.array([0,0,1,2,2,3,3,3,3]);BN=4
hh=lambda a,b:((a*1000003+b*7919)*2654435761>>7)%H
print(j,'слов',len(t),'корней',len(RI),f'{time.time()-T0:.0f}с',flush=True)
def count(pairs):
    TT=np.zeros((BN,NT,NT),np.float32);TR=np.zeros(H,np.float32);RR=np.zeros(H,np.float32);n=0;ta=np.zeros(NT);ra=np.zeros(len(RI)+1)
    for d,a,b,w in pairs:
        np.add.at(TT[bk[d]],(t[a],t[b]),w)
        TR+=np.bincount(hh(t[a],r[b]),minlength=H)*w;TR+=np.bincount(hh(t[b],r[a]),minlength=H)*w
        lo,hi=np.minimum(r[a],r[b]),np.maximum(r[a],r[b]);RR+=np.bincount(hh(lo,hi),minlength=H)*w
        ta+=(np.bincount(t[a],minlength=NT)+np.bincount(t[b],minlength=NT))*w;ra+=(np.bincount(r[a],minlength=len(ra))+np.bincount(r[b],minlength=len(ra)))*w;n+=len(a)*w
    return TT,TR,RR,n,ta/ta.sum(),ra/ra.sum(),TT.sum(2)/TT.sum((1,2),keepdims=False)[:,None],TT.sum(1)/TT.sum((1,2))[:,None],TT.sum((1,2))
def allp():
    for d in range(1,9):
        a=np.arange(len(t)-d);a=a[s[a]==s[a+d]];yield d,a,a+d,1/d
M=count(allp());TT,TR,RR,n,ta,ra,L,Rr,bn=M
lg=lambda c,e,k:np.log((c+k)/(e+k))
und=TT.sum(0);und=und+und.T;ut=und.sum(1)/und.sum()
def tt(a,b): return float(lg(und[a,b],und.sum()*ut[a]*ut[b],5))          # хвост с хвостом
def tr(a,b): return float(lg(TR[hh(np.int64(a),np.int64(b))],2*n*ta[a]*ra[min(b,len(ra)-1)],3))   # хвост с корнем
def order(a,b,ab): 
    x,y=(a,b) if ab else (b,a);c=TT[:,x,y].sum();e=(bn@(L[:,x]*Rr[:,y]));return float(lg(c,e,5))
cl=[]
for x in B:
    for i,w in enumerate(x):
        if w[1]!='VERB': continue
        S=[k for k,z in enumerate(x) if z[2]==i+1 and z[3]=='nsubj' and z[1] in('NOUN','PROPN')];O=[k for k,z in enumerate(x) if z[2]==i+1 and z[3]=='obj' and z[1] in('NOUN','PROPN')]
        if len(S)==len(O)==1: cl.append((x,i,S[0],O[0]))
def f(x): return TI.get(tl(x),0),RI.get(root(x),len(ra)-1)
rows=[]
for x,v,a,b in cl:
    tv,rv=f(x[v][0]);z={}
    for q in (a,b):
        tq,rq=f(x[q][0]);z[q]=(tt(tq,tv),tr(tq,rv),order(tq,tv,q<v))
    rows.append((x,v,a,b,z))
pc=lambda g,R:100*sum(g(*q) for q in R)/max(1,len(R))
D={'первый во фразе':lambda x,v,a,b,z:a<b,'хвост с хвостом':lambda x,v,a,b,z:z[a][0]>z[b][0],'хвост с хвостом минус хвост с корнем':lambda x,v,a,b,z:z[a][0]-z[a][1]>z[b][0]-z[b][1],'то же, с учётом стороны':lambda x,v,a,b,z:z[a][2]-z[a][1]>z[b][2]-z[b][1]}
inv=[q for q in rows if q[2]>q[3]];pr=[q for q in rows if q[2]<q[3]]
print(f'кто сделал, из двух: фраз {len(rows)}, из них наоборот {len(inv)}')
for k,g in D.items(): print(f'  {k}: все {pc(g,rows):.0f}%, обычный порядок {pc(g,pr):.0f}%, наоборот {pc(g,inv):.0f}%')
al2=0;rnd=0
for x,v,a,b,z in rows:
    tv,rv=f(x[v][0]);c=[k for k in range(len(x)) if k!=v and any(q.isalpha() for q in x[k][0])]
    sc=lambda k:tt(f(x[k][0])[0],tv)-tr(f(x[k][0])[0],rv)-.3*math.log(abs(k-v));al2+=max(c,key=sc)==a;rnd+=1/len(c)
print(f'  из всех слов фразы: {100*al2/len(rows):.0f}%, наугад {100*rnd/len(rows):.0f}%')
# привычный порядок выводит сам из своих же догадок, ответов не видит
R_=random.Random(2);R_.shuffle(rows)
def selford(half,other):
    mg=lambda q:(q[4][q[2]][0]-q[4][q[2]][1])-(q[4][q[3]][0]-q[4][q[3]][1]);fs=lambda q:1 if q[2]<q[3] else -1
    o=0
    for _ in range(12):
        p=(sum((mg(q)*fs(q)+o)>0 for q in half)+1)/(len(half)+2);o=math.log(p/(1-p))
    return [(mg(q)+o*fs(q)>0,q) for q in other],p
k=len(rows)//2;x1,p1=selford(rows[:k],rows[k:]);x2,p2=selford(rows[k:],rows[:k]);x=x1+x2;g=lambda t:100*sum(a for a,_ in t)/max(1,len(t))
print(f'  хвосты + порядок, который вывел сам: все {g(x):.0f}%, обычный {g([y for y in x if y[1][2]<y[1][3]]):.0f}%, наоборот {g([y for y in x if y[1][2]>y[1][3]]):.0f}% (решил, что деятель первый в {100*p1:.0f}% и {100*p2:.0f}%)')
b=[q for q in x if not q[0]];R_.shuffle(b)
for ok,(X_,v,a,b_,z) in b[:8]: print('   промах:',' '.join(w[0] for w in X_)[:150],'| действие',X_[v][0],'| надо',X_[a][0],'сказал',X_[b_][0])
if len(sys.argv)>2: sys.exit()
def score(ti,ri,M):
    TT,TR,RR,n,ta,ra,L,Rr,bn=M;m=len(ti);S=np.full((m,m),-9.)
    a,b=np.triu_indices(m,1);d=b-a;k=d<=8;a,b,d=a[k],b[k],d[k];q=bk[d];lo,hi=np.minimum(ri[a],ri[b]),np.maximum(ri[a],ri[b]);rr=np.minimum(ri,len(ra)-1)
    v=lg(TT[q,ti[a],ti[b]],bn[q]*L[q,ti[a]]*Rr[q,ti[b]],5)+lg(RR[hh(lo,hi)],2*n*ra[rr[a]]*ra[rr[b]],3)+.5*(lg(TR[hh(ti[a],ri[b])],2*n*ta[ti[a]]*ra[rr[b]],3)+lg(TR[hh(ti[b],ri[a])],2*n*ta[ti[b]]*ra[rr[a]],3))-np.log(d)
    S[a,b]=v;S[b,a]=v;return S
def mst(S):
    m=len(S);best=S[0].copy();fr=np.zeros(m,int);inn=np.zeros(m,bool);inn[0]=1;o=[]
    for _ in range(m-1):
        best[inn]=-99;k=int(best.argmax());o.append((min(k,fr[k]),max(k,fr[k])));inn[k]=1;u=S[k]>best;fr[u]=k;best=np.where(u,S[k],best)
    return o
def words_of(x): return [k for k,w in enumerate(x) if any(c.isalnum() for c in w[0])]
def judge(M):
    g=ok=ad=0
    for x in B[:2500]:
        c=words_of(x)
        if not 3<=len(c)<=40: continue
        ps={k:i for i,k in enumerate(c)};G={tuple(sorted((ps[k],ps[x[k][2]-1]))) for k in c if x[k][2] and x[k][2]-1 in ps}
        ti,ri,_=ids([[x[k] for k in c]]);E=set(mst(score(ti,ri,M)));g+=len(G);ok+=len(G&E);ad+=sum(b-a==1 for a,b in G)
    return f'{100*ok/g:.0f}%, сосед с соседом {100*ad/g:.0f}%'
print('связи во фразе, первый взгляд:',judge(M),f'{time.time()-T0:.0f}с',flush=True)
# перечитал: считает только те связи, которые сам нашёл
off=np.r_[np.flatnonzero(np.r_[True,s[1:]!=s[:-1]]),len(s)];isw=np.array([any(c.isalnum() for c in w[0]) for x in A for w in x])
N=min(len(A),25000)
for it in range(2):
    ed=defaultdict(lambda:([],[]))
    for q in range(N):
        c=np.arange(off[q],off[q+1]);c=c[isw[c]]
        if 3<=len(c)<=30:
            for a,b in mst(score(t[c],r[c],M)): d=min(8,b-a);ed[d][0].append(c[a]);ed[d][1].append(c[b])
    M=count((d,np.array(a),np.array(b),1.) for d,(a,b) in ed.items());print(f'  перечитал {it+1}:',judge(M),f'{time.time()-T0:.0f}с',flush=True)
