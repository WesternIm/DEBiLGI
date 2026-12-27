"""Короткая реплика как стрелка, настоящие чаты Telegram. Без словаря и списков: слова, их начала, знаки, длина; связи учатся на одних разговорах, проверка на других.
prev: на что это ответ (1 настоящее + 4 чужих). where: какая из 3 прошлых реплик того же разговора (шанс 33).
next: что скажут дальше (1 из 5): зная только реплику R, только то, что до неё P, обе RP."""
import json,re,sys,random,collections as C
import numpy as np
task,seed=sys.argv[1],int(sys.argv[2]);rnd=random.Random(seed);H=1<<22
D=[];seen=set()
for l in open(__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/tg/d.jsonl'):
    t=json.loads(l)['turns']
    k=tuple(x.lower().strip() for x in t[:2])
    if k in seen or any(x in seen for x in k if len(x)>40):continue
    seen.add(k);seen.update(x for x in k if len(x)>40);D.append(t)
random.Random(0).shuffle(D);te,tr=D[:3500],D[3500:]
def f(s):
    w=re.findall(r'\w+|[^\w\s]+',s.lower())
    n=sum(x[0].isalnum() for x in w)
    o=set(w[:14])|{x[:4]+'~' for x in w[:14] if len(x)>4}|{'<'+w[0],w[-1]+'>'} if w else set()
    o.add('#%d'%min(n,8) if n<8 else '#много')
    return np.array(sorted(hash(x)&0x7fffffff for x in o),dtype=np.int64),n
def cross(a,b,salt):return ((a[:,None]*1000003+b[None,:]*7919+salt*104729)%H).ravel()
def items(S):
    o=[]
    for t in S:
        F=[f(x) for x in t]
        for i in range(1,len(t)):
            if task=='prev':o.append((F[i][1],[(F[i][0],1)],F[i-1][0],None,t[i],t[i-1]))
            elif task=='where' and i>=3:o.append((F[i][1],[(F[i][0],1)],F[i-1][0],[F[i-2][0],F[i-3][0]],t[i],t[i-1]))
            elif task[:4]=='next' and i+1<len(t):
                q=[]
                if 'R' in task:q.append((F[i][0],1))
                if 'P' in task:q.append((F[i-1][0],2))
                o.append((F[i][1],q,F[i+1][0],None,t[i],t[i-1]))
    return o
A,B=items(tr),items(te);W=np.zeros(H);G=np.full(H,1e-2)
def cand(x,pool):return [x[2]]+(x[3] or [rnd.choice(pool)[2] for _ in range(4)])
def feats(x,c):
    r=np.concatenate([cross(a,c,s) for a,s in x[1]]+[(c*31+17)%H]) ;return r
def sc(x,cs):
    I=[feats(x,c) for c in cs];return I,np.array([W[i].sum()/len(i)**.5 for i in I])
for ep in range(2):
    rnd.shuffle(A)
    for x in A:
        I,s=sc(x,cand(x,A));p=np.exp(s-s.max());p/=p.sum()
        for j,i in enumerate(I):
            g=((j==0)-p[j])/len(i)**.5
            if abs(g)>1e-5:np.add.at(G,i,g*g);W[i]+=.1*g/np.sqrt(G[i])
R=C.defaultdict(list);sh=C.defaultdict(list)
for x in B:
    I,s=sc(x,cand(x,B));ok=s[0]>s[1:].max();n=x[0]
    R['1-2' if n<3 else '3-4' if n<5 else '5-7' if n<8 else '8+'].append(ok)
    if n<=2:sh[re.sub(r'[^\w ]','',x[4].lower()).strip()].append(ok)
print(json.dumps([task,seed,{k:[len(v),int(sum(v))] for k,v in R.items()},{k:[len(v),int(sum(v))] for k,v in sorted(sh.items(),key=lambda z:-len(z[1]))[:14]}],ensure_ascii=False))
