"""Линза: вопрос светит лучами на слова предложения. Один код на все языки, без словарей, падежей и нейросетей.
Луч = (слово вопроса | вид луча | что видно на слове). Сила луча растёт от подсказок, где он попал, и гаснет от промахов."""
import json,re,sys,math,random
from collections import Counter,defaultdict
W=re.compile(r"[^\W\d_]+|\d+|[^\w\s]");U=re.compile(r'\w')
def load(l):
    out=[]
    for a,art in enumerate(json.load(open(f'/tmp/sq/{l}.json'))['data']):
        for p in art['paragraphs']:
            c=p['context'];ends=[0]+[m.end() for m in re.finditer(r'[.!?]\s+(?=[^\W\d_a-zа-я]|\d)',c)]+[len(c)]
            for q in p['qas']:
                x=q['answers'][0];s=x['answer_start'];e=s+len(x['text'])
                for i,j in zip(ends,ends[1:]):
                    if i<=s and e<=j:
                        T=[(m.group(),i+m.start(),i+m.end()) for m in W.finditer(c[i:j])]
                        ok={n for n,(t,b,d) in enumerate(T) if b<e and d>s and U.match(t)}
                        if ok and len(T)<=80:out.append((a,W.findall(q['question']),[t for t,_,_ in T],ok))
    return out
def near(a,b):                      # то же слово в другой форме: общее начало
    a,b=a.lower(),b.lower();n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return a==b or n>=4 and n>=.6*max(len(a),len(b))
class Lens:
    def __init__(s,bend=True,block=True,focus=True,rate=.12):
        s.w=defaultdict(float);s.k=defaultdict(lambda:1.);s.bend,s.block,s.focus,s.rate=bend,block,focus,rate;s.df=Counter();s.N=0
    def rays(s,q,t):
        q=[x.lower() for x in q if U.match(x)];low=[x.lower() for x in t]
        anchor=[(i,max((math.log((s.N+2)/(s.df[x]+1)) for x in q if near(x,low[i])),default=0)) for i in range(len(t))]
        A=[(i,v) for i,v in anchor if v>0]
        ask=sorted(q,key=lambda x:-s.df[x])[:6]         # чаще всего встречающиеся слова вопросов и есть «спрашивающие»
        out=[]
        for i,x in enumerate(t):
            if not U.match(x):out.append(None);continue
            y=low[i];R=[]
            see=[('конец',y[-2:]),('перед',low[i-1] if i else '^'),('после',low[i+1] if i+1<len(t) else '$'),
                 ('вид','ц' if x.isdigit() else 'Б' if x[0].isupper() and i else 'м'),('длина',min(len(x),8)//2)]
            for a in ask:
                R+=[((a,)+f,1.) for f in see]
            R+=[(('*',)+f,1.) for f in see]
            R.append((('*','сам','повтор' if any(near(z,y) for z in q) else 'новое'),1.))
            if s.bend and A:                            # луч гнётся через знакомое слово
                top=sum(v for _,v in A)
                for j,v in A:
                    if j==i:continue
                    d=i-j;c=sum(1 for z in low[min(i,j):max(i,j)] if z in',;:()—–-')
                    b=(1 if d>0 else -1)*min(6,1+int(math.log2(abs(d))))
                    for a in(ask[:2]+['*']):R.append(((a,'через',b,min(c,2)),v/top))
            out.append(R)
        return out
    def score(s,R):
        base=[None if r is None else Counter() for r in R]
        for c,r in zip(base,R):
            if r:
                for key,v in r:c[(key[0] if s.block else '',key[1])]+=s.w[key]*v
        tot=[None if c is None else sum(s.k[g]*v for g,v in c.items()) for c in base]
        if s.focus:                                     # второй взгляд: лучи, которые спорят с большинством, гаснут на этот вопрос
            for _ in range(2):
                b=max((i for i in range(len(R)) if tot[i] is not None),key=lambda i:tot[i]);m=Counter()
                for c in base:
                    if c is not None:
                        for g,v in c.items():m[g]=max(m[g],v)
                g0={g:(1. if base[b][g]>=m[g]-1e-9 else .5) for g in m}
                tot=[None if c is None else sum(g0[g]*s.k[g]*v for g,v in c.items()) for c in base]
        return tot,base
    def step(s,q,t,ok,learn=True):
        R=s.rays(q,t);tot,base=s.score(R);I=[i for i in range(len(t)) if tot[i] is not None]
        b=max(I,key=lambda i:tot[i]);g=max(ok,key=lambda i:tot[i]);rest=[i for i in I if i not in ok]
        if learn:
            if rest:
                r=max(rest,key=lambda i:tot[i])
                if tot[g]<tot[r]+1:
                    for key,v in R[g]:s.w[key]+=s.rate*v
                    for key,v in R[r]:s.w[key]-=s.rate*v
                    if s.block:
                        for k in set(base[g])|set(base[r]):
                            d=base[g][k]-base[r][k]
                            if abs(d)>1e-9:s.k[k]=min(3,max(.05,s.k[k]*(1.02 if d>0 else .97)))
            for x in {x.lower() for x in q}:s.df[x]+=1
            s.N+=1
        return b in ok
def run(l,seed,**k):
    D=load(l);r=random.Random(seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];L=Lens(**k);res=[]
    for ep in range(3):
        r.shuffle(tr)
        for n,d in enumerate(tr):
            if ep==0 and n in(50,200):res.append(sum(L.step(*x[1:],learn=False) for x in ts)/len(ts))
            L.step(*d[1:])
    res.append(sum(L.step(*x[1:],learn=False) for x in ts)/len(ts))
    ch=sum(len(x[3])/sum(1 for w in x[2] if U.match(w)) for x in ts)/len(ts)
    return res,ch,len(ts),L,ts
if __name__=='__main__':
    l=sys.argv[1]
    for name,k in(('прямые лучи',dict(bend=0,block=0,focus=0)),('+гнутся',dict(bend=1,block=0,focus=0)),('+гнутся+гаснут от промахов',dict(bend=1,block=1,focus=0)),('+спорщики гаснут на вопросе',dict(bend=1,block=1,focus=1))):
        X=[run(l,s,**k)[:3] for s in range(4)];m=lambda i:100*sum(x[0][i] for x in X)/4
        print(l,name,'50/200/всё×3: %.0f %.0f %.1f'%(m(0),m(1),m(2)),'наугад %.0f'%(100*sum(x[1] for x in X)/4),'экзамен',X[0][2],flush=True)
