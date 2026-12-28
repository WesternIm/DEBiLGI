"""Свежая паутина: статья прочитана без вопросов, слова одной фразы связаны нитями (ближе и реже = крепче). По нитям луч идёт от слова вопроса к слову текста."""
import sys;sys.path.insert(0,'/tmp/s')
from lens4 import *
def articles(l):
    out={}
    for a,art in enumerate(json.load(open(f'/tmp/sq/{l}.json'))['data']):
        S=[]
        for p in art['paragraphs']:
            c=p['context'];e=[0]+[m.end() for m in re.finditer(r'[.!?]\s+(?=[^\W\d_a-zа-я]|\d)',c)]+[len(c)]
            S+=[W.findall(c[i:j]) for i,j in zip(e,e[1:]) if i<j]
        out[a]=S
    return out
class Fresh:
    def __init__(s,S,fake=None):
        s.id={};rep=defaultdict(list);s.name=[]
        def key(w):
            w=w.lower()
            if w in s.id:return s.id[w]
            for r in rep[w[:4]]:
                if near(w,s.name[r]):s.id[w]=r;return r
            s.id[w]=len(s.name);rep[w[:4]].append(len(s.name));s.name.append(w);return s.id[w]
        L=[[key(x) for x in t if U.match(x)] for t in S]
        if fake is not None:
            p=list(range(len(s.name)));random.Random(fake).shuffle(p);L=[[p[x] for x in t] for t in L]
        s.n=Counter(x for t in L for x in set(t));s.N=len(L);s.T=defaultdict(Counter)
        for t in L:
            for i,x in enumerate(t):
                for j in range(i+1,len(t)):
                    y=t[j]
                    if x!=y:v=1/math.log2(1+j-i);s.T[x][y]+=v;s.T[y][x]+=v
        for x in s.T:
            for y in s.T[x]:s.T[x][y]*=math.log(1+s.N/s.n[x])*math.log(1+s.N/s.n[y])
    def look(s,w):
        w=w.lower()
        if w in s.id:return s.id[w]
        return next((s.id[v] for v in s.id if v[:3]==w[:3] and near(v,w)),None)
bk=lambda r:0 if r==0 else 1 if r==1 else 2 if r<4 else 3 if r<8 else 4 if r<16 else 5
class F(Q):
    def __init__(s,web,cl,sim,arts,hop,fake):
        super().__init__(web,cl,sim);s.ar={a:Fresh(S,a if fake else None) for a,S in arts.items()};s.hop=hop;s.K={};s.cur=None
    def threads(s,q,S):
        k=(s.cur,' '.join(q),' '.join(S[0]))
        if k in s.K:return s.K[k]
        f=s.ar[s.cur];Z=[f.look(x) for x in q if U.match(x)];Z={z for z in Z if z is not None};c=Counter()
        for z in Z:
            for y,v in f.T[z].items():c[y]+=v
        if s.hop:                            # нить через один узел: вопрос — кто-то — слово
            top=[(y,v) for y,v in c.most_common(12) if y not in Z];m=sum(v for _,v in top) or 1;c2=Counter()
            for y,v in top:
                g=f.T[y];n=sum(g.values())
                for x,u in g.items():c2[x]+=v*u/n
        P=[(k_,n) for k_,t in enumerate(S) for n,w in enumerate(t) if U.match(w)];I={p:f.look(S[p[0]][p[1]]) for p in P}
        def rank(c):
            o={x:r for r,x in enumerate(sorted({i for i in I.values() if i is not None and i not in Z},key=lambda x:-c[x]))}
            return lambda i:bk(o[i]) if i in o else 9
        r1=rank(c);r2=rank(c2) if s.hop else None
        s.K[k]={p:[('нить',r1(i))]+([('нить через узел',r2(i))] if s.hop else [])+[('часто в статье',min(4,f.n[i]) if i is not None else 0)] for p,i in I.items()}
        return s.K[k]
    def rays(s,q,S):
        out=super().rays(q,S);t=s.threads(q,S);com=sorted((x.lower() for x in q if U.match(x)),key=lambda x:-s.df[x])[:1]
        for p,r in out.items():out[p]=r+[((x,)+f,1.) for f in t[p] for x in('*',*com)]
        return out
def go5(l,seed,web,cl,sim,hop,fake):
    D=loadp(l);r=random.Random(100+seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];r.shuffle(tr);L=F(web,cl,sim,articles(l),hop,fake)
    for ep in range(3):
        for d in tr:L.cur=d[0];L.one(*d[1:],True)
    L.rest_();A=[]
    for x in ts:L.cur=x[0];A.append(L.one(*x[1:],False))
    return 100*sum(a for a,_ in A)/len(ts),100*sum(b for _,b in A)/len(ts)
if __name__=='__main__':
    l,w,cl,sim,hop,fake=sys.argv[1].split(',');s=int(sys.argv[2])
    print(json.dumps([sys.argv[1],s]+[round(x,1) for x in go5(l,s,w,int(cl),int(sim),int(hop),int(fake))]),flush=True)
