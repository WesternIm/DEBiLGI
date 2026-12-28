"""Линза на целый абзац: строку ищет сам. Строка тоже ловит лучи: сколько редких слов вопроса она держит."""
import sys;sys.path.insert(0,'/tmp/s')
from lens import *
from lens2 import L2
def loadp(l):
    out=[]
    for a,art in enumerate(json.load(open(f'/tmp/sq/{l}.json'))['data']):
        for p in art['paragraphs']:
            c=p['context'];ends=[0]+[m.end() for m in re.finditer(r'[.!?]\s+(?=[^\W\d_a-zа-я]|\d)',c)]+[len(c)]
            S=[[(m.group(),i+m.start(),i+m.end()) for m in W.finditer(c[i:j])] for i,j in zip(ends,ends[1:]) if i<j];S=[s for s in S if s]
            for q in p['qas']:
                x=q['answers'][0];b=x['answer_start'];e=b+len(x['text'])
                ok={(k,n) for k,s in enumerate(S) for n,(t,u,v) in enumerate(s) if u<e and v>b and U.match(t)}
                if ok:out.append((a,W.findall(q['question']),[[t for t,_,_ in s] for s in S],ok))
    return out
def cover(q,S):
    q={x.lower() for x in q if U.match(x)};low=[{x.lower() for x in s if U.match(x)} for s in S];c=[0.]*len(S);top=0
    for x in q:
        hit=[k for k,s in enumerate(low) if any(near(x,y) for y in s)]
        if hit:
            v=math.log((len(S)+1)/len(hit));top+=v
            for k in hit:c[k]+=v
    return [x/top if top else 0 for x in c]
class P(L2):
    def __init__(s,mode,**k):super().__init__(ray=True,bend=1,block=0,focus=0,**k);s.mode=mode;s.C={}
    def rays(s,q,S):
        out={};c=s.C.get(id(S))
        if c is None or s.C.get((id(S),0))!=q:
            c=cover(q,S);s.C[id(S)]=c;s.C[id(S),0]=q
        m=max(c);best=c.index(m);order=sorted(range(len(S)),key=lambda k:-c[k])
        for k in range(len(S)) if s.mode!='сперва строка' else [best]:
            for n,r in enumerate(super().rays(q,S[k])):
                if r is None:continue
                if s.mode=='вместе':r=r+[(('строка','держит',min(5,int(6*c[k]))),2.),(('строка','место',min(3,order.index(k))),2.)]
                out[k,n]=r
        return out
    def one(s,q,S,ok,learn):
        R=s.rays(q,S);I=list(R);tot=dict(zip(I,s.score([R[i] for i in I])[0]))
        b=max(I,key=tot.get)
        if not learn:return b in ok,any(b[0]==k for k,_ in ok)
        s.t+=1;okk=[i for i in ok if i in R];rest=[i for i in I if i not in ok]
        if okk and rest:
            g=max(okk,key=tot.get);r=max(rest,key=tot.get);G,B=dict(R[g]),dict(R[r])
            for k,v in G.items():
                if k not in B:s.h[k][0]+=v
            for k,v in B.items():
                if k not in G:s.h[k][1]+=v
            if tot[g]<tot[r]+1:
                for k,v in R[g]:s.w[k]+=s.rate*v;s.sum[k]+=s.t*s.rate*v
                for k,v in R[r]:s.w[k]-=s.rate*v;s.sum[k]-=s.t*s.rate*v
        for x in {x.lower() for x in q}:s.df[x]+=1
        s.N+=1
def go(l,seed,mode):
    D=loadp(l);r=random.Random(100+seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];r.shuffle(tr);L=P(mode)
    for ep in range(3):
        for d in tr:L.one(*d[1:],True)
    L.rest_();A=[L.one(*x[1:],False) for x in ts];n=len(ts)
    cs=0;ch=0;chw=0
    for x in ts:
        c=cover(x[1],x[2]);cs+=any(k==c.index(max(c)) for k,_ in x[3]);ch+=1/len(x[2]);chw+=len(x[3])/sum(1 for s in x[2] for w in s if U.match(w))
    return [100*v/n for v in(sum(a for a,_ in A),sum(b for _,b in A),cs,ch,chw)]
if __name__=='__main__':
    l,s=sys.argv[1],int(sys.argv[2])
    for m in('всюду','сперва строка','вместе'):print(json.dumps([l,m,s]+[round(v,1) for v in go(l,s,m)],ensure_ascii=False),flush=True)
