"""Связка: линза даёт трёх кандидатов, чтец сверяет вопрос как формулу с дыркой x и выбирает, на слабом перевесе переспрашивает."""
import sys;sys.path.insert(0,'/tmp/s')
from lens6 import *
def train(tr,ep=3):
    L=G(1,'big',1,2,{},0,0)
    for _ in range(ep):
        for d in tr:L.cur=d[0];L.one(*d[1:],True)
    L.rest_();return L
def top(L,q,S,k=3):
    R=L.rays(q,S);I=list(R);t=dict(zip(I,L.score([R[i] for i in I])[0]));out=[]
    for i in sorted(I,key=lambda i:-t[i]):
        if all(S[i[0]][i[1]].lower()!=S[j[0]][j[1]].lower() for j,_ in out):out.append((i,t[i]))
        if len(out)==k:break
    return out
sh=lambda x:'ц' if x.isdigit() else 'б' if x[:1].isupper() else 'м'
def read(L,q,S,C):                       # чтец: чем кандидаты отличаются ДРУГ ОТ ДРУГА относительно слов вопроса
    w=[x.lower() for x in q if U.match(x)];a=min(range(len(w)),key=lambda i:-L.df[w[i]]);ask=w[a];cont=[x for x in w[a+1:]+w[:a] if L.df[x]<.05*(L.N+1) or len(x)>4][:7]
    F=[[(('свет',r),1.),(('свет',r,ask),1.),(('вид',sh(S[c[0]][c[1]]),ask),1.)] for r,(c,_) in enumerate(C)]
    gap=C[0][1]-C[-1][1] or 1
    for f,(c,t) in zip(F,C):f.append((('перевес',),(t-C[-1][1])/max(1,gap)))
    for o,x in enumerate(cont):
        ds=[]
        for c,_ in C:
            low=[y.lower() for y in S[c[0]]];J=[j for j,y in enumerate(low) if j!=c[1] and near(x,y)]
            if not J:ds.append(None);continue
            j=min(J,key=lambda j:abs(j-c[1]));lo,hi=sorted((j,c[1]));ds.append((abs(j-c[1])+4*sum(y in ',;:()—–-' for y in low[lo:hi]),j<c[1]))
        have=[d[0] for d in ds if d]
        for f,d in zip(F,ds):
            k='первое' if o==0 else 'второе' if o==1 else 'прочие'
            if d is None:f.append((('нет рядом',k),1.));continue
            f+= [(('ближе всех' if d[0]==min(have) else 'дальше',k),1.),(('ближе всех' if d[0]==min(have) else 'дальше',k,ask),1.)]
            if d[0]<=1:f+=[(('вплотную',k,d[1]),1.),(('вплотную',k,d[1],ask),1.)]
    return F
def main(seed):
    D=loadp('ru');r=random.Random(100+seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];A=[a for a in arts if a not in te];h=set(A[::2]);X=[]
    for A_,B_ in(([d for d in tr if d[0] in h],[d for d in tr if d[0] not in h]),([d for d in tr if d[0] not in h],[d for d in tr if d[0] in h])):
        r.shuffle(A_);L=train(A_)
        for d in B_:C=top(L,d[1],d[2]);X.append((read(L,d[1],d[2],C),[c in d[3] for c,_ in C]))
    w=defaultdict(float);s=defaultdict(float);t=0
    for _ in range(8):
        r.shuffle(X)
        for F_,ok in X:
            t+=1
            if not any(ok) or all(ok):continue
            z=[sum(w[k]*v for k,v in f) for f in F_];g=max((i for i in range(len(z)) if ok[i]),key=lambda i:z[i]);b=max((i for i in range(len(z)) if not ok[i]),key=lambda i:z[i])
            if z[g]<z[b]+1:
                for k,v in F_[g]:w[k]+=.1*v;s[k]+=t*.1*v
                for k,v in F_[b]:w[k]-=.1*v;s[k]-=t*.1*v
    w={k:v-s[k]/t for k,v in w.items()};r.shuffle(tr);L=train(tr);out=[]
    for d in ts:
        C=top(L,d[1],d[2]);z=[sum(w.get(k,0)*v for k,v in f) for f in read(L,d[1],d[2],C)];o=sorted(range(len(C)),key=lambda i:-z[i]);ok=[c in d[3] for c,_ in C]
        out.append(dict(q=' '.join(d[1]),line=' '.join(d[2][C[0][0][0]]),pline=' '.join(d[2][C[o[0]][0][0]]),cand=[d[2][c[0]][c[1]] for c,_ in C],lens=ok[0],pick=ok[o[0]],top2=ok[o[0]] or ok[o[1]],any=any(ok),m=z[o[0]]-z[o[1]],lm=C[0][1]-C[1][1],got=d[2][C[o[0]][0][0]][C[o[0]][0][1]],want=' '.join(d[2][k][n] for k,n in sorted(d[3])),para=' '.join(' '.join(x) for x in d[2]),okline=any(k==C[0][0][0] for k,_ in d[3])))
    json.dump(out,open(f'/tmp/s/duo-{seed}.json','w'),ensure_ascii=False);n=len(out)
    print(seed,n,'линза',round(100*sum(x['lens'] for x in out)/n,1),'чтец',round(100*sum(x['pick'] for x in out)/n,1),'в тройке',round(100*sum(x['any'] for x in out)/n,1),flush=True)
main(int(sys.argv[1]))
