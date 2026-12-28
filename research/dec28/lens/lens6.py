"""Гибка с фокусом: луч знает, через КАКОЕ слово вопроса он гнётся. «Сколько перехватов»: перехваты главные, остальное фон."""
import sys;sys.path.insert(0,'/tmp/s')
from lens5 import *
class G(F):
    def __init__(s,foc,*a):super().__init__(*a);s.foc=foc;s.J={}
    def threads(s,q,S):return super().threads(q,S) if s.hop else defaultdict(list)
    def rays(s,q,S):
        out=super().rays(q,S)
        if not s.foc:return out
        w=[x.lower() for x in q if U.match(x)];common=sorted(range(len(w)),key=lambda i:-s.df[w[i]])[:1];a=common[0] if common else 0
        big=.05*(s.N+1);cont=[x for x in w[a+1:]+w[:a] if s.df[x]<max(2,big) or len(x)>4];ask=w[a]
        for k in {k for k,_ in out}:
            low=[x.lower() for x in S[k]];hit=[]
            for o,x in enumerate(cont[:6]):
                for j,y in enumerate(low):
                    if near(x,y):hit.append((min(o,3),j))
            cut=[0]
            for y in low:cut.append(cut[-1]+(y in ',;:()—–-'))
            by=defaultdict(list)
            for o,j in hit:by[o].append(j)
            for n in range(len(low)):
                if (k,n) not in out:continue
                add=[]
                for o,js in by.items():
                    j=min(js,key=lambda j:abs(j-n))
                    if j==n:continue
                    d=n-j;d=d if abs(d)<4 else (1 if d>0 else -1)*(4 if abs(d)<7 else 5 if abs(d)<13 else 6);c=min(2,abs(cut[n]-cut[j]))
                    v=1.5 if o==0 else 1.
                    add+=[(('*','фокус',o,d,c),v),((ask,'фокус',o,d),v)]
                    # кто ближе: между словом и фокусом нет другого такого же по виду
                    sh=lambda x:'ц' if x.isdigit() else 'б' if x[:1].isupper() else 'м'
                    lo,hi=min(n,j),max(n,j);riv=any(sh(S[k][z])==sh(S[k][n]) and sh(S[k][n])!='м' for z in range(lo+1,hi))
                    if sh(S[k][n])!='м':add.append((('*','ближайший такой',min(o,1),sh(S[k][n]),riv),v))
                out[k,n]=out[k,n]+add
        return out
def go6(l,seed,foc,web,cl,sim,hop):
    D=loadp(l);r=random.Random(100+seed);arts=sorted({d[0] for d in D});r.shuffle(arts);te=set(arts[:len(arts)//4])
    tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];r.shuffle(tr);L=G(foc,web,cl,sim,articles(l) if hop else {},hop,0)
    for ep in range(3):
        for d in tr:L.cur=d[0];L.one(*d[1:],True)
    L.rest_();A=[]
    for x in ts:L.cur=x[0];A.append(L.one(*x[1:],False))
    return 100*sum(a for a,_ in A)/len(ts),100*sum(b for _,b in A)/len(ts)
if __name__=='__main__':
    l,foc,w,cl,sim,hop=sys.argv[1].split(',');s=int(sys.argv[2])
    print(json.dumps([sys.argv[1],s]+[round(x,1) for x in go6(l,s,int(foc),w,int(cl),int(sim),int(hop))]),flush=True)
