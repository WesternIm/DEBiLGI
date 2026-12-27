"""Лего из свойств текста. Один код на все языки. Задача: слово в настоящей фразе -> начальная форма и роль (часть речи).
Каждый кубик это адрес (правило -> исключение), который смотрит на своё. Кубик остаётся, только если помог на отложенных
строках учебника. На проверке ничего не подбирается.
  хвост   сам адрес слова с конца            амплитуда  сколько раз видел: тихое исключение не перекрикивает правило
  начало  адрес слова с начала               запись     как написано: большие буквы, цифры, знаки (виды знаков из Юникода)
  слева/справа, дальше слева/справа          соседи, через них спектр значений слова фильтруется
  место   где стоит во фразе"""
import sys,math,random,time,unicodedata
from collections import Counter,defaultdict
from functools import lru_cache
import glob
from tree import sents,norm,script,undo
U=__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/ud/';T0=time.time()
def tail(w,n=14): return tuple(('^'+w)[::-1][:n])
def shape(w):
    o=[]
    for c in w:
        k=unicodedata.category(c)
        if not o or o[-1]!=k:o.append(k)
    return tuple(o)
NB={'слева':-1,'справа':1,'дальше слева':-2,'дальше справа':2}
def view(name,W,i):
    if name=='хвост': return tail(norm(W[i]))
    if name=='начало': return tuple(norm(W[i])[:6])
    if name=='запись': return shape(W[i])
    if name=='место': return ('0' if i==0 else 'k' if i==len(W)-1 else '-',str(min(i,4)),str(min(len(W)-1-i,3)))
    j=i+NB[name];return tail(norm(W[j]),8) if 0<=j<len(W) else ('#',)
VIEWS=['хвост','начало','запись','место',*NB]
class Tree:
    def __init__(s): s.t=defaultdict(Counter);s.c={}
    def add(s,p,y):
        k=();s.t[k][y]+=1
        for x in p:k+=(x,);s.t[k][y]+=1
    def dist(s,p,m):
        """m=0: слушаем самый глубокий адрес. m>0: каждый уровень весит по числу случаев."""
        key=(p,m)
        if key in s.c: return s.c[key]
        k=();c=s.t[k];n=sum(c.values());d={y:v/n for y,v in c.items()}
        for x in p:
            k+=(x,);c=s.t.get(k)
            if not c: break
            n=sum(c.values())
            if m: 
                a=n/(n+m*len(c));b=1-a;d={y:v*b for y,v in d.items()}
                for y,v in c.items(): d[y]=d.get(y,0)+a*v/n
            else: d={y:v/n for y,v in c.items()}
        if len(d)>60: d=dict(Counter(d).most_common(60))
        s.c[key]=d;return d
def train(S):
    T={v:Tree() for v in VIEWS}
    for s in S:
        W=[w[0] for w in s]
        for i,(f,l,p) in enumerate(s):
            y=(script(norm(f),norm(l)),p)
            for v in VIEWS: T[v].add(view(v,W,i),y)
    return T
def prep(S):
    o=[]
    for n,s in enumerate(S):
        W=[w[0] for w in s]
        for i,(f,l,p) in enumerate(s):
            if p in('PUNCT','SYM','X'): continue
            o.append((norm(f),norm(l),p,{v:view(v,W,i) for v in VIEWS},n))
    return o
def guess(T,e,m,ws):
    d=T['хвост'].dist(e[3]['хвост'],m)
    if not ws: return max(d,key=d.get)
    pr=T['хвост'].dist((),0);ds=[(w,T[v].dist(e[3][v],m or 1)) for v,w in ws]
    best=None;bs=-1e9
    for y,p in d.items():
        s=math.log(p+1e-9);q=pr.get(y,1e-5)
        for w,x in ds: s+=w*math.log((x.get(y,0)+.05*q)/(1.05*q))
        if s>bs:bs=s;best=y
    return best
def right(T,E,m,ws):
    o=[]
    for e in E:
        y=guess(T,e,m,ws);o.append((undo(e[0],y[0])==e[1],y[1]==e[2]))
    return o
acc=lambda r:100*sum(a and b for a,b in r)/max(1,len(r))
def build(T,E):
    m,ws=0,[];best=acc(right(T,E,m,ws));log=[('хвост',best)]
    while True:
        o=[]
        if not m:
            for k in(.3,1): o.append((acc(right(T,E,k,ws)),'амплитуда',k,ws))
        for v in VIEWS[1:]:
            if v in [x for x,_ in ws]: continue
            for w in(.3,.8): o.append((acc(right(T,E,m,ws+[(v,w)])),v,m,ws+[(v,w)]))
        if not o: break
        b=max(o,key=lambda x:x[0])
        if b[0]<best+.1: break
        best,_,m,ws=b;log.append((b[1],best))
    return m,ws,log
def cap(S,n):
    o=[];k=0
    for s in S:
        o.append(s);k+=len(s)
        if k>=n: break
    return o
def load(j):
    g=lambda *p:list(sents(sorted(f for x in p for f in glob.glob(U+x))))
    if j=='ru': a,b=g('UD_Russian-SynTagRus/*train-a.conllu'),g('UD_Russian-Taiga/*-test.conllu')
    elif j=='ruru': a,b=g('UD_Russian-SynTagRus/*train-a.conllu'),g('UD_Russian-SynTagRus/*-test.conllu')
    elif j=='tr': a,b=g('UD_Turkish-BOUN/*train.conllu'),g('UD_Turkish-BOUN/*-test.conllu')
    elif j=='en': a,b=g('UD_English-EWT/*train.conllu'),g('UD_English-EWT/*-test.conllu')
    elif j=='zh': a,b=g('UD_Chinese-GSDSimp/*train.conllu'),g('UD_Chinese-GSDSimp/*-test.conllu')
    else:
        a=g('UD_Kazakh-KTB/*-test.conllu');k=int(j[2:]);b=a[k::5];a=[s for i,s in enumerate(a) if i%5!=k]
    random.Random(5).shuffle(a);random.Random(6).shuffle(b);return cap(a,90000),cap(b,8000)
if __name__=='__main__':
    j=sys.argv[1];A,B=load(j);k=max(20,len(A)//10)
    H=cap(A[:k],4000);m,ws,log=build(train(A[k:]),prep(H))
    T=train(A);E=prep(B);many=defaultdict(set)
    for s in A:
        for f,l,p in s: many[norm(f)].add((norm(l),p))
    G={'все':[1]*len(E),'незнакомые':[e[0] not in many for e in E],'многозначные':[len(many.get(e[0],()))>1 for e in E]}
    R=[('один адрес',right(T,E,0,[])),('с амплитудой',right(T,E,m or 1,[])),('всё Лего',right(T,E,m,ws))]
    print(f"{j}: слов в учёбе {sum(map(len,A))}, в проверке {len(E)}; амплитуда {m}; собрал: "+' -> '.join(f'{a} {b:.1f}' for a,b in log))
    for n,r in R: print(f"  {n:13}"+' | '.join(f"{g} {acc([x for x,y in zip(r,M) if y]):.1f} (n={sum(map(bool,M))})" for g,M in G.items())+f" | только нач. форма {100*sum(a for a,_ in r)/len(r):.1f}, только роль {100*sum(b for _,b in r)/len(r):.1f}")
    d=defaultdict(int)
    for e,x,y in zip(E,R[0][1],R[2][1]): d[e[4]]+=all(y)-all(x)
    v=list(d.values());r=random.Random(1);q=sorted(100*sum(r.choices(v,k=len(v)))/len(E) for _ in range(500));print(f"  прибавка Лего {100*sum(v)/len(E):+.1f}, разброс {q[12]:+.1f}..{q[487]:+.1f}")
    if j[:2]=='ru':
        import pymorphy3;M=pymorphy3.MorphAnalyzer();P=lru_cache(None)(lambda f:norm(M.parse(f)[0].normal_form))
        for g,mk in G.items(): print(f"  pymorphy3 нач. форма, {g}: {100*sum(P(e[0])==e[1] for e,z in zip(E,mk) if z)/max(1,sum(map(bool,mk))):.1f}; Лего {100*sum(a for (a,_),z in zip(R[2][1],mk) if z)/max(1,sum(map(bool,mk))):.1f}")
    print('  секунд',round(time.time()-T0))
