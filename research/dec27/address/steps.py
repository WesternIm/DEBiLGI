"""Хвосты по одному. Где кончается шаг, никто не подсказывает: шаг выводится из самих слов.
once: всё за раз; own: через другую форму того же слова; tail-k: часть хвоста сама встречалась как хвост у k разных слов.
Способ выбирается по отложенным словам учебника, не по проверке."""
import sys,time,random
from tree import *
U=__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/ud/';job=sys.argv[1];T0=time.time()
def load(j):
    g=lambda *p:words(sents(sorted(f for x in p for f in glob.glob(U+x))))
    if j=='ru': return g('UD_Russian-SynTagRus/*train-a.conllu'),g('UD_Russian-Taiga/*-test.conllu','UD_Russian-Taiga/*-dev.conllu')
    if j=='tr': return g('UD_Turkish-BOUN/*train.conllu'),g('UD_Turkish-IMST/*-test.conllu','UD_Turkish-IMST/*-dev.conllu')
    if j=='en': return g('UD_English-EWT/*train.conllu'),g('UD_English-EWT/*-test.conllu')
    a=list(sents([U+'UD_Kazakh-KTB/kk_ktb-ud-test.conllu']));k=len(a)*4//5;return words(a[:k]),words(a[k:])
def pre(a,b):
    n=0
    while n<min(len(a),len(b)) and a[n]==b[n]:n+=1
    return n
def examples(pairs,mode):
    ex=[];par=defaultdict(set);use=defaultdict(set)
    for f,l in pairs:
        par[l].add(f);n=pre(f,l)
        if f[n:]: use[f[n:]].add(l)
    many=0
    for l,fs in par.items():
        node=fs|{l};todo=set(fs)|({l} if mode!='once' else set());done=set()
        while todo:
            f=todo.pop()
            if f in done: continue
            done.add(f);to=l
            if f!=l and mode!='once':
                n=pre(f,l);T=f[n:]
                if mode=='own':
                    c=[g for g in node if g!=l and len(g)<len(f) and f.startswith(g) and len(g)>n]
                    if c: to=max(c,key=len)
                else:
                    k=int(mode[5:])
                    for i in range(len(T)-1,0,-1):
                        if len(use.get(T[:i],()))>=k and len(use.get(T[i:],()))>=k: to=f[:n+i];break
                if to!=l: many+=1;todo.add(to)
            ex.append(('^'+f,len(f)+1,script(f,to)))
    return ex,many
def fit(pairs,mode):
    ex,many=examples(pairs,mode);t,o,need,kept=learn(ex,cap=12000)
    def g(f):
        for _ in range(1 if mode=='once' else 8):
            s=ask(t,('^'+f,len(f)+1),o,need);h=undo(f,s)
            if h==f or len(h)<1: break
            f=h
        return f
    return g,many,kept
tr,te=load(job);P=[(f,l) for f,v in tr.items() for l in v]
L=sorted({l for _,l in P});random.Random(3).shuffle(L);H=set(L[:len(L)//5])
A=[p for p in P if p[1] not in H];B=[(f,tr[f]) for f in {p[0] for p in P if p[1] in H}]
new=[(f,v) for f,v in te.items() if f not in tr]
lem={l for _,l in P};fresh=[(f,v) for f,v in new if not v&lem]
sc=lambda g,S:100*sum(g(f) in v for f,v in S)/max(1,len(S))
R={}
for m in ('once','own','tail-2','tail-5','tail-20'):
    h=sc(fit(A,m)[0],B);g,many,kept=fit(P,m);R[m]=(h,{f:g(f) for f,_ in new})
    d=R[m][1];print(f"{job} {m:8} отложенные слова {h:.1f}% | проверка: новые формы {sc(d.get,new):.1f}%, новые слова {sc(d.get,fresh):.1f}% | шагов внутри {many}, адресов {kept}",flush=True)
b=max(R,key=lambda m:R[m][0]);o,d=R['once'][1],R[b][1]
w=[(f,o[f],d[f]) for f,v in new if d[f] in v and o[f] not in v];l=[(f,o[f],d[f]) for f,v in new if d[f] not in v and o[f] in v]
print(f"{job} ВЫБРАЛ {b}; проверочных {len(new)}; починил {len(w)}, сломал {len(l)}\n  починил {w[:6]}\n  сломал {l[:6]}\n  секунд {time.time()-T0:.0f}")
