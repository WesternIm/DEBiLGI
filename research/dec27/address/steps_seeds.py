"""Повтор once и own с разным порядком слов: сколько тут случайности. Хвосты по одному. Где кончается шаг, никто не подсказывает: шаг выводится из самих слов.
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
tr,te=load(job);P=sorted((f,l) for f,v in tr.items() for l in v);seed=int(sys.argv[2]);random.Random(seed).shuffle(P)
lem={l for _,l in P};new=[(f,v) for f,v in te.items() if f not in tr];old=[(f,v) for f,v in new if v&lem];fresh=[(f,v) for f,v in new if not v&lem]
for m in ('once','own'):
    g,_,kept=fit(P,m);d={f:g(f) for f,_ in new};sc=lambda S:100*sum(d[f] in v for f,v in S)/max(1,len(S))
    print(job,seed,m,f"{sc(new):.1f} {sc(old):.1f} {sc(fresh):.1f} {kept}",flush=True)
