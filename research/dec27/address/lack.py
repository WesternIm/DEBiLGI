"""Чего не хватает Лего на незнакомых русских словах: больше учёбы, голый текст (просто какие слова бывают) или связь форм одного слова."""
import sys,math
from lego import *
n=int(sys.argv[1]);R=random.Random(5)
A=[s for f in sorted(glob.glob(U+'UD_Russian-SynTagRus/*train*.conllu')) for s in sents([f])];R.shuffle(A);A=cap(A,n)
B=list(sents(glob.glob(U+'UD_Russian-Taiga/*-test.conllu')));random.Random(6).shuffle(B);B=cap(B,8000)
raw=Counter()
for f in sorted(glob.glob(U+'UD_Russian-Taiga/*train*.conllu')):
    for s in sents([f]): raw.update(norm(w[0]) for w in s)
seen={norm(w[0]) for s in A for w in s};lem={norm(w[1]) for s in A for w in s}
E=[e for e in prep(B) if e[0] not in seen];T=train(A);ws=[('справа',.3),('слева',.3)]
def top(e,add):
    d=T['хвост'].dist(e[3]['хвост'],.3);pr=T['хвост'].dist((),0);b=None;bs=-1e9
    for y,p in d.items():
        s=math.log(p+1e-9);q=pr.get(y,1e-5);l=undo(e[0],y[0])
        for v,w in ws:x=T[v].dist(e[3][v],1).get(y,0);s+=w*math.log((x+.05*q)/(1.05*q))
        if add and (raw[l] or l in lem): s+=add
        if s>bs:bs=s;b=l,y[1]
    return b
base=[top(e,0) for e in E]
s=lambda r:100*sum(x[0]==e[1] for x,e in zip(r,E))/len(E)
print(n,'незнакомых',len(E),f'| Лего {s(base):.1f}',*[f'| голый текст x{a} {s([top(e,a) for e in E]):.1f}' for a in(1,2,4)],f"| верный ответ вообще есть среди вариантов {100*sum(any(undo(e[0],y[0])==e[1] for y in T['хвост'].dist(e[3]['хвост'],.3)) for e in E)/len(E):.1f}")
if n==90000:
    bad=[(e[2],e[0],x[0],e[1],x[1]) for x,e in zip(base,E) if x[0]!=e[1]];print(Counter(b[0] for b in bad).most_common(8),'роль тоже мимо',sum(b[4]!=b[0] for b in bad),'из',len(bad));random.Random(2).shuffle(bad);print(*bad[:25],sep='\n')
