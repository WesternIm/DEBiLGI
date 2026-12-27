"""Адреса Коды: правило -> исключение -> исключение из исключения. Один код на все языки.
Пример это (строка, место, что сделать). Куда смотреть и сколько случаев надо для исключения, код выбирает сам
на отложенной части учебных данных. Списков букв, хвостов и языков нет."""
import random,sys,time,glob
from collections import Counter,defaultdict
OFF=(-1,-2,-3,-4,-5,-6,-7,1,2,3)
def at(s,i,o):
    j=i+o if o<0 else i+o-1
    return s[j] if 0<=j<len(s) else '$'
def path(e,order): return [at(e[0],e[1],o) for o in order]
def grow(ex,order):
    t=defaultdict(Counter)
    for e in ex:
        k='';t[k][e[2]]+=1
        for c in path(e,order): k+=c;t[k][e[2]]+=1
    return t
def ask(t,e,order,need):
    k='';got=t[k].most_common(1)[0][0]
    for c in path(e,order):
        k+=c
        if k not in t: break
        l,_=t[k].most_common(1)[0]
        if sum(t[k].values())>=need: got=l
    return got
def learn(ex,seed=0,cap=40000):
    r=random.Random(seed);ex=list(ex);r.shuffle(ex);small=ex[:cap];cut=len(small)//5;held,rest=small[:cut],small[cut:]
    order=[];best=(-1,1)
    while len(order)<len(OFF):
        tr=[]
        for o in OFF:
            if o in order: continue
            t=grow(rest,order+[o])
            for need in (1,2,3): tr.append((sum(ask(t,e,order+[o],need)==e[2] for e in held)/len(held),-need,o))
        a=max(tr)
        if a[0]<=best[0]+1e-4: break
        best=(a[0],-a[1]);order.append(a[2])
    t=grow(ex,order);kept=1
    for k,c in t.items():
        if k and c.most_common(1)[0][0]!=t[k[:-1]].most_common(1)[0][0]: kept+=1
    return t,order,best[1],kept
def sents(files):
    for f in files:
        s=[]
        for l in open(f,encoding='utf8'):
            l=l.rstrip('\n')
            if not l:
                if s: yield s
                s=[]
            elif l[0]!='#':
                c=l.split('\t')
                if c[0].isdigit(): s.append((c[1],c[2],c[3]))
def norm(w): return w.lower().replace('ё','е')
def script(f,l):
    n=0
    while n<min(len(f),len(l)) and f[n]==l[n]: n+=1
    return (len(f)-n,l[n:])
def undo(f,s): return f[:len(f)-s[0]]+s[1] if s[0]<=len(f) else f
def words(ss):
    d=defaultdict(set)
    for s in ss:
        for f,l,p in s:
            f,l=norm(f),norm(l)
            if f.isalpha() and l.replace('-','').isalpha() and p not in('PROPN','X','PUNCT','NUM'): d[f].add(l)
    return d
