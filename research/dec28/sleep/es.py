import re
R={}
for b in('old','new'):
    for m in('one','two'):
        for k in(0,1):
            for l in open(f'/tmp/s/ears-{b}-{m}-{k}.txt'):
                i,kind,q,r,w=l.rstrip('\n').split('|');R[b,m,i]=(q,r,w)
def ok(r,w):return w.casefold() in r.casefold()
for b in('old','new'):
    for m in('one','two'):print(b,m,len([1 for x in R if x[:2]==(b,m)]),sum(ok(v[1],v[2]) for x,v in R.items() if x[:2]==(b,m)))
for (b,m,i),v in sorted(R.items()):
    if b=='new' and v[1]!=R['old',m,i][1]:print(m,i,v[0],'НАДО',v[2],'| БЫЛО',R['old',m,i][1],'| СТАЛО',v[1])
print('СТРОГО')
def k(r,w):
    l=r.lower()
    if w=='не знаю':return 'верно' if 'не знаю' in l or not r else 'врёт'
    if not r or 'не знаю' in l or l.startswith('о чём'):return 'молчит'
    a=l.split('ты написал')[0]
    return 'верно' if w.lower() in a else 'врёт/не то'
import collections as C
for m in('one','two'):
    for b in('old','new'):print(m,b,C.Counter(k(v[1],v[2]) for x,v in R.items() if x[:2]==(b,m)))
    for i in sorted({x[2] for x in R}):
        o,n=R['old',m,i],R['new',m,i]
        if k(o[1],o[2])!=k(n[1],n[2]):print(m,k(o[1],o[2]),'→',k(n[1],n[2]),n[0],'НАДО',n[2],'|',n[1][:60])
