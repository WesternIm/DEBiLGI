import sys,glob,json,random,collections as C,re
sys.path.insert(0,'/tmp/s')
exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0].replace('bot-?','nope'))
seen={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))}
for f in('0','3'):
    D=json.load(open(f'/tmp/s/duo-{f}.json'));random.Random(5).shuffle(D)
    if f!='0':D=[x for x in D if x['q'] not in seen]
    R=[json.loads(l) for g in glob.glob(f'/tmp/s/part{f}-?.txt') for l in open(g)];n=C.Counter()
    for i,m,ok,q,r,w,u in R:
        k=v(r,w)
        if k=='молчит':n['молчит']+=1;continue
        a=[x.lower() for x in re.findall(r'\w+',r.split('Ты написал')[0])];c=D[i]['cand'];ql=[x.lower() for x in re.findall(r'\w+',q)]
        g=any(near(z.lower(),y) for z in c for y in a) ; g1=any(near(c[0].lower(),y) for y in a)
        n['сам' if m=='сам' else 'замена',k,'линза за' if g else 'линза против']+=1
    print(f,len(R));[print('  ',a,b) for a,b in sorted(n.items(),key=str)]
print('--- поправлено глазами')
T=C.Counter()
for f in('0','3'):
    D=json.load(open(f'/tmp/s/duo-{f}.json'));random.Random(5).shuffle(D)
    if f!='0':D=[x for x in D if x['q'] not in seen]
    for g in glob.glob(f'/tmp/s/part{f}-?.txt'):
        for l in open(g):
            i,m,ok,q,r,w,u=json.loads(l);k=v(r,w)
            if q.startswith('Какой музей должен был получать'):k='мимо'
            if q.startswith('Что происходит с пакетом'):k='верно'
            T[f,'всего']+=1
            if k=='молчит':continue
            a=[x.lower() for x in re.findall(r'\w+',r.split('Ты написал')[0])];c=D[i]['cand'];s=any(near(z.lower(),y) for z in c for y in a)
            if m=='сам':T[f,'1 сам',k]+=1
            T[f,'2 сам+участники',k]+=1
            if s:T[f,'3 то же, и линза согласна',k]+=1
            if m=='сам' and s:T[f,'1б сам, и линза согласна',k]+=1
            if m=='сам' and f=='3':print('сам',k,q[:90],'→',r.split('Ты написал')[0][:80],'| НАДО',w[:40])
for k in sorted(T,key=str):print(k,T[k])
