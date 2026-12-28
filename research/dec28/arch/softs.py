import sys,glob,json,random,collections as C,re
sys.path.insert(0,'/tmp/s');from lens_near import near
exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0].replace('bot-?','nope'))
from lens_near import near
seen={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))}
D=json.load(open('/tmp/s/duo-3.json'));random.Random(5).shuffle(D);D=[x for x in D if x['q'] not in seen];T=C.Counter()
for g in glob.glob('/tmp/s/soft-?.txt'):
    for l in open(g):
        i,m,ok,q,r,w,u=json.loads(l);k=v(r,w);T['всего']+=1;T['все',k]+=1
        if k=='молчит':continue
        a=[z.lower() for z in re.findall(r'\w+',r.split('Ты написал')[0])];s=any(near(z,y) for z in D[i]['cand'] for y in a);T['линза за' if s else 'линза против',k]+=1
        print(k,'за' if s else 'против',q[:80],'→',r.split('Ты написал')[0][:80],'| НАДО',w[:40])
print(dict(T))
