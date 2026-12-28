import sys,glob,json,random,collections as C,re
sys.path.insert(0,'/tmp/s')
exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0].replace('bot-?','nope'))
seen={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))}
for f in('3','0'):
    D=json.load(open(f'/tmp/s/duo-{f}.json'));random.Random(5).shuffle(D)
    if f!='0':D=[x for x in D if x['q'] not in seen]
    n=C.Counter();tot=0
    for g in glob.glob(f'/tmp/s/bl{f}-?.txt'):
        for l in open(g):
            i,m,ok,q,r,w,u=json.loads(l);k=v(r,w) if m!='молчит' else 'молчит';tot+=1
            if k=='молчит':n[k]+=1;continue
            a=[x.lower() for x in re.findall(r'\w+',r.split('Ты написал')[0])];s=any(near(z.lower(),y) for z in D[i]['cand'] for y in a);n[k,'линза за' if s else 'против']+=1
            print(k,'ЛИНЗА ЗА' if s else 'против',q[:110],'| без слова:',u.split(' //')[0],'→',r.split('Ты написал')[0][:100],'| НАДО',w[:50])
    print(f,tot,dict(n))
