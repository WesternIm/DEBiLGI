"""Событие по участникам: бот промолчал -> в вопрос ставится глагол из строки, того куска, где больше участников вопроса. Списков синонимов нет."""
exec(open('/tmp/s/bot.py').read().split("k,n=map")[0])
import re;sys.path.insert(0,'/tmp/s')
from lens import near
import pymorphy3;M=pymorphy3.MorphAnalyzer()
f,cnt,k,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
D=json.load(open(f'/tmp/s/{f}.json'));random.Random(5).shuffle(D)
seen={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))} if f!='duo-0' else set()
D=[x for x in D if x['q'] not in seen][:cnt]
pos=lambda w:M.parse(w.lower())[0].tag.POS
VB=('VERB','PRTS')
def plans(q,line):
    Q=q.split();vi=[i for i,w in enumerate(Q) if pos(w) in VB]
    T=line.split();vl=[i for i,w in enumerate(T) if pos(w) in VB]
    con=[w for i,w in enumerate(Q) if i not in vi and len(w)>3]
    sc=[]
    for i in vl:                         # сколько участников вопроса рядом с этим глаголом, без перескока через чужой глагол
        lo=max([j for j in vl if j<i],default=-1);hi=min([j for j in vl if j>i],default=len(T))
        s=sum(max([1/(1+abs(i-j)/8) for j in range(lo+1,hi) if near(w,T[j])],default=0) for w in con);sc.append((s,i))
    out=[]
    for s,i in sorted(sc,reverse=True)[:2]:
        if s<=0 or not vi:continue
        a=Q[:];a[vi[0]]=T[i]
        for j in vi[1:]:a[j]=''
        v1=' '.join(w for w in a if w)
        keep=[w for j,w in enumerate(a) if w and (j<=1 or j==vi[0] or not re.match(r'\w',w) and j==len(a)-1 or any(near(w,t) for t in T) )]
        v2=' '.join(keep)
        for t,v in(('глагол',v1),('глагол, лишнее выкинуто',v2)):
            if v!=q and v not in [o[1] for o in out]:out.append((t,v,round(s,2)))
    return out
SIL=('Не получилось','О чём','ОШИБКА','Ты спрашиваешь');silent=lambda r:not r or r.startswith(SIL) or 'не знаю' in r.lower()
async def ask(line,q):
    with tempfile.TemporaryDirectory() as d:
        async with h.OfflineChat(Path(d)/"e.sqlite3") as c:
            try:
                await c.say(line,reply=False,seconds=30);return await c.say(q.replace(' ?','?'),reply=False,seconds=30)
            except Exception as e:return 'ОШИБКА'
async def go():
    for i in range(k,len(D),n):
        x=D[i];r=await ask(x['line'],x['q']);w='сам';u=x['q']
        if silent(r):
            for t,v,s in plans(x['q'],x['line']):
                z=await ask(x['line'],v)
                if not silent(z):r,w,u=z,t,v;break
        print(json.dumps([i,w,x['okline'],x['q'],r,x['want'],u],ensure_ascii=False),flush=True)
asyncio.run(go())
