src=open('/tmp/s/bot.py').read().split("k,n=map")[0]
exec(src)
import re
k,n=map(int,sys.argv[1:3]);L=json.load(open('/tmp/s/silent.json'))
async def go():
    for i in range(k,len(L),n):
        id_,q,line,want,_=L[i];P=[p.strip() for p in re.split(r' [,;:—–()"“”«»] ',' '+line+' ') if p.strip(' .')];w=[x.lower() for x in re.findall(r'\w+',want) if len(x)>2 or x.isdigit()]
        hit=[j for j,p in enumerate(P) if any(x in p.lower().split() for x in w)]
        V=[]
        if hit:
            a,b=hit[0],hit[0]
            V.append(('кусок',P[a]))
            if a>0:V.append(('кусок и левый',P[a-1]+' , '+P[a]))
        for m,s in V:
            if len(s.split())<3 or s==line:continue
            with tempfile.TemporaryDirectory() as f:
                async with h.OfflineChat(Path(f)/"e.sqlite3") as c:
                    try:
                        await c.say(s.rstrip(' .')+'.',reply=False,seconds=30);r=await c.say(q.replace(' ?','?'),reply=False,seconds=30)
                    except Exception as e:r='ОШИБКА'
            print(json.dumps([id_,m,True,q,r,want,s],ensure_ascii=False),flush=True)
asyncio.run(go())
