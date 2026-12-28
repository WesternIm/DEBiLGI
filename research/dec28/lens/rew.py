exec(open('/tmp/s/bot.py').read().split("k,n=map")[0])
import re
k,n=map(int,sys.argv[1:3]);Q=json.load(open('/tmp/s/re.json'));L={str(x[0]):x for x in json.load(open('/tmp/s/silent.json'))};I=[i for i in Q if i in L]
async def go():
    for i in I[k::n]:
        _,q0,line,want,_=L[i];P=[p.strip() for p in re.split(r' [,;:—–()"“”«»] ',' '+line+' ') if p.strip(' .')];w=[x.lower() for x in re.findall(r'\w+',want) if len(x)>2 or x.isdigit()]
        hit=[p for p in P if any(x in p.lower().split() for x in w)]
        for m,s in [('строка целиком',line)]+([('только кусок',hit[0])] if hit and len(hit[0].split())>2 else []):
            with tempfile.TemporaryDirectory() as f:
                async with h.OfflineChat(Path(f)/"e.sqlite3") as c:
                    try:
                        await c.say(s.rstrip(' .')+'.',reply=False,seconds=30);r=await c.say(Q[i],reply=False,seconds=30)
                    except Exception as e:r='ОШИБКА'
            print(json.dumps([i,m,True,Q[i],r,want,s],ensure_ascii=False),flush=True)
asyncio.run(go())
