import sys,asyncio,tempfile,importlib.util,json,random,os
from pathlib import Path
root=Path('/tmp/nap-src/new');s=importlib.util.spec_from_file_location("seed_harness",root/"scripts/offline/seed_harness.py");h=importlib.util.module_from_spec(s);sys.modules["seed_harness"]=h;s.loader.exec_module(h)
k,n=map(int,sys.argv[1:3]);D=json.load(open('/tmp/s/duo-0.json'));random.Random(5).shuffle(D);D=D[:120]
async def go():
    for i in range(k,len(D),n):
        for m in('para','line'):
            with tempfile.TemporaryDirectory() as f:
                async with h.OfflineChat(Path(f)/"e.sqlite3") as c:
                    try:
                        await c.say(D[i][m],reply=False,seconds=30);r=await c.say(D[i]['q'].replace(' ?','?'),reply=False,seconds=30)
                    except Exception as e:r='ОШИБКА '+type(e).__name__
            print(json.dumps([i,m,D[i]['okline'],D[i]['q'],r,D[i]['want'],D[i]['line'][:200]],ensure_ascii=False),flush=True)
asyncio.run(go())
