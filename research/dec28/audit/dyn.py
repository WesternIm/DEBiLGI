# Как считали. Пути /tmp это машина, где мерили: поправь под себя.
"""Что реально работает в живом разговоре: сколько раз функцию позвали и сколько раз она вернула не пусто."""
import sys,json,collections as C
KK,NN=int(sys.argv[1]),int(sys.argv[2])
exec(open('/tmp/s/bot.py').read().split("k,n=map")[0].replace('/tmp/nap-src/new','/tmp/nap-src/wire'))
m=sys.monitoring;m.use_tool_id(3,'au');call=C.Counter();full=C.Counter()
def st(code,off):
    if '/src/debilgi/' not in code.co_filename:return m.DISABLE
    call[code]+=1
def rt(code,off,v):
    if '/src/debilgi/' not in code.co_filename:return m.DISABLE
    try:e=v is None or v is False or v=='' or (isinstance(v,(tuple,list,dict,set,frozenset)) and not v)
    except Exception:e=False
    if not e:full[code]+=1
D=json.load(open('/tmp/s/duo-3.json'));random.Random(5).shuffle(D);seen={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))};D=[x for x in D if x['q'] not in seen][:40]
def dump():json.dump([[c.co_filename.split('/src/debilgi/')[1][:-3],c.co_qualname,c.co_firstlineno,n,full[c]] for c,n in call.items()],open(f'/tmp/s/au_dyn-{KK}.json','w'))
async def go():
    m.register_callback(3,m.events.PY_START,st);m.register_callback(3,m.events.PY_RETURN,rt);m.set_events(3,m.events.PY_START|m.events.PY_RETURN)
    for i in range(KK,len(D),NN):
        x=D[i]
        with tempfile.TemporaryDirectory() as d:
            async with h.OfflineChat(Path(d)/"e.sqlite3") as c:
                try:
                    await c.say(x['line'],reply=False,seconds=60);await c.say(x['q'].replace(' ?','?'),reply=False,seconds=60)
                except Exception as e:print(type(e))
        dump();print(i,flush=True)
asyncio.run(go())
