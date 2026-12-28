"""Запреты проверки сняты целиком: те же вопросы, на которых бот молчал даже после участников. Вслух или только при согласии линзы."""
import sys;f0,cnt0,k0,n0=sys.argv[1:5]
exec(open('/tmp/s/part.py').read().split("async def go():")[0])
import glob
from debilgi.language import soundness as S
S.doubts=lambda *a,**b:()
R={json.loads(l)[0]:json.loads(l) for g in glob.glob(f'/tmp/s/part{f[-1]}-?.txt') for l in open(g)}
async def go():
    todo=[i for i in sorted(R) if silent(R[i][4])]
    for i in todo[k::n]:
        x=D[i];r=await ask(x['line'],x['q']);w='снято'
        print(json.dumps([i,w,x['okline'],x['q'],r,x['want'],x['q']],ensure_ascii=False),flush=True)
asyncio.run(go())
