"""Родной сон DEBiLGI живьём: день из настоящих реплик, ночь (или просто ожидание), утро с теми же репликами."""
import sys,os,asyncio,json,shutil,random,re,time,importlib.util
os.environ.setdefault('DEBILGI_THOUGHT','all');os.environ['DEBILGI_SLEEP_REPLAY']='1';os.environ['DEBILGI_TIMEZONE']='Asia/Almaty'
from pathlib import Path
from datetime import datetime,timedelta,UTC
B=sys.argv.pop(1)
if B=='new':
    for f in('GAP_REPAIR','KNOWN_DIR','MATERIAL_REVISION','NATIVE_CONTINUE','NATIVE_REPLAY'):os.environ['DEBILGI_NIGHT_'+f]='1'
    os.environ['DEBILGI_THOUGHT_TURN_SCOPE']='1'
root=Path('/tmp/nap-src/'+B);os.chdir(root);sys.path[:0]=[str(root/'src'),str(root)]
s_=importlib.util.spec_from_file_location('seed_harness',root/'scripts/offline/seed_harness.py');h=importlib.util.module_from_spec(s_);sys.modules['seed_harness']=h;s_.loader.exec_module(h)
k,NS,NQ,NM=map(int,sys.argv[1:5]);D=Path(f'/tmp/nap/{B}{k}');shutil.rmtree(D,ignore_errors=True);D.mkdir(parents=True)
T=[json.loads(l)['turns'] for l in open('/tmp/tg/d.jsonl')];r=random.Random(41);r.shuffle(T)
ask=[t[0] for t in T[6000:] if t[0].endswith('?') and 3<=len(t[0].split())<=9 and 'http' not in t[0]]
ids=set(json.load(open('/tmp/debilgi/sleep/morning-ids.json')))
math=[x for x in json.load(open('/tmp/debilgi/ent/open.json')) if x['id'] in ids];r.shuffle(math);assert len(math)==48
Q=[('чат',q,None) for q in ask[300+k*NQ:300+(k+1)*NQ]]+[('задача',x['q'],x['o'][x['a']]) for x in math[k*NM:(k+1)*NM]]
def log(*a):print(json.dumps(a,ensure_ascii=False),flush=True)
async def ask_all(p,start,tag,night):
    async with h.OfflineChat(p,person=k,start=start) as c:
        cc=c.bot.continuous_cognition;cc._clock=lambda:c.clock;await cc.restore_sleep();c.transport.count=1000*('утро' in tag);c.message_id+=1000*('утро' in tag)
        for i,(kind,q,a) in enumerate(Q):
            t=time.time();o=await c.say(q,seconds=60,reply=False);log(tag,kind,i,q,o,a,round(time.time()-t,1),c.last_source)
            for e in await c.database.fetchall("SELECT source_event_id FROM language_response_traces WHERE sleep_captured=0 AND source_event_id NOT LIKE 'seed:%'"):await cc.capture_sleep_gap(e[0])
        return c.clock
async def main():
    j=D/'s.jsonl';j.write_text('\n'.join(json.dumps({'dialogue':i,'turns':[{'speaker':n%2,'text':x} for n,x in enumerate(t)]},ensure_ascii=False) for i,t in enumerate(T[k*NS:(k+1)*NS])))
    p=D/'day.sqlite3';t=time.time();await h.seed(p,j,NS);log('засеял',round(time.time()-t))
    end=await ask_all(p,datetime(2026,12,27,9,tzinfo=UTC),'день',0)
    import sqlite3
    for n in('сон','ждал'):
        a=sqlite3.connect(p);b=sqlite3.connect(D/(n+'.sqlite3'));a.backup(b);a.close();b.close()
    async with h.OfflineChat(D/'сон.sqlite3',person=k,start=end) as c:
        cc=c.bot.continuous_cognition;now=[end+timedelta(minutes=31)];cc._clock=lambda:now[0]
        g=await c.database.fetchall("SELECT question_kind,details_json FROM continuous_cognition_gaps WHERE signature LIKE 'sleep:%'");log('дыры',[[x[0],json.loads(x[1]).get('prompt')] for x in g])
        t=time.time();n=0
        for i in range(150):
            if time.time()-t>400:break
            x=await cc.sleep_once();n+=x;now[0]+=timedelta(minutes=5)
        v=getattr(cc,'_vector_task',None)
        if v:
            try:await asyncio.wait_for(v,60)
            except Exception as e:log('словари не успел',str(type(e)))
        z=await c.database.fetchone("SELECT sleep_cycles,sleep_units FROM continuous_cognition_runtime");log('ночь',dict(циклов=z[0],единиц=z[1],придумал=n,шагов=i+1,сек=round(time.time()-t)))
        for x in await c.database.fetchall("SELECT roles_json FROM continuous_cognition_hypotheses WHERE predicate_key='sleep_response'"):y=json.loads(x[0]);log('приснилось',y.get('prompt'),y['candidate']['text'],(y['candidate'].get('metadata') or {}).get('sleep_native_basis'))
    for n in('сон','ждал'):await ask_all(D/(n+'.sqlite3'),end+timedelta(hours=9),'утро '+n,0)
asyncio.run(main())
