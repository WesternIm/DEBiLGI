import sys,glob,json,collections as C
exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0].replace('bot-?','nope'))
R=[json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)];n=C.Counter()
for i,m,ok,q,r,w,s in sorted(R):
    k=v(r,w);n[m,k]+=1
    if m!='сам':print(k,'строка '+('верна' if ok else 'НЕ ТА'),'|',q,'⇒',s,'→',r.split('Ты написал')[0][:150],'| НАДО',w[:60])
print(len(R),dict(n))
