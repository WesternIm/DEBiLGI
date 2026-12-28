import sys,glob,json,collections as C
exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0].replace('bot-?','nope'))
R=[json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)];n=C.Counter();ok=set();bad=set()
for i,m,_,q,r,w,s in R:
    k=v(r,w);n[m,k]+=1;(ok if k=='верно' else bad if k=='мимо' else set()).add(i)
    if k!='молчит':print(k,m,'|',q,'|',s[:150],'→',r.split('Ты написал')[0][:90],'| НАДО',w[:50])
print(n,'вопросов',len({x[0] for x in R}),'заговорил верно',len(ok),'мимо',len(bad-ok))
