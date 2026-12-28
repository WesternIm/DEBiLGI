import json,glob,collections as C
R=[json.loads(l) for f in glob.glob('/tmp/s/dd-?.txt') for l in open(f)];n=len(R)
print(n,'лечится одним словом/знаком',sum(bool(x['one']) for x in R),'куском',sum(bool(x['span']) for x in R),'ничем',sum(not x['one'] and not x['span'] for x in R))
p=C.Counter()
for x in R:
    for q in {o[1] for o in x['one']}:p[q]+=1
print(p.most_common());w=C.Counter(o[0].lower() for x in R for o in x['one']);print(w.most_common(40))
for x in R[:70]:print(x['s'][:190],'\n   ',[(o[0],o[1]) for o in x['one']][:9],'| КУСОК',(x['span'] or [''])[0][:80])
