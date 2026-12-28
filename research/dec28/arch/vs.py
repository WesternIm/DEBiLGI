import json,glob,collections as C
R=[json.loads(l) for f in glob.glob('/tmp/s/veto-?.txt') for l in open(f)]
n=C.Counter();one=C.Counter();anyw=C.Counter()
for s,r,kinds,bad,tot,L in R:
    n['долго' if r<0 else 'теперь прочитана' if r else 'мысль была, забракована' if tot else 'мысли не было вовсе']+=1
    if r==0 and tot:
        for y in kinds:anyw[y]+=1
        for z in {z[0] for z in L if len(set(z))==1}:one[z]+=1
print(len(R),dict(n));print('виды запретов, во скольких фразах',anyw.most_common(15));print('единственный запрет',one.most_common(10))
