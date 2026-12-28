exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0])
import random
D=json.load(open('/tmp/s/duo-0.json'));random.Random(5).shuffle(D);L=[]
for r in sorted(R):
    if r[1]=='line' and r[2] and v(r[4],r[5])=='молчит':L.append((r[0],r[3],D[r[0]]['line'],r[5],(r[4] or '')[:60]))
json.dump(L,open('/tmp/s/silent.json','w'),ensure_ascii=False);print(len(L))
for x in L[:40]:print(x[0],'В:',x[1],'\n  С:',x[2][:260],'\n  НАДО',x[3][:60],'| БОТ',x[4])
