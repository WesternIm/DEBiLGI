import sys;sys.path.insert(0,'/tmp/s')
from lens5 import *
s=int(sys.argv[1]);D=loadp('ru');r=random.Random(100+s);A=sorted({d[0] for d in D});r.shuffle(A);te=set(A[:12]);tr=[d for d in D if d[0] not in te];ts=[d for d in D if d[0] in te];r.shuffle(tr);L=F('',0,0,articles('ru'),1,0)
for e in range(3):
    for d in tr:L.cur=d[0];L.one(*d[1:],True)
L.rest_();ex=[];C=Counter();K=defaultdict(lambda:[0,0])
kind=lambda w:'число' if w.isdigit() else 'имя' if w[0].isupper() else 'простое слово'
for x in ts:
    L.cur=x[0];R=L.rays(x[1],x[2]);I=list(R);T=dict(zip(I,L.score([R[i] for i in I])[0]));o=sorted(I,key=lambda i:-T[i]);b=o[0]
    ok=x[3];line=any(k==b[0] for k,_ in ok);ks=[kind(x[2][k][n]) for k,n in sorted(ok)];kk='число' if 'число' in ks else 'имя' if 'имя' in ks else 'простое слово'
    K[kk][1]+=1;K[kk][0]+=b in ok
    if b in ok:C['верно']+=1
    elif not line:C['не та строка']+=1
    elif min(abs(n-b[1]) for k,n in ok if k==b[0])<=2:C['рядом, до 2 слов']+=1
    elif kind(x[2][b[0]][b[1]])!=kk:C['та строка, не тот вид слова']+=1
    else:C['та строка, вид тот, слово не то']+=1
    if b not in ok:C['ответ был вторым-третьим']+=any(i in ok for i in o[1:3])
    if b not in ok and line:ex.append((' '.join(x[1])[:100],x[2][b[0]][b[1]],'НАДО',' '.join(x[2][k][n] for k,n in sorted(ok))[:60]))
print(json.dumps([dict(C),{k:v for k,v in K.items()},ex[:10]],ensure_ascii=False))
