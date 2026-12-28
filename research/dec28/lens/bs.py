import json,glob,collections as C,re
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/bot-?.txt')) for l in open(f)]
def near(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return a==b or n>=4 and n>=.6*max(len(a),len(b))
def v(r,want):
    if not r or r.startswith(('Не получилось','О чём','ОШИБКА')) or 'не знаю' in r.lower() or r.startswith('Ты спрашиваешь'):return 'молчит'
    a=[x.lower() for x in re.findall(r'\w+',r.split('Ты написал')[0])];w=[x.lower() for x in re.findall(r'\w+',want)];w=[x for x in w if len(x)>2 or x.isdigit()] or w
    h=sum(any(near(x,y) for y in a) for x in w)/len(w);return 'верно' if h>=.5 else 'мимо'
n=C.Counter();P=[]
for i,m,okl,q,r,w,line in R:
    k=v(r,w);n[m,k]+=1
    if k!='молчит':P.append((k,m,q,'→',(r or '').split('Ты написал')[0][:140],'НАДО',w))
for k in sorted(n):print(k,n[k])
[print(*p) for p in sorted(P)]
print('=== связка')
import random
D=json.load(open('/tmp/s/duo-0.json'));random.Random(5).shuffle(D);D=D[:120]
B={(r[0],r[1]):v(r[4],r[5]) for r in R}
S=[i for i in range(120) if (i,'line') in B];n=len(S);print('вопросов',n,'строка верна',sum(D[i]['okline'] for i in S))
a=C.Counter();thr=sorted((D[i]['lm'] for i in S),reverse=True)[n//5]
for i in S:
    b=B[i,'line'];a['бот ответил '+b if b!='молчит' else 'линза уверена, '+('верно' if D[i]['lens'] else 'мимо') if D[i]['lm']>=thr else 'переспрос, верный '+('есть' if D[i]['any'] else 'не попал')]+=1
print(a)
print('одна линза верно',sum(D[i]['lens'] for i in S))
sil=[i for i in S if B[i,'line']=='молчит'];print('молчал',len(sil),'в тройке есть',sum(D[i]['any'] for i in sil),'строка верна',sum(D[i]['okline'] for i in sil))
print('верно при верной строке',sum(B[i,'line']=='верно' and D[i]['okline'] for i in S))
t=C.Counter((r[4] or 'пусто')[:22] for r in R if r[1]=='line' and v(r[4],r[5])=='молчит');print(t.most_common(8))
t=C.Counter((r[4] or 'пусто')[:22] for r in R if r[1]=='para' and v(r[4],r[5])=='молчит');print(t.most_common(8))
