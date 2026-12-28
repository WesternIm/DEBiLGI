# Как считали. Пути /tmp это машина, где мерили: поправь под себя.
import json,glob,collections as C
S=json.load(open('/tmp/s/au_static.json'));call=C.Counter();full=C.Counter();n=C.Counter()
for f in glob.glob('/tmp/s/au_dyn-?.json'):
    for m,q,l,c,k in json.load(open(f)):call[m,q,l]+=c;full[m,q,l]+=k
M=C.defaultdict(lambda:[0,0,0,0])
for (m,q,l),c in call.items():
    m=m.replace('/','.');x=M[m];x[0]+=1;x[1]+=c;x[2]+=full[m.replace('.','/'),q,l]
    x[3]+=full[m.replace('.','/'),q,l]==0
print('диалогов',sum(int(1) for f in glob.glob('/tmp/s/aud-?.txt') for _ in open(f)))
A=[]
for m,r in S.items():
    k=m[8:];x=M.get(k,[0,0,0,0]);A.append((k,r['lines'],r['reach'],r['fn'],x[0],x[3],x[1],x[2]))
L=lambda f:sum(a[1] for a in A if f(a))
print('строк всего',L(lambda a:1),'| бот не может позвать',L(lambda a:not a[2]),'| может, но в этих разговорах ни разу',L(lambda a:a[2] and not a[4]),'| работали',L(lambda a:a[4]))
print('НИ РАЗУ:',[(a[0],a[1]) for a in A if a[2] and not a[4] and a[1]>20])
# публичные функции: звали много, всегда пусто
print('ЗОВУТ, ВСЕГДА ПУСТО:')
Z=[(c,m,q) for (m,q,l),c in call.items() if full[m,q,l]==0 and c>=30 and m.startswith(('language','reckoning')) and '<' not in q]
agg=C.defaultdict(list)
for c,m,q in Z:agg[m].append((c,q))
for m,v in sorted(agg.items(),key=lambda t:-sum(c for c,_ in t[1]))[:60]:print(' ',m,sorted(v,reverse=True)[:7])
print('МОДУЛИ язык/счёт, доля непустых:');
for a in sorted(A,key=lambda a:-a[6]):
    if a[4] and a[0].startswith(('language','reckoning')):print(a[0].replace('language.','L.'),'вызовов',a[6],'непусто',f'{100*a[7]/max(1,a[6]):.0f}%',end='; ')
