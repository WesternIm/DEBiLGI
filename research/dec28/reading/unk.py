import sys
sys.argv=['x','0','1','0'];exec(open('/tmp/s/rd.py').read())
import glob
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/rd-?.txt')) for l in open(f)];R=[x for x in R if x['r'] and isinstance(x['r'][0],list) and len(x['s'])<170];random.Random(2).shuffle(R)
n=C.Counter();ex=[]
for x in R[:110]:
    W=[m for m in re.finditer(r'[а-яё]{5,}',x['s'])]
    for pos,P in(('NOUN',('NOUN',)),('ADJF',('ADJF',)),('VERB',('VERB',))):
        c=[m for m in W if M.parse(m.group())[0].tag.POS in P]
        if not c:continue
        m=random.Random(len(x['s'])).choice(c);w=m.group();z='шмыр'+w[-3:];s=x['s'][:m.start()]+z+x['s'][m.end():];r=rd(s)
        root=lambda T:{t[0] for t in T if not isinstance(t,str)}
        if pos=='VERB':k='прочёл' if r and any('шмыр' in str(t) for t in r) else 'без него' if r else 'пусто'
        else:k='прочёл, слово на месте' if r and 'шмыр' in str(r) else 'прочёл без слова' if r else 'пусто'
        n[pos,k]+=1
        if len(ex)<14:ex.append((s[:120],k,(r or [''])[0]))
for k in sorted(n):print(k,n[k])
for e in ex:print(e)
for s in('Тесла умер 7 января 1943 года.','Тесла умер.','Никола Тесла умер 7 января 1943 года.','Пушкин умер 7 января 1943 года.','Пушкин умер в январе 1943 года.','Эти две точки зрения доминировали в дисциплине.','Эти точки зрения доминировали в дисциплине.','Две точки зрения доминировали.','Предполагается, что существует множество чисел.','Все знают, что Земля круглая.','Он сказал, что Маша пришла.'):print(s,rd(s))
