import sys
sys.argv=['x','0','1','0'];exec(open('/tmp/s/rd.py').read())
import glob
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/rd-?.txt')) for l in open(f)];R=[x for x in R if x['r'] and isinstance(x['r'][0],list) and len(x['s'])<170];random.Random(2).shuffle(R)
n=C.Counter();ex=[]
from debilgi.language import soundness as S
KEEP=0
_o=S.doubts
if not KEEP:S.doubts=lambda *a,**b:tuple(d for d in _o(*a,**b) if d!='unknown_doing')
def key(r):return {(d[0],d[1]) for t in r or [] for d in (t[1] if not isinstance(t,str) else [])}

for x in R[:110]:
    W=[m for m in re.finditer(r'[а-яё]{5,}',x['s'])]
    for pos,P in(('VERB',('VERB',)),):
        c=[m for m in W if M.parse(m.group())[0].tag.POS in P]
        if not c:continue
        m=random.Random(len(x['s'])).choice(c);w=m.group();z='шмыр'+w[-3:];s=x['s'][:m.start()]+z+x['s'][m.end():];r=rd(s)
        root=lambda T:{t[0] for t in T if not isinstance(t,str)}
        if pos=='VERB':k='прочёл' if r and any('шмыр' in str(t) for t in r) else 'без него' if r else 'пусто'
        else:k='прочёл, слово на месте' if r and 'шмыр' in str(r) else 'прочёл без слова' if r else 'пусто'
        n[pos,k]+=1
        if r and k=='прочёл':n['участники как у настоящего слова','да' if key(r)&key(x['r'])==key(x['r']) else 'часть' if key(r)&key(x['r']) else 'нет']+=1
        if len(ex)<14:ex.append((s[:120],k,(r or [''])[0]))
for k in sorted(n):print(k,n[k])
for e in ex:print(e)

