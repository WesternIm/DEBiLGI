import sys,json,re,collections as C
from debilgi.config import apply_thought_profile; apply_thought_profile()
from debilgi.language.semantic_graph import read_thoughts
sys.path.insert(0,'/tmp/s')
from lens import near
import pymorphy3;M=pymorphy3.MorphAnalyzer()
exec(open('/tmp/s/bs.py').read().split("n=C.Counter();P=[]")[0])
import random
D=json.load(open('/tmp/s/duo-0.json'));random.Random(5).shuffle(D)
def g(t):return t.predicate.lemma,[(d.role,(d.argument.preposition or '')+' '+d.argument.head.lemma) for d in t.dependencies]
def verb(q):
    for w in re.findall(r'\w+',q):
        p=M.parse(w.lower())[0]
        if p.tag.POS in('VERB','PRTS') and p.normal_form not in('быть','являться'):return p.normal_form
T=C.defaultdict(C.Counter);out=[]
for r in sorted(R):
    if r[1]!='line' or not r[2]:continue
    i,q,line,w=r[0],r[3],D[r[0]]['line'],r[5];k=v(r[4],r[5]);k='говорит' if k!='молчит' else k
    try:tl=[g(t) for t in read_thoughts(line)]
    except Exception as e:tl=[]
    try:tq=[g(t) for t in read_thoughts(q)]
    except Exception:tq=[]
    W=[M.parse(x.lower())[0].normal_form for x in re.findall(r'\w+',w) if len(x)>2 or x.isdigit()]
    has=any(any(near(a,b) for a in W for b in (p,*[z.split()[-1] for _,z in d if z.split()])) for p,d in tl)
    vb=verb(q);same=vb is None or any(near(vb,M.parse(x.lower())[0].normal_form) for x in re.findall(r'\w+',line))
    n=len(re.findall(r'\w+',line))
    a=('строку прочёл с ответом' if has else 'строку прочёл, ответа в мысли нет' if tl else 'строку не прочёл');T['чтение',k][a]+=1
    T['вопрос',k]['прочёл' if tq else 'не прочёл']+=1;T['глагол',k]['тот же' if same else 'другой' ]+=1;T['длина',k]['до 15' if n<=15 else '16-25' if n<=25 else 'больше 25']+=1
    out.append((k,a,bool(tq),same,n,q,tl[:4],tq[:2],w))
for k,x in sorted(T.items()):print(k,dict(x))
c=C.Counter((o[1],o[2],o[3]) for o in out if o[0]=='молчит');[print(k,n) for k,n in c.most_common()]
json.dump(out,open('/tmp/s/why2.json','w'),ensure_ascii=False)
for o in out:
    if o[0]=='молчит' and o[3] and 'с ответом' in o[1]:print(o[5],'|',o[6],'| Q',o[7],'| НАДО',o[8][:40])
