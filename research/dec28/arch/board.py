"""Доска: у каждого слова фразы есть место в каком-то событии, непонятое стоит с ролью «не знаю». Ничего не отменяет фразу.
Ставится поверх готового разбора слов (analyze_structured_utterance), новый разбор не пишется. Линза даёт трёх кандидатов."""
import sys,json,re,random,collections as C
sys.path.insert(0,'/tmp/s')
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language.structured_utterance import analyze_structured_utterance as A
from lens import near
def board(s):
    t=[k for k in A(s,whole=True).tokens if k.semantic_role!='punctuation']
    V=[i for i,k in enumerate(t) if k.semantic_role=='predicate' or k.part_of_speech in('verb','participle')]
    E={v:[] for v in V} or {-1:[]}
    for i,k in enumerate(t):
        if i in E:continue
        # своё предложение важнее близости
        E[min(E,key=lambda v:((t[v].clause_index!=k.clause_index) if v>=0 else 0,abs(v-i)))].append(i)
    return t,E
def role(k):return k.semantic_role if k.semantic_role!='unassigned_content' else dict(k.grammatical_features).get('case') or '?'
if __name__=='__main__':
    for f in sys.argv[1:]:
        D=json.load(open(f'/tmp/s/{f}.json'))
        if f!='duo-0':
            seen={x['q'] for x in json.load(open('/tmp/s/duo-0.json'))};D=[x for x in D if x['q'] not in seen]
        n=C.Counter();pl=C.Counter()
        for x in D:
            t,E=board(x['line']);q=[k for k in A(x['q'],whole=True).tokens if k.semantic_role!='punctuation']
            con=[k.surface for k in q if len(k.surface)>3];pl['слов']+=len(t);pl['на месте']+=sum(map(len,E.values()))+(-1 not in E and len(E));pl['с ролью']+=sum(k.semantic_role!='unassigned_content' for k in t)
            sc={v:sum(any(near(w,t[i].surface) for i in m+([v] if v>=0 else [])) for w in con) for v,m in E.items()}
            top=max(sc.values());best=[v for v in sc if sc[v]==top and top>0]
            inb=lambda c:any(near(c,t[i].surface) for v in best for i in E[v])
            c=x['cand'];good=lambda z:any(near(z,y) for y in re.findall(r'\w+',x['want']))
            n['всего']+=1;n['линза первая',good(c[0]) if c else False]+=1
            z=next((z for z in c if inb(z)),None)
            n['доска выбрала из трёх',good(z) if z else None]+=1
            if c and inb(c[0]) and len(best)==1:n['первая линзы и в лучшем событии',good(c[0])]+=1
            elif c:n['первая линзы, но событие другое',good(c[0])]+=1
        print(f,dict(pl));[print('  ',a,b) for a,b in n.items()]
