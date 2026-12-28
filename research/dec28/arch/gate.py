"""Где умирает настоящая фраза: разбор слов уже есть или нет. Только фразы Википедии (XQuAD ru)."""
import sys,json,glob,collections as C
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language.structured_utterance import analyze_structured_utterance as A
R=[]
for f in sorted(glob.glob('/tmp/s/rd-?.txt'))+sorted(glob.glob('/tmp/debilgi/reading/rd-*.txt')):
    for l in open(f):
        try:R.append(json.loads(l))
        except:pass
R=list({x['s']:x for x in R if isinstance(x,dict) and 's' in x}.values())
print('фраз',len(R),'ключи',list(R[0]))
T={'read':C.Counter(),'none':C.Counter()};why=C.Counter();un=C.Counter();pos=C.Counter()
for x in R:
    try:a=A(x['s'],whole=True)
    except Exception as e:continue
    t=[k for k in a.tokens if k.semantic_role!='punctuation'];side='read' if x.get('r') else 'none'
    v=[k for k in t if k.semantic_role=='predicate'];s=[k for k in t if k.semantic_role=='subject'];u=[k for k in t if k.semantic_role=='unassigned_content']
    c=T[side];c['фраз']+=1;c['слов']+=len(t);c['без места']+=len(u);c['есть действие']+=bool(v);c['есть кто']+=bool(s);c['есть и кто, и действие']+=bool(v and s);c['всем нашлось место']+=not u
    if side=='none':
        for k in u:pos[k.part_of_speech,dict(k.grammatical_features).get('case')]+=1
for k,c in T.items():print(k,dict(c))
print(pos.most_common(12))
