import sys,json,glob,re
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language.structured_utterance import analyze_structured_utterance as A
from lens_near import near
R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/rd-?.txt')) for l in open(f)]
al=ro=th=0
for x in R:
    T=[k for k in A(x['s'],whole=True).tokens if k.semantic_role!='punctuation' and len(k.surface)>3 and k.surface.isalpha()]
    got=set(re.findall(r'\w+',(x['r'] or '').lower())) if isinstance(x['r'],str) else set(re.findall(r'\w+',json.dumps(x['r'],ensure_ascii=False).lower()))
    for k in T:
        al+=1;ro+=k.semantic_role not in('unassigned_content','function_word');th+=any(near(k.surface.lower(),g) for g in got if len(g)>3)
print('слов длиннее 3 букв',al,'с ролью после разбора',ro,round(100*ro/al),'дошло до мысли',th,round(100*th/al))
for s in('Завод шмыряет трубы.','Тесла умер.','Врач умер.','Завод выпускает трубы.'):
    a=A(s,whole=True);print(s,'поправки',a.corrections,[c.unsupported for c in a.clauses],'субъект',[c.subject_indices for c in a.clauses],'сказ.',[c.predicate_index for c in a.clauses],[k.lemma for k in a.tokens],[k.morphology_known for k in a.tokens],[k.unknown_kind for k in a.tokens])
