import sys,collections as C
from debilgi.config import apply_thought_profile;apply_thought_profile()
from debilgi.language import semantic_graph as G
for s in('Завод шмыряет трубы.','Завод выпускает трубы.','Рабочий шмыряет трубу.','Аня шмыряет рыбу.','Тесла умер.'):
    log=[];
    def tr(f,e,a):
        n=f.f_code.co_name
        if e=='return' and n in('parse_proposition','read_thought','_read_line','_read_whole','_read_thoughts','sound','doubts','_tried','conditioned','_read_full','new_words'):
            log.append((n,f.f_lineno,str(a)[:60] if a is None or isinstance(a,(tuple,dict,set,list)) and len(a)<1 else type(a).__name__+(str(a)[:90] if n in('new_words','doubts') else '')))
        return tr
    sys.settrace(tr)
    try:r=G.read_thoughts(s)
    finally:sys.settrace(None)
    c=C.Counter(log);print('==',s,len(r));[print('   ',k,v) for k,v in c.most_common(22)]
