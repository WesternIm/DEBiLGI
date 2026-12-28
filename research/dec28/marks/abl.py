import sys,os
sys.path[:0]=['/tmp/nap-src/new/src','/tmp/nap-src/new/scripts/offline']
for f in("LANGUAGE","INFERENCE","WIDE","ANSWER"):os.environ.setdefault("DEBILGI_THOUGHT_"+f,"1")
import marks_bench as B, debilgi.language.marks as M
from collections import Counter,defaultdict
def run(tag):
    for l in B.LANGUAGES:
        m=M.LanguageMarks.learn(B.lesson(l)) if hasattr(M.LanguageMarks,'learn') else M.LanguageMarks(B.lesson(l))
        r,w,g,c=B.score(m,l);print(tag,l,f'слов {r}/{w} строк {g}/{c}',flush=True)
full=dict(M._RUSSIAN_SHOWS)
run('как есть')
M._RUSSIAN_SHOWS.clear();run('без таблицы предлогов')
asks=dict(M._RUSSIAN_ASKS);M._RUSSIAN_ASKS.clear();run('без предлогов и вопросов');M._RUSSIAN_ASKS.update(asks);M._RUSSIAN_SHOWS.update(full)
# сколько раз каждая строка таблицы встречается в уроке
class T(dict):
    def get(s,k,d=None):
        n[k]+=k in s;return dict.get(s,k,d)
n=Counter();old=M._RUSSIAN_SHOWS;M._RUSSIAN_SHOWS=T(full);[M.telling_in_russian(r[0]) for r in B.rows('phrases.tsv')[1:]];print({k:v for k,v in n.items() if v});M._RUSSIAN_SHOWS=old
