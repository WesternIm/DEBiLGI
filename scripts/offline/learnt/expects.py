"""Чего ждёт реплика: по живым диалогам, для каждого первого слова вопроса — доля ответов по делу
(ответ начинается не с одного из самых частых начал ответов: те и есть «а/нет/ну/да…»,
найденные по данным). Пишет books/expects.ru.json: слово → [доля ответов по делу, сколько]."""
import json,gzip,glob,re,collections,sys
P=[]
for f in sorted(glob.glob('/mnt/project-files/debilgi/data/talk/talk2_ru_*.json.gz')):
    for l in gzip.open(f,'rt'):
        t=json.loads(l)['turns'];P+=list(zip(t,t[1:]))
first=lambda s:(re.findall(r'\w+',s.lower()) or [''])[0]
Q=[(a,b) for a,b in P if a.strip().endswith('?')]
short={w for w,_ in collections.Counter(first(b) for a,b in Q).most_common(6)}
by=collections.defaultdict(list)
for a,b in P:
    if a.strip().endswith('?'):
        w=re.findall(r'\w+',b.lower())
        # (по делу: ответ не из одного-двух слов, а сам что-то говорит, и не начат самым частым)
        by[first(a)].append(len(w)>2 and first(b) not in short)
out={w:[round(sum(v)/len(v),3),len(v)] for w,v in by.items() if len(v)>=25}
json.dump({'short':sorted(short),'words':out},open(sys.argv[1],'w'),ensure_ascii=False,indent=0)
print(len(out),sorted(short),out.get('можешь'),out.get('ты'),out.get('интересно'))
