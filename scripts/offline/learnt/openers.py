"""Слова-связки без знания языка: слово, которое стоит сразу после запятой намного чаще,
чем ему положено по частоте, открывает вложенный кусок фразы. Печатает лучшие по притяжению к
запятой (из слов с частотой >= 200)."""
import gzip,json,glob,re,sys,collections,math
lang=sys.argv[1];LONG=int(sys.argv[2]) if len(sys.argv)>2 else 1;after=collections.Counter();allc=collections.Counter();n=0
for f in sorted(glob.glob(f'/mnt/project-files/debilgi/data/wiki_{lang}_*.json.gz'))[:3]:
    for l in gzip.open(f,'rt'):
        w=re.findall(r'\w+|[^\w\s]',json.loads(l)['text'].lower())
        for i,(a,b) in enumerate(zip(w,w[1:])):
            allc[b]+=1;n+=1
            if a==',':
                j=i+1
                while j<len(w) and w[j] not in {',','.',';','!','?',':','(',')'}:j+=1
                if j-(i+1)>=LONG:after[b]+=1  # (кусок после неё сам длинный: не пункт списка)
tot=sum(after.values())
sc=sorted(((math.log((after[w]/tot)/(allc[w]/n)),after[w]/allc[w],w) for w in allc if allc[w]>=200 and after[w]>=50 and w.isalpha()),reverse=True)
TABLE={'что','чтобы','если','когда','пока','потому','поскольку','ибо','раз','ежели','хотя','хоть','будто','словно'}
topw=[w for _,_,w in sc[:40]];print('из ручного списка найдено',len(TABLE&set(topw)),'из',len(TABLE),sorted(TABLE-set(topw)))
json.dump([w for _,r,w in sc if r>=0.3],open(f'sys.argv[3] if len(sys.argv)>3 else f"books/openers.{lang}.json"','w'),ensure_ascii=False)
print(lang,'; '.join(f'{w} {100*s:.0f}%' for _,s,w in sc[:40]))
