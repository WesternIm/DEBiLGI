import sys,os,itertools
sys.path[:0]=['/tmp/nap-src/new/src','/tmp/nap-src/new/scripts/offline']
for f in("LANGUAGE","INFERENCE","WIDE","ANSWER"):os.environ.setdefault("DEBILGI_THOUGHT_"+f,"1")
import marks_bench as B, debilgi.language.marks as M
from collections import Counter,defaultdict
full=dict(M._RUSSIAN_SHOWS);R0,O0=M.ROLES,M._ONCE
name=lambda k:f'{k[0] or "-"}+{k[1]}'
hand={name(k):v for k,v in full.items()}
class Own(dict):                         # никакой таблицы: каждая пара (предлог, падеж) это своя роль
    def get(s,k,d=None):
        if k[1] is None or k in((None,'nominative'),(None,'accusative')):return d
        seen[name(k)]+=1;return group.get(name(k),name(k))
def learn(ls):
    M.ROLES=R0+tuple(sorted(set(group.values())|set(seen)))
    return {l:M.LanguageMarks.learn(B.lesson(l)) for l in ls}
def score(ms,tag,ls):
    # имя роли условно: называю группу по большинству ручных имён внутри неё, только чтобы сверить
    nm={}
    for g in set(group.values())|set(seen):
        c=Counter()
        for k in seen:
            if group.get(k,k)==g and k in hand:c[hand[k]]+=seen[k]
        if c:nm[g]=c.most_common(1)[0][0]
    for l in ls:
        r=w=g=c=0
        for n,line,t in B.rows('check.tsv')[1:]:
            if n!=l:continue
            W=[x.split('|') for x in t.split()];q=[(nm.get(a,a),b) for (_,a,_),b in zip(ms[l].roles(line),W) if b[0] not in{'small','kind'}]
            h=sum(a in b for a,b in q);r+=h;w+=len(q);g+=h==len(q);c+=1
        print(tag,l,f'слов {r}/{w} строк {g}/{c}')
seen=Counter();group={};M._RUSSIAN_SHOWS=Own()
[M.telling_in_russian(r[0]) for r in B.rows('phrases.tsv')[1:]];print(seen)
L=B.LANGUAGES;score(learn(L),'каждая пара сама по себе',L)
# склейка: пары, которые в других языках выглядят одинаково. Язык проверки в склейке не участвует.
def look(l):
    ms={};prof=defaultdict(Counter);col=B.rows('phrases.tsv')[0].index(l);m=learn([l])[l]
    for row in B.rows('phrases.tsv')[1:]:
        for word,role,_ in m.roles(row[col]):
            if role in seen:
                w=str(word).casefold();i=[x.casefold() for x in M.words(row[col])];j=i.index(w) if w in i else -1
                prof[role][('lead',i[j-1] if l=='en' and j>0 else '')]+=1
                if l!='en':
                    e=w[-2:]; prof[role][('end',e[0].replace('т','д').replace('қ','к').replace('ғ','к').replace('t','d')+'·' if 0 else e)]+=1
    return prof
for held in L:
    group={};P=[look(l) for l in L if l!=held]
    pairs=[]
    for a,b in itertools.combinations(sorted(seen),2):
        s=[]
        for p in P:
            x,y=p[a],p[b];x=Counter({k:v for k,v in x.items() if k[1]});y=Counter({k:v for k,v in y.items() if k[1]})
            if x and y:s.append(sum(min(x[k]/sum(x.values()),y[k]/sum(y.values())) for k in x))
        if s:pairs.append((sum(s)/len(s),a,b))
    par={k:k for k in seen}
    def f(k):
        while par[k]!=k:k=par[k]
        return k
    for s,a,b in sorted(pairs,reverse=True):
        if s>=.4:par[f(a)]=f(b)
    group={k:f(k) for k in seen};print(held,'склеил:',[sorted(k for k in seen if f(k)==r) for r in {f(k) for k in seen} if sum(f(k)==r for k in seen)>1])
    score(learn([held]),'со склейкой',[held])
