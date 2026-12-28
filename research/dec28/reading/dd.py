import sys
a=sys.argv[:];sys.argv=['x','0','1','0'];exec(open('/tmp/s/rd.py').read());sys.argv=a
import glob
k,n=map(int,sys.argv[1:3]);R=[json.loads(l) for f in sorted(glob.glob('/tmp/s/rd-?.txt')) for l in open(f)];R=sorted((x for x in R if x['r']==[] and x['v']),key=lambda x:len(x['s']))[k::n]
for x in R:
    s=x['s'];T=re.findall(r'\s*(?:[^\W_]+(?:[-’\'][^\W_]+)*|[^\w\s]|_)',s);W=[i for i,t in enumerate(T) if re.search(r'\w',t)];one=[]
    j=lambda drop:re.sub(r'\s+([,.;:!?)])',r'\1',re.sub(r'\s+',' ',''.join(t for i,t in enumerate(T) if i not in drop))).strip()
    for i,t in enumerate(T[:-1]):
        r=rd(j({i}))
        if r and r[0] and isinstance(r[0],list) or r and isinstance(r[0],tuple):one.append((t.strip(),M.parse(t.strip().lower())[0].tag.POS if re.search(r'\w',t) else 'ЗНАК',r[0]))
    span=None
    if not one:
        cuts=[-1]+[i for i,t in enumerate(T) if t.strip() in list(',;:()—–"«»“”')]+[len(T)-1]
        L=sorted({(b-a_,a_,b) for u,a_ in enumerate(cuts) for b in cuts[u+1:]})
        for _,a_,b in L:
            if a_==-1 and b==len(T)-1:continue
            r=rd(j(set(range(a_+1,b+1))))
            if r and not str(r[0]).startswith('ERR'):span=(''.join(T[a_+1:b+1]).strip(),r[0]);break
    print(json.dumps(dict(s=s,one=one,span=span,v=x['v']),ensure_ascii=False),flush=True)
