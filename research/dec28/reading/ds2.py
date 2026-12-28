import json,glob,random,collections as C
R=[json.loads(l) for f in glob.glob('/tmp/s/dd-?.txt') for l in open(f)];n=len(R);print(n,'одним',sum(bool(x['one']) for x in R),'куском',sum(bool(x['span']) for x in R),'ничем',sum(not x['one'] and not x['span'] for x in R))
F=lambda t:(t[0],tuple(sorted((a,b) for a,b in t[1] if a!='unread')))
out=[]
for x in R:
    c=C.Counter(F(o[2]) for o in x['one'])
    core=C.Counter()
    for o in x['one']:
        d=dict(o[2][1]);core[o[2][0],d.get('subject')]+=1
    if core:
        (p,s),m=core.most_common(1)[0];best=max((o[2] for o in x['one'] if o[2][0]==p and dict(o[2][1]).get('subject')==s),key=lambda t:len(t[1]));out.append((m,x['s'],best))
print('сошлись хотя бы два чтения',sum(o[0]>1 for o in out),'из',len(out))
random.Random(3).shuffle(out)
for m,s,b in out[:44]:print(m,s[:230],'\n    ',b[0],b[1][:6])
