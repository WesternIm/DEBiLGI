"""Смысл = что меняется. Настоящие команды людей (SCONE, Long и др. 2016): мир до, фраза, мир после. Языка не знает: слова для него просто номера.
Хранит одну таблицу связей «кусок фразы - кусок перемены»; ждал одну перемену, вышла другая -> связи с верной крепнут, с ошибочной слабеют.
Дано заранее: мир это ряд мест с содержимым, и чем одна картинка может отличаться от другой (убавилось, перетекло, перекрасилось, поменялись, исчезло место, вставили).
Не дано: какое слово про что. Один код на два мира."""
import sys,json,random,math
import numpy as np
from collections import Counter,defaultdict
world,N,mode=sys.argv[1],int(sys.argv[2]),sys.argv[3];P=__import__('os').environ.get('DEBILGI_LAB','/tmp')+f'/scone/scone/data/{world}/'
row=lambda s:tuple('' if (c:=x.split(':')[1])=='_' else c for x in s.split()) if s.strip() else ()
def load(p):
    o=[]
    for q in json.load(open(P+p)):
        st=[row(q['initial_env'])]+[row(u['after_env']) for u in q['utterances']];o.append([(st[:k+1],u['instruction'].lower().replace(',',' ').split(),st[k+1]) for k,u in enumerate(q['utterances'])])
    return o
train=load('train_sequences.json')[:N];test=load('test_sequences.json')
LET=sorted({c for q in train for h,_,a in q for x in a+h[0] for c in x})
def cands(b,sg):
    """всё, во что мир мог бы превратиться одним шагом: (вид перемены, роли, после)"""
    o={};n=len(b);r=lambda i,v:b[:i]+(v,)+b[i+1:]
    def put(a,k,ro):
        if a!=b and a not in o:o[a]=(k,ro)
    for i,x in enumerate(b):
        if x:
            put(b[:i]+b[i+1:],'место пропало',(('a',i),)) if sg else None
            put(r(i,''),'всё ушло',(('a',i),))
            for k in range(1,len(x)):put(r(i,x[:-k]),f'убыло {k}',(('a',i),))
            if len(x)>=1:
                for c in LET:put(r(i,c*len(x)),'стало одним',(('a',i),('c',c)))
        for j,y in enumerate(b):
            if i!=j and x:
                put(r(i,'')[:j]+(y+x,)+r(i,'')[j+1:],'перетекло',(('a',i),('b',j)))
                if y and i<j:put(tuple(y if k==i else x if k==j else z for k,z in enumerate(b)),'поменялись',(('a',i),('b',j)))
    if sg:
        for p in range(n+1):
            for c in LET:put(b[:p]+(c,)+b[p:],'вставили',(('p',p),('c',c)))
    return o
SG=world=='tangrams'
def feats(h,k,ro,last):
    b=h[-1];n=len(b);f=['='+k,'как в прошлый раз' if last and last[0]==k else 'иначе']
    for r,v in ro:
        g=[]
        if r=='c':
            g+=[f'c:{v}']
            for s in range(1,len(h)):
                gone=set(''.join(h[s-1]))-set(''.join(h[s]))
                if v in gone:g+=[f'c:пропал на шаге {s}',f'c:пропал {len(h)-s} назад']
            if last and v==last[2]:g+=['c:прошлый']
        else:
            g+=[f'{r}:слева {v}',f'{r}:справа {n-1-v}']
            if r!='p':
                x=b[v];g+=[f'{r}:цвет {c}' for c in set(x)] or [f'{r}:пусто'];g+=[f'{r}:размер {len(x)}'];g+=[f'{r}:один цвет'] if len(set(x))==1 else [f'{r}:смесь'] if x else []
                same=[i for i,y in enumerate(b) if y and x and y[-1]==x[-1]]
                if len(same)>1:g+=[f'{r}:такой же по счёту {same.index(v)}']
                if x and sum(bool(y) for y in b)==1:g+=[f'{r}:единственный']
            if last:g+=[f'{r}:где прошлый {q}' for q,w in last[1] if q!='c' and w==v]
        f+=g+[k+'|'+x for x in g]
    if len(ro)==2 and ro[1][0]=='b':f+=[f'пара слева {ro[0][1]}-{ro[1][1]}'] if 0 else []
    return f
C=Counter(w for q in train for _,u,_ in q for w in u);big={w for w,_ in C.most_common(25)}
TI={};
def toks(u,grow):
    o=[];g='^'
    for i,w in enumerate(u):
        o+=[w,(u[i-1] if i else '^')+' '+w,g+'~'+w]
        if w in big:g=w
    r=[]
    for t in o:
        if t not in TI and grow and len(TI)<60000:TI[t]=len(TI)
        if t in TI:r.append(TI[t])
    return np.array(sorted(set(r)),int)
FI={};fid=lambda x,g:FI.setdefault(x,len(FI)) if g else FI.get(x,-1)
W=np.zeros((1500,60000),np.float32);S=np.zeros_like(W);step=[1]
def options(h,last,grow):
    c=cands(h[-1],SG);A=list(c);F=[[j for x in feats(h,*c[a],last) if (j:=fid(x,grow))>=0] for a in A];return c,A,F
def best(F,t,M):
    z=M[:len(FI)][:,t].sum(1);return int(np.argmax([z[f].sum() for f in F]))
def prev(c,a,h):
    k,ro=c[a];cc=dict(ro).get('c');return (k,ro,cc or (h[-1][ro[0][1]][:1] if ro[0][0]=='a' else None))
HOLD={'alchemy':lambda k,d:(k.startswith('убыло') and d['a']==3) or (k=='стало одним' and d['a']==1) or (k=='перетекло' and d['a']>d['b'] and d['b']==2),'tangrams':lambda k,d:(k=='место пропало' and d['a']==2) or (k=='поменялись' and {d['a'],d['b']}=={0,3})}[world]
held=lambda x:HOLD(x[0],dict(x[1]))
def live(q,learn,M):
    last=None;r=[]
    for h,u,a in q:
        c,A,F=options(h,last,learn);t=toks(u,learn);g=best(F,t,M) if A and len(t) else 0;ok=bool(A) and A[g]==a;r.append((ok,h,u,a,A[g] if A else None,c,last))
        if learn and a in c and not ok and not(mode=='прячу' and held(c[a])):
            i=A.index(a);plus,minus=Counter(F[i]),Counter(F[g]);plus.subtract(minus)
            for f,v in plus.items():
                if v:W[f,t]+=v;S[f,t]+=v*step[0]
        step[0]+=1;last=prev(c,a,h) if a in c else None
    return r
seen=[]
for ep in range(1 if mode=='раз' else 4):
    random.Random(ep).shuffle(train)
    for q in train:seen+=[x[0] for x in live(q,True,W)] if ep==0 else [0]*0 or [live(q,True,W) and 0]
AV=W-S/step[0]
sig=lambda c,a,h:(c[a][0],tuple((r,v) if r=='c' else (r,v,h[-1][v] if r!='p' and v<len(h[-1]) else '') for r,v in c[a][1]))
combo=set();sent=set();near=defaultdict(Counter)
for q in train:
    for h,u,a in q:
        c=cands(h[-1],SG);sent.add(' '.join(u))
        if a in c:
            k,ro=c[a];combo.add((k,ro));near[' '.join(u)][(k,ro)]+=1
R=[x for q in test for x in live(q,False,AV)]
m=lambda v:100*sum(v)/max(1,len(v));D={'все':R,'фраза новая':[x for x in R if ' '.join(x[2]) not in sent],'спрятанные сочетания':[x for x in R if x[3] in x[5] and held(x[5][x[3]])]}
print(world,'историй',len(train),'слов',len(C),'| одним шагом описывается',f'{m([x[3] in x[5] for x in R]):.0f}%','| наугад',f'{100*np.mean([1/max(1,len(x[5])) for x in R[:800]]):.1f}%')
for k,v in D.items():
    mem=[]
    for x in v:
        z=near.get(' '.join(x[2]));mem.append(bool(z) and x[5].get(x[3])==z.most_common(1)[0][0])
    print(f'  {k}: n={len(v)} понял {m([x[0] for x in v]):.1f}% | зубрёжка фраз {m(mem):.1f}%')
print('  по видам:',{k:f'{m(v):.0f}% из {len(v)}' for k,v in sorted(((k,[x[0] for x in R if x[3] in x[5] and x[5][x[3]][0]==k]) for k in {x[5][x[3]][0] for x in R if x[3] in x[5]}),key=lambda z:-len(z[1]))})
if mode=='да':
    iv={i:t for t,i in TI.items()};fv={i:f for f,i in FI.items()}
    for f in ['=всё ушло','=перетекло','=стало одним','=место пропало','=поменялись','=вставили','a:слева 0','a:слева 2','a:справа 0','a:цвет g','a:цвет r','a:где прошлый b']:
        if f in FI:
            z=AV[FI[f]].copy();ok=np.array([i for i in range(len(TI)) if ' ' not in iv[i] and '~' not in iv[i]]);print('  ',f,'<-',[iv[i] for i in ok[np.argsort(-z[ok])[:6]]])
    b=[x for x in R if not x[0]];random.Random(3).shuffle(b)
    for x in b[:9]:print('   промах:',x[1][-1],'|',' '.join(x[2]),'| надо',x[3],'| сделал',x[4])
