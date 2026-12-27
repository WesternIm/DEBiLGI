"""Смысл = что меняется. Настоящие команды людей (SCONE, Long и др. 2016): мир до, фраза, мир после. Языка не знает: слова для него просто номера.
Хранит одну таблицу связей «кусок фразы - кусок перемены»; ждал одну перемену, вышла другая -> связи с верной крепнут, с ошибочной слабеют.
Дано заранее: мир это ряд мест с содержимым, и чем одна картинка может отличаться от другой (убавилось, перетекло, перекрасилось, поменялись, исчезло место, вставили).
Не дано: какое слово про что. Один код на два мира."""
import sys,json,random,math
import numpy as np
from collections import Counter,defaultdict
world,N,mode=sys.argv[1],int(sys.argv[2]),sys.argv[3];FL=sys.argv[4] if len(sys.argv)>4 else 'k';HS=int(sys.argv[5]) if len(sys.argv)>5 else 1
P=__import__('os').environ.get('DEBILGI_LAB','/tmp')+f'/scone/scone/data/{world}/'
# k сочетания запоминает сразу; x сочетание только исключение: учится, когда кусков не хватило, и вполсилы; o смысл места и цвета общий для всех ролей; g слово тратит себя на то, про что оно; u без соседних слов;P=__import__('os').environ.get('DEBILGI_LAB','/tmp')+f'/scone/scone/data/{world}/'
row=lambda s:tuple('' if (c:=x.split(':')[1])=='_' else c for x in s.split()) if s.strip() else ()
def load(p):
    o=[]
    for q in json.load(open(P+p)):
        st=[row(q['initial_env'])]+[row(u['after_env']) for u in q['utterances']];o.append([(st[:k+1],u['instruction'].lower().replace(',',' ').split(),st[k+1]) for k,u in enumerate(q['utterances'])])
    return o
train=load('train_sequences.json')[:N];test=load(('dev' if HS==0 else 'test')+'_sequences.json')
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
        if 'o' in FL and r!='c':g+=['*'+x[1:] for x in g if ':слева' in x or ':справа' in x or ':цвет' in x or 'прошлый' in x]
        f+=g+([k+'|'+x for x in g if x[0]!='*'] if 'k' in FL or 'x' in FL else [])
    if len(ro)==2 and ro[1][0]=='b':f+=[f'пара слева {ro[0][1]}-{ro[1][1]}'] if 0 else []
    return f
C=Counter(w for q in train for _,u,_ in q for w in u);big={w for w,_ in C.most_common(25)}
TI={};
def toks(u,grow):
    o=[];g='^'
    for i,w in enumerate(u):
        o+=[w]+([] if 'u' in FL else [(u[i-1] if i else '^')+' '+w,g+'~'+w])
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
G=None;GR={}
def kindof(f):
    if f[0]=='=':return 'вид'
    if '|' in f:return 'сочетание'
    if ':' not in f:return 'повтор'
    x=f.split(':',1)[1];return next((q for q in('слева','справа','цвет','размер','прошлый','шаге','назад','по счёту') if q in x),'c' if f[0]=='c' else 'прочее')
def gate():
    n=np.zeros((len(FI),len(TI)),np.float32);tot=0;tc=np.zeros(len(TI),np.float32)
    for q in train:
        last=None
        for h,u,a in q:
            c,A,F=options(h,last,True);t=toks(u,True)
            if a in c and not(mode=='прячу' and held(c[a])):
                f=F[A.index(a)];f=[x for x in set(f) if x<n.shape[0]];t=t[t<n.shape[1]];n[np.ix_(f,t)]+=1;tc[t]+=1;tot+=1
            last=prev(c,a,h) if a in c else None
    names=[kindof(f) for f in list(FI)[:n.shape[0]]];ks=sorted(set(names));pf=n.sum(1)*0
    return n,tc,tot,names,ks
def setgate():
    global G
    for q in train:
        last=None
        for h,u,a in q:c,A,F=options(h,last,True);toks(u,True);last=prev(c,a,h) if a in c else None
    n,tc,tot,names,ks=gate();cf=np.zeros(len(names))
    for q in train:
        last=None
        for h,u,a in q:
            c,A,F=options(h,last,False)
            if a in c and not(mode=='прячу' and held(c[a])):cf[list(set(F[A.index(a)]))]+=1
            last=prev(c,a,h) if a in c else None
    pw=(n+cf[:,None]/tot*2)/(tc+2);pf=(cf/tot+1e-6)[:,None];mi=np.where(pw>0,pw*np.log(pw/pf),0);names=np.array(names);G=np.ones_like(n);M={k:np.maximum(mi[names==k].sum(0),0) for k in ks if k not in('сочетание',)};top=np.maximum.reduce(list(M.values()))+1e-6
    for k in M:G[names==k]=(M[k]/top)**2
def best(F,t,M,only=None):
    m=M[:len(FI)][:,t]
    if G is not None and len(t):m=m*G[:len(FI)][:,t] if G.shape[0]>=len(FI) and t.max()<G.shape[1] else m
    z=m.sum(1)
    if only is not None:z=z*only[:len(FI)]
    return int(np.argmax([z[f].sum() for f in F]))
def prev(c,a,h):
    k,ro=c[a];cc=dict(ro).get('c');return (k,ro,cc or (h[-1][ro[0][1]][:1] if ro[0][0]=='a' else None))
HOLD={'alchemy2':lambda k,d:(k=='всё ушло' and d['a']==4) or (k.startswith('убыло') and d['a']==1) or (k=='стало одним' and d['a']==5),'tangrams2':lambda k,d:(k=='место пропало' and d['a']==1) or (k=='поменялись' and {d['a'],d['b']}=={2,4}) or (k=='вставили' and d['p']==0),'alchemy':lambda k,d:(k.startswith('убыло') and d['a']==3) or (k=='стало одним' and d['a']==1) or (k=='перетекло' and d['a']>d['b'] and d['b']==2),'tangrams':lambda k,d:(k=='место пропало' and d['a']==2) or (k=='поменялись' and {d['a'],d['b']}=={0,3})}[world+('2' if HS==2 else '')]
held=lambda x:HOLD(x[0],dict(x[1]))
def live(q,learn,M):
    last=None;r=[]
    for h,u,a in q:
        c,A,F=options(h,last,learn);t=toks(u,learn);g=best(F,t,M) if A and len(t) else 0;ok=bool(A) and A[g]==a;r.append((ok,h,u,a,A[g] if A else None,c,last))
        if learn and a in c and not ok and not(mode=='прячу' and held(c[a])):
            i=A.index(a);plus,minus=Counter(F[i]),Counter(F[g]);plus.subtract(minus)
            conj=CJ();alone=True
            if 'x' in FL:alone=A[best(F,t,M,1-conj)]!=a
            for f,v in plus.items():
                if v:
                    if 'x' in FL and conj[f]:
                        if not alone:continue
                        v=v*.5
                    e=v*(G[f,t] if G is not None else 1);W[f,t]+=e;S[f,t]+=e*step[0]
        step[0]+=1;last=prev(c,a,h) if a in c else None
    return r
_cj=[np.zeros(0)]
def CJ():
    if len(_cj[0])<len(FI):_cj[0]=np.array(['|' in f for f in FI],float)
    return _cj[0]
if 'g' in FL:setgate()
seen=[]
for ep in range(1 if mode=='раз' else 4):
    random.Random(ep).shuffle(train)
    for q in train:seen+=[x[0] for x in live(q,True,W)] if ep==0 else [0]*0 or [live(q,True,W) and 0]
AV=W-S/step[0]

m=lambda v:100*sum(v)/max(1,len(v))
def rank(h,u,last):
    c,A,F=options(h,last,False);t=toks(u,False)
    if not A or not len(t):return c,[(0,h[-1])],0
    M=AV[:len(FI)][:,t]*(G[:len(FI)][:,t] if G is not None and t.max()<G.shape[1] and G.shape[0]>=len(FI) else 1);z=M.sum(1);q=sorted(((float(z[f].sum()),a) for f,a in zip(F,A)),reverse=True,key=lambda x:x[0]);return c,q,(q[0][0]-q[1][0])/(abs(q[0][0])+1e-6) if len(q)>1 else 1
def run(data,ask=None):
    """ask: порог отрыва; ниже него переспрашивает и показывает два варианта. Человек отвечает, если верный среди них."""
    R=[];full=[];asks=[]
    for q in data:
        st=[q[0][0][0]];last=None;good=True;na=0
        for h,u,a in q:
            hh=tuple(st);c,z,mg=rank(hh,u,last);g=z[0][1]
            if ask is not None and mg<ask:
                na+=1
                if a in [x[1] for x in z[:2]]:g=a
            R.append((mg,rank(h,u,None)[1][0][1]==a if 0 else g==a));good&=g==a;last=prev(c,g,hh) if g in c else None;st.append(g)
        full.append(st[-1]==q[-1][2]);asks.append(na)
    return R,full,asks
def one(data):
    o=[]
    for q in data:
        last=None
        for h,u,a in q:
            c,z,mg=rank(h,u,last);o.append((mg,z[0][1]==a,a in [x[1] for x in z[:2]],a in [x[1] for x in z[:3]],h,u,a,z[0][1]));last=prev(c,a,h) if a in c else None
    return o
dev=load('dev_sequences.json');D=one(dev);D.sort(key=lambda x:x[0]);
thr=next((D[k][0] for k in range(0,len(D)-50,10) if m([x[1] for x in D[k:]])>=95),D[-50][0])
T=one(test);sure=[x for x in T if x[0]>=thr];un=[x for x in T if x[0]<thr]
print(world,f'по одной команде: верно {m([x[1] for x in T]):.1f}%, среди двух лучших {m([x[2] for x in T]):.1f}%, трёх {m([x[3] for x in T]):.1f}%')
print(f'порог выбран на пробе. делает сразу {100*len(sure)/len(T):.0f}% команд, из них верно {m([x[1] for x in sure]):.1f}%; переспрашивает {100*len(un)/len(T):.0f}%, там сам был бы прав {m([x[1] for x in un]):.0f}%, верный среди двух {m([x[2] for x in un]):.0f}%')
R,f,_=run(test);print(f'пять команд подряд без поправок, верный конец: {m(f):.1f}%')
R,f,a=run(test,thr);print(f'то же, но переспрашивает: {m(f):.1f}%, вопросов на пять команд {sum(a)/len(a):.2f}')
b=[x for x in sure if not x[1]];random.Random(5).shuffle(b)
for x in b[:7]:print('  уверен и неправ:',x[4][-1],'|',' '.join(x[5]),'| надо',x[6],'| сделал',x[7])
b=un[:];random.Random(5).shuffle(b)
for x in b[:7]:print('  засомневался:',' '.join(x[5]),'|','прав' if x[1] else 'неправ')
