"""Четыре ручки, 16 комбинаций, один мозг на две стены. Ждал -> получил -> сравнил.
Д дофамин: учится на разнице с ожиданием всегда (без него 1/n: чем больше видел, тем меньше учится).
Н норадреналин: недавние промахи чаще обычных -> мир сменился, учится резче.
С серотонин: варианты почти равны -> не хватает первое; в тексте молчит, если сам видел, что при таком отрыве чаще врёт; в игре думает на ход дальше.
К стресс: промахов больше обычного -> нового не пробует, верит только самому проверенному.
"""
import sys,glob,random,itertools,math
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/research/dec27/address')
class Mood:
    def __init__(s,f,l): s.f=s.l=None;s.a,s.b=1/f,1/l;s.n=0
    def feel(s,miss):
        s.n+=1
        if s.f is None:s.f=s.l=miss
        s.f+=max(s.a,1/s.n)*(miss-s.f);s.l+=max(s.b,1/s.n)*(miss-s.l)
    def jolt(s): return 0 if not s.l or s.n<50 else max(0,min(1,(s.f/s.l-1.15)*2))
def rate(n,D,N,m,a): return max(1/(n+1),a if D else 0,.5*m.jolt() if N else 0)
LV=5
def text(stream,D,N,a,opened=None,feed='нет'):
    """Угадывает следующую букву. Возвращает по каждому (К,С) список очков: +1 верно, -1 соврал, 0 промолчал."""
    P=[{} for _ in range(LV+1)];T=[.5]*(LV+1);tn=[0]*(LV+1);m=Mood(150,5000);B={k:[[.5,0] for _ in range(11)] for k in(0,1)};out={(k,s):[] for k in(0,1) for s in(0,1)}
    for i,y in enumerate(stream):
        L=[]
        for k in range(LV+1):
            if k<=i:
                e=P[k].get(stream[i-k:i])
                if e: L.append((k,e))
        g={}
        for K in(0,1):
            use=L
            if K and m.jolt()>0 and L: use=[max(L,key=lambda x:T[x[0]])]
            v={}
            for k,e in use:
                w=T[k]**4
                for o,p in e[0].items(): v[o]=v.get(o,0)+w*p
            if v:
                z=sum(v.values());q=sorted(v.items(),key=lambda x:-x[1])[:2];mg=(q[0][1]-(q[1][1] if len(q)>1 else 0))/z;b=min(10,int(mg*10));g[K]=(q[0][0],b)
            else: g[K]=(None,0)
            r=1 if g[K][0]==y else -1;out[K,0].append(r);out[K,1].append(r if B[K][b if v else 0][0]>.5 else 0)
        see=opened is None or opened(i)
        if see:
            for K in(0,1):
                c=B[K][g[K][1]];c[1]+=1;c[0]+=rate(c[1],D,N,m,a/10)*((g[K][0]==y)-c[0])
            for k,e in L:
                h=max(e[0],key=e[0].get)==y;tn[k]+=1;T[k]+=rate(tn[k],D,N,m,a/10)*(h-T[k])
            m.feel(g[0][0]!=y);t=y;w=1
        elif feed=='да': t=g[0][0];w=1
        else: continue
        if t is None: continue
        for k in range(LV+1):
            if k<=i:
                e=P[k].setdefault(stream[i-k:i],[{},0]);r=rate(e[1],D,N,m,a);e[1]+=1;d=e[0]
                for o in list(d):
                    d[o]*=1-r
                    if d[o]<1e-3: del d[o]
                d[t]=d.get(t,0)+r
    return out
W=[(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
line=lambda b,p:any(all(b[i]==p for i in w) for w in W)
def game(D,N,S,K,a,seed,G):
    """Крестики-нолики. Правил не знает: видит доску и итог. Правила переворачиваются: три в ряд то победа, то проигрыш."""
    R=random.Random(seed);V={};m=Mood(25,600);out=[]
    val=lambda s:V.get(s,(0,0))[0]
    put=lambda b,i,p:b[:i]+p+b[i+1:]
    for g in range(3*G):
        flip=(g//G)==1;b='.'*9;turn=R.random()<.5;hist=[];res=0
        while '.' in b:
            fr=[i for i in range(9) if b[i]=='.']
            if turn:
                eps=.1*(1-(m.jolt() if K else 0))
                if R.random()<eps:i=R.choice(fr)
                else:
                    c=[(val(put(b,i,'x')),R.random(),i) for i in fr];c.sort(reverse=True);i=c[0][2]
                    if S and len(c)>1 and c[0][0]-c[1][0]<.1:
                        top=[x for x in c if c[0][0]-x[0]<.1];best=None
                        for v,r,j in top:
                            n=put(b,j,'x');q=v
                            if (n,) not in V:
                                rep=[max([val(put(put(n,o,'o'),z,'x')) for z in fr if z not in(j,o)],default=val(put(n,o,'o'))) for o in fr if o!=j]
                                if rep:q=.5*v+.5*sum(rep)/len(rep)
                            if best is None or (q,r)>best[0]:best=((q,r),j)
                        i=best[1]
                b=put(b,i,'x');hist.append(b)
                if line(b,'x'):res=-1 if flip else 1;break
            else:
                w=[i for i in fr if line(put(b,i,'o'),'o')]
                if flip:w=[i for i in fr if i not in w]
                b=put(b,R.choice(w or fr),'o')
                if line(b,'o'):res=1 if flip else -1;hist.append(b);break
            turn=not turn
        m.feel((1-res)/2)
        for s in hist:
            v,n=V.get(s,(0,0));V[s]=(v+rate(n,D,N,m,a)*(res-v),n+1)
        out.append(res)
    return out
def corpus(lang,seed,n):
    from tree import sents
    U=__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/ud/';f={'en':'UD_English-EWT/*train.conllu','tr':'UD_Turkish-BOUN/*train.conllu','ru':'UD_Russian-Taiga/*train-a.conllu','kk':'UD_Kazakh-KTB/*test.conllu'}[lang]
    S=[' '.join(w[0] for w in s) for p in sorted(glob.glob(U+f)) for s in sents([p])];random.Random(seed).shuffle(S);return (' '.join(S))[:n]
