"""Одна формула вместо пяти ручек: «в каком я мире?»
вера(мир) <- [ (1-c)*вера(мир) + c*доля ] * (насколько этот мир ждал то, что вышло), потом поделить на сумму
надежда(ход) = сумма по мирам вера*надежда этого мира;  учится каждый мир в меру веры в него;  один мир всегда пустой, «такого ещё не было».
c, как часто мир меняется, считает сам. Норадреналин = вера ушла к пустому; дежавю = к старому; любопытство = промахи записаны в новый мир;
серотонин и стресс = выбирает по сумме, а не наугад."""
import sys,math,random
sys.path[:0]=[str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/src',str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/scripts/offline',str(__import__('pathlib').Path(__file__).resolve().parent)]
exec(open(str(__import__('pathlib').Path(__file__).resolve().parent)+'/mid.py').read().split('seed=int(sys.argv[1])')[0].split('"""',2)[2])
class T(H):
    """те же ручки, но с дозами: сила встряски, порог, сила забывания, сила любопытства"""
    __slots__=('z',)
    def jolt(s):
        m=s.mood;return 0 if m.n<20 else max(0,min(1,(m.f-m.l-s.z[1])*s.z[0]))
    def hope(s,a,k,d,dice=None):
        if dice is None:return Habits.hope(s,a,k,d)
        h=Habits.hope(s,a,k,d) if s.jolt()>0 else sum(Habits.hope(s,a,k,d,dice) for _ in range(4))/4
        return h*s.z[3]**s.bad.count(d)
    def after(s,a,k,d,ok,sure):
        x=s.z[2]*2;old={q:list(v) for q,v in s.nodes.items()};H.after(s,a,k,d,ok,sure)
        if not ok and s.jolt()>0 and set(old)==set(s.nodes):
            j=s.jolt()
            if all(abs(s.nodes[q][0]-old[q][0]*(1-.5*j))<1e-9 for q in old):
                for q,v in s.nodes.items():v[:]=[y*(1-min(1,x*.5*j)) for y in old[q]]
class F(Habits):
    """wide: судит мир по всему, что узнал из исхода, а не только по выбранному ходу."""
    __slots__=('w','b','c','n','ll','wide','rnd')
    def setup(s,wide,seed): s.w=[Habits(),Habits()];s.b=[.98,.02];s.c,s.n=1.,20.;s.ll=None;s.wide=wide;s.rnd=random.Random(seed);return s
    def hope(s,a,k,d,dice=None):
        h=sum(b*w.hope(a,k,d) for b,w in zip(s.b,s.w));return h+(s.rnd.random()*1e-6 if dice else 0)
    def learn(s,a,k,d,good,share):
        if share<=.02:return
        if s.ll is None:s.ll=[0.]*len(s.w);
        for i,w in enumerate(s.w):
            p=min(.97,max(.03,w.hope(a,k,d)))
            if s.wide:s.ll[i]+=share*math.log(p if good else 1-p)
        s.todo.append((a,k,d,good,share))
    def fade(s,a,k,by):pass
    def judge(s,a,k,d,ok):
        ll=s.ll if s.wide and s.ll else [math.log(min(.97,max(.03,w.hope(a,k,d) if ok else 1-w.hope(a,k,d)))) for w in s.w]
        c=s.c/s.n;K=len(s.w);new=[];sw=0
        for i in range(K):
            far=c*(.5 if i==K-1 else .5/(K-1));e=math.exp(ll[i]);new.append(((1-c)*s.b[i]+far)*e);sw+=far*e*(1-s.b[i])
        z=sum(new);was=s.b[-1]*(1-c)+c*.5;s.b=[x/z for x in new];s.c+=sw/z;s.n+=1
        if s.b[-1]<=was:s.w[-1]=Habits()          # старое объясняет не хуже: новый мир снова пуст
        for q in s.todo:
            for i,(b,w) in enumerate(zip(s.b,s.w)):
                if i<K-1 or s.b[-1]>was:w.learn(*q[:4],q[4]*(b if i<K-1 else 1.))   # если мир новый, то всё, что видел с тех пор, про него
        s.todo=[];s.ll=None
        if s.b[-1]>max(s.b[:-1]):
            s.w.append(Habits());s.b=[x*.99 for x in s.b]+[.01]
            if len(s.w)>9:
                j=min(range(len(s.w)-1),key=lambda i:s.b[i]*1e6+sum(sum(v) for v in s.w[i].nodes.values()));del s.w[j],s.b[j];z=sum(s.b);s.b=[x/z for x in s.b]
class FF(F):
    __slots__=('todo',)
class Q(H):
    """Одно число q: вера, что мир сменился. Оно и есть доза всего: q <- c + (1-c)q, умножить на «как это объяснил бы новый мир» против «как старый».
    забыть старое на q; штраф ходу, на котором обжёгся, (1-q); искать старый мир, когда q растёт. c считает сам."""
    __slots__=('q','c','n','top')
    def hope(s,a,k,d,dice=None):
        if dice is None:return Habits.hope(s,a,k,d)
        h=sum(Habits.hope(s,a,k,d,dice) for _ in range(4))/4 if s.q<.5 else Habits.hope(s,a,k,d)
        for e,x in s.bad:
            if e==d:h*=1-x
        return h
    def before(s,a,k,d,ok):
        p=min(.97,max(.03,Habits.hope(s,a,k,d)));p=p if ok else 1-p;c=s.c/s.n
        q=c+(1-c)*s.q;q=q*.5/(q*.5+(1-q)*p);s.c+=(q>.5 and s.q<=.5);s.n+=1;s.q=q
    def after(s,a,k,d,ok,sure):
        q=s.q;s.bad=[(e,x) for e,x in s.bad if not(ok and e==d)]
        s.bad=[(e,x*.8) for e,x in s.bad if x>.05]+([] if ok else [(d,q)])
        s.last=(s.last+[(a,k,d,ok)])[-5:];s.run=s.run+1 if ok else 0
        if s.run>=8:s.worlds[d]={z:list(v) for z,v in s.nodes.items()}
        if not ok:
            ll=lambda h:sum(math.log(min(.97,max(.03,Habits.hope(h,x,y,z) if o else 1-Habits.hope(h,x,y,z)))) for x,y,z,o in s.last)
            now=ll(s);w=[(ll(Habits(v)),z) for z,v in s.worlds.items() if z!=d]
            if q>.5 and w and max(w)[0]>now:s.nodes={z:list(v) for z,v in s.worlds[max(w)[1]].items()};s.last=s.last[-2:];s.q=s.c/s.n;return
            if q>.5:
                for v in s.nodes.values():v[:]=[x*(1-q) for x in v]
                s.q*=1-q
class Two(Habits):
    """Трезвый и под дозой учатся рядом на одном и том же. Ходит тот, кто в последнее время точнее предсказывал исход."""
    __slots__=('x','e','t')
    def who(s):return s.x[s.e[1]>s.e[0]]
    def hope(s,a,k,d,dice=None):return s.who().hope(a,k,d,dice)
    def learn(s,a,k,d,g,sh):
        for h in s.x:h.learn(a,k,d,g,sh)
    def fade(s,a,k,by):
        for h in s.x:h.fade(a,k,by)
    def before(s,a,k,d,ok):
        for i,h in enumerate(s.x):
            p=min(.97,max(.03,Habits.hope(h,a,k,d)));s.e[i]+=(math.log(p if ok else 1-p)-s.e[i])/s.t
    def after(s,a,k,d,ok,sure):
        for h in s.x:h.after(a,k,d,ok,sure)
class Flock(Habits):
    """Стайка доз: трезвый и несколько под разными дозами. Громкость голоса = насколько точно предсказывал в последнее время (старое забывается).
    evo: раз в 30 исходов самый неточный (кроме трезвого) уступает место потомку лучшего с чуть другой дозой. Начальные дозы случайны."""
    __slots__=('x','e','t','evo','n','r','z')
    def w(s):
        m=max(s.e);v=[math.exp(q-m) for q in s.e];z=sum(v);return [q/z for q in v]
    def hope(s,a,k,d,dice=None):return sum(w*h.hope(a,k,d,dice) for w,h in zip(s.w(),s.x) if w>.01)
    def learn(s,a,k,d,g,sh):
        for h in s.x:h.learn(a,k,d,g,sh)
    def fade(s,a,k,by):
        for h in s.x:h.fade(a,k,by)
    def before(s,a,k,d,ok):
        for i,h in enumerate(s.x):
            p=min(.97,max(.03,Habits.hope(h,a,k,d)));s.e[i]=s.e[i]*(1-1/s.t)+math.log(p if ok else 1-p)
    def after(s,a,k,d,ok,sure):
        for h in s.x:h.after(a,k,d,ok,sure)
        s.n+=1
        if s.evo and s.n%30==0:
            j=min(range(1,len(s.x)),key=lambda i:s.e[i]);b=max(range(len(s.x)),key=lambda i:s.e[i])
            if j!=b:
                z=s.x[b].z if b else dose(s.r);z=mut(z,s.r);h=copy.deepcopy(s.x[b]) if b else make('д'+json.dumps(z),0)
                h.z=z;h.mood.a=1/z[4]
                if not b:h.nodes={q:list(v) for q,v in s.x[0].nodes.items()}
                s.x[j]=h;s.e[j]=s.e[b]-.5
class Sleepy(Habits):
    """Сон: раз в 10 исходов заново переживает запомненное (как половину новых случаев). fresh: только то, что видел после последнего крупного провала."""
    __slots__=('x','mem','n','fresh','run')
    def hope(s,a,k,d,dice=None):return s.x.hope(a,k,d,dice)
    def learn(s,a,k,d,g,sh):
        s.x.learn(a,k,d,g,sh)
        if sh>.02:s.mem=(s.mem+[(a,k,d,g,sh)])[-240:]
    def fade(s,a,k,by):s.x.fade(a,k,by)
    def after(s,a,k,d,ok,sure):
        s.x.after(a,k,d,ok,sure);s.n+=1;s.run=(s.run+[ok])[-6:]
        if s.fresh and len(s.run)==6 and sum(s.run)<=1:s.mem=s.mem[-24:]
        if s.n%10==0:
            for q in s.mem:s.x.learn(*q[:4],q[4]*.5*min(1,60/len(s.mem)))
def dose(r):return [r.uniform(1,8),r.uniform(0,.3),r.uniform(0,1),r.uniform(.05,1),r.uniform(3,12)]
def mut(z,r):
    f=lambda v,l,h:min(h,max(l,v*math.exp(r.gauss(0,.35))));return [f(z[0],.5,10),f(max(z[1],.02),0,.5),f(max(z[2],.03),0,1),f(z[3],.03,1),f(z[4],2,20)]
def make(kind,seed):
    if kind[:3]=='сон':
        h=Sleepy();_,w,b=kind.split(' ');h.x=make(b,seed);h.mem=[];h.n=0;h.fresh=w=='свежее';h.run=[];return h
    if kind[:2]=='ст':
        r=random.Random(seed+5);h=Flock();h.x=[make('сейчас',seed)]+[make('д'+json.dumps(dose(r)),seed) for _ in range(6)];h.e=[0.]*7;h.t=40;h.evo=kind=='стая+отбор';h.n=0;h.r=r;return h
    if kind=='сам':h=Two();h.x=[make('сейчас',seed),make('д[3,0.12,0.8,0.3,3]',seed)];h.e=[0.,0.];h.t=40;return h
    if kind=='доза=q':h=Q();h.q,h.c,h.n=.03,.6,20.;h.mood=Mood(6,60);h.on,h.A,h.L,h.M=1,0,1,1;h.bad,h.last,h.worlds,h.run=[],[],{},0;return h
    if kind[0]=='ф':h=FF().setup(kind=='фвсё',seed);h.todo=[];return h
    if kind[0]=='д':h=T();h.z=json.loads(kind[1:]);h.on,h.A,h.L,h.M=1,0,1,1;h.mood=Mood(h.z[4],60);h.bad,h.last,h.worlds,h.run=[],[],{},0;return h
    h=H();h.on,h.A,h.L,h.M={'сейчас':(0,0,0,0),'ручки':(1,0,1,1)}[kind];h.mood=Mood(6,60);h.bad,h.last,h.worlds,h.run=[],[],{},0;return h
def told(h,a,k,d,ok,sure): h.judge(a,k,d,ok) if isinstance(h,F) else h.after(a,k,d,ok,sure)
KIND=['сейчас','ручки','сон всё сейчас','сон свежее сейчас','сон всё ручки','сон свежее ручки']
if len(sys.argv)>3:
    if sys.argv[3]=='dev':
        r_=random.Random(8);KIND+=['д'+json.dumps([r_.choice((1.5,3,6)),r_.choice((0,.06,.12,.2)),r_.choice((.25,.5,.8,1)),r_.choice((.1,.3,.6)),r_.choice((3,6,10))]) for _ in range(24)]
    else:KIND+=[sys.argv[3]]
def cups(seed,G=25):
    A=[Player(habits=make(q,seed)) for q in KIND];eye=Player();dice=[random.Random(seed*77) for _ in A];res=[[] for _ in A];R=random.Random(seed)
    W=[('',dict(kind='pit',pace=9,cups=4)),('',dict(pace=9,cups=4)),('most',dict(pace=9,cups=4,swaps=6)),('left',dict(pace=9,cups=4,swaps=6))];R.shuffle(W)
    plan=[('',dict(STEPS[i*5//40])) for i in range(40)]+[w for w in W+W for _ in range(G)];s=seed*100000
    for rule,kw in plan:
        while 1:
            s+=1;g=Ruled(rule,seed=s,**kw) if rule else Round(seed=s,**kw)
            if not rule or g.clear:break
        eye.begin()
        for f in g.show():eye.watch(f)
        st=g.dice.getstate()
        for i,p in enumerate(A):
            p.sight=eye.sight;g.dice.setstate(st);c=p.choose(dice[i]);_,a,k=p._before;sure=0;ok,op=g.answer(c.x,c.y);isinstance(p.habits,(Q,Two,Flock)) and p.habits.before(a,k,c.deed,ok);p.learn(ok,op);told(p.habits,a,k,c.deed,ok,sure);res[i].append(int(ok))
    return res,40,G
def pend(seed,G=39):
    """Маятник: ход называется местом карты в руке, соперник молча меняет манеру. Исход: взял ли взятку."""
    from debilgi.games.pendulum import Pendulum
    g=Pendulum(2);D={'низ':0,'ниже':.25,'середина':.5,'выше':.75,'верх':1};R=random.Random(seed);card=lambda h,d:h[round(D[d]*(len(h)-1))]
    styles=[{p:R.choice(list(D)) for p in range(3)} for _ in range(4)];out=[]
    for i,q in enumerate(KIND):
        h=make(q,seed);r=[];E=random.Random(seed*31);dc=random.Random(seed*7+i);st=None
        for n in range(39+8*G):
            sty=styles[0] if n<39 else styles[(n-39)//G%4]
            if st is None or g.end(st) is not None or not g.choosers(st):st=g.start(E)
            a=str(st.phase);d=max(D,key=lambda d:h.hope(a,'',d,dc));sure=0;pt=st.points
            st=g.after(st,{0:card(st.hands[0],d),1:card(st.hands[1],sty[st.phase])},E)
            if st.laid:st=g.after(st,{w:False for w in g.choosers(st)},E)
            ok=st.points[0]-pt[0]>0 and st.points[1]==pt[1] if any(st.hands) else st.points[0]-pt[0]>st.points[1]-pt[1]
            isinstance(h,(Q,Two,Flock)) and h.before(a,'',d,ok);h.learn(a,'',d,ok,1.);told(h,a,'',d,ok,sure);r.append(int(ok))
        out.append(r)
    return out,39,G
if __name__=='__main__':
    seed=int(sys.argv[2]);res,O,G=(cups if sys.argv[1]=='cups' else pend)(seed);m=lambda v:sum(v)/len(v)
    for q,r in zip(KIND,res):
        b=[r[O+G*k:O+G*(k+1)] for k in range(8)];print(json.dumps([seed,q,m(r[O:]),m([m(x[:8]) for x in b[:4]]),m([m(x[:8]) for x in b[4:]]),m([m(x[-8:]) for x in b])],ensure_ascii=False))
