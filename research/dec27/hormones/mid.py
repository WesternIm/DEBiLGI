"""Промежуточные гормоны поверх Н+С+К, настоящий Player бота. А: ошибка весит тем больше, чем увереннее был. Л: после встряски не берёт то, на чём только что обжёгся.
М: помнит миры, где всё получалось, и возвращает привычки, если они лучше объясняют последние исходы. Миры идут по два круга."""
import sys,json,random,math,itertools,copy
sys.path[:0]=[str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/src',str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/scripts/offline',str(__import__('pathlib').Path(__file__).resolve().parent)]
from play_bench import Ruled,Round,STEPS
from debilgi.play.player import Player
from debilgi.play.habits import Habits
from brain import Mood
class H(Habits):
    __slots__=('on','A','L','M','mood','bad','last','worlds','run')
    def jolt(s):
        m=s.mood;return 0 if m.n<20 else max(0,min(1,(m.f-m.l-.12)*3))
    def hope(s,a,k,d,dice=None):
        if dice is None or not s.on:return Habits.hope(s,a,k,d,dice)
        h=Habits.hope(s,a,k,d) if s.jolt()>0 else sum(Habits.hope(s,a,k,d,dice) for _ in range(4))/4
        return h*.3**s.bad.count(d) if s.L else h
    def after(s,a,k,d,ok,sure):
        if not s.on:return
        s.mood.feel((not ok)*(min(1.5,sure*1.5) if s.A else 1))
        j=s.jolt()
        if s.L: s.bad=[] if ok else (s.bad+[d])[-6:]
        s.last=(s.last+[(a,k,d,ok)])[-5:]
        if s.M:
            s.run=s.run+1 if ok else 0
            if s.run>=8: s.worlds[d]={q:list(v) for q,v in s.nodes.items()}
            if not ok and s.worlds:
                ll=lambda h:sum(math.log(min(.97,max(.03,Habits.hope(h,x,y,z) if o else 1-Habits.hope(h,x,y,z)))) for x,y,z,o in s.last)
                now=ll(s);c=[(ll(Habits(w)),q) for q,w in s.worlds.items() if q!=d]
                if c and max(c)[0]>now+1:
                    s.nodes={q:list(v) for q,v in s.worlds[max(c)[1]].items()};s.last=s.last[-2:];return
        if not ok and j>0:
            for v in s.nodes.values():v[:]=[x*(1-.5*j) for x in v]
seed=int(sys.argv[1]);G=25;Q=[(0,0,0,0)]+[(1,)+q for q in itertools.product((0,1),repeat=3)];A=[]
for q in Q:
    h=H();h.on,h.A,h.L,h.M=q;h.mood=Mood(6,60);h.bad,h.last,h.worlds,h.run=[],[],{},0;A.append(Player(habits=h))
eye=Player();dice=[random.Random(seed*77) for _ in A];res=[[] for _ in A];R=random.Random(seed)
W=[('',dict(kind='pit',pace=9,cups=4)),('',dict(pace=9,cups=4)),('most',dict(pace=9,cups=4,swaps=6)),('left',dict(pace=9,cups=4,swaps=6))];R.shuffle(W)
plan=[('',dict(STEPS[i*5//40])) for i in range(40)]
for w in W+W:plan+=[w]*G
s=seed*100000
for rule,kw in plan:
    while 1:
        s+=1;g=Ruled(rule,seed=s,**kw) if rule else Round(seed=s,**kw)
        if not rule or g.clear:break
    eye.begin()
    for f in g.show():eye.watch(f)
    st=g.dice.getstate()
    for i,p in enumerate(A):
        p.sight=eye.sight;g.dice.setstate(st);c=p.choose(dice[i]);_,a,k=p._before;sure=Habits.hope(p.habits,a,k,c.deed);ok,op=g.answer(c.x,c.y);p.learn(ok,op);p.habits.after(a,k,c.deed,ok,sure);res[i].append(int(ok))
m=lambda v:sum(v)/len(v)
for q,r in zip(Q,res):
    b=[r[40+G*k:40+G*(k+1)] for k in range(8)];print(json.dumps([seed,''.join(map(str,q)),m(r[40:]),m([m(x[:8]) for x in b[:4]]),m([m(x[:8]) for x in b[4:]]),m([m(x[-8:]) for x in b])]))
