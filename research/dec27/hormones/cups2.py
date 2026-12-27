"""Гормоны на настоящих играх DEBiLGI: напёрстки (debilgi.play.player, debilgi.games.follow), код бота не меняется, ручки надеты сверху.
Одну и ту же партию видят все комбинации, глаза у них общие, разные только привычки. После школы правила меняются трижды без предупреждения.
П: то, что в боте уже есть (сам замечает, что мир сменился, и забывает старое). Д,Н,С,К как в brain.py."""
import sys,json,random,itertools,copy
sys.path[:0]=[str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/src',str(__import__('pathlib').Path(__file__).resolve().parents[3])+'/scripts/offline',str(__import__('pathlib').Path(__file__).resolve().parent)]
from play_bench import Ruled,Round,STEPS
from debilgi.play.player import Player
from debilgi.play.habits import Habits
from brain import Mood
class H(Habits):
    __slots__=('D','S','K','P','mood')
    def hope(s,a,k,d,dice=None):
        if dice is None: return Habits.hope(s,a,k,d)
        if s.K==2 or s.K and s.jolt()>0: return Habits.hope(s,a,k,d)
        n=4 if s.S else 1
        return sum(Habits.hope(s,a,k,d,dice) for _ in range(n))/n
    def jolt(s):
        m=s.mood;return 0 if m.n<20 else max(0,min(1,(m.f-m.l-.12)*3))
    def learn(s,a,k,d,good,share):
        if s.D: share*=2*abs(good-Habits.hope(s,a,k,d))
        Habits.learn(s,a,k,d,good,share)
    def fade(s,a,k,by):
        if s.P: Habits.fade(s,a,k,by)
def arm(P,D,N,S,K):
    h=H();h.P,h.D,h.S,h.K=P,D,S,K;h.mood=Mood(6,60);p=Player(habits=h);p.N=N if hasattr(p,'__dict__') else None;return p
seed=int(sys.argv[1]);G=int(sys.argv[2]) if len(sys.argv)>2 else 40
Q=[(1,0,0,0,0),(1,0,0,1,1),(1,0,1,1,1),(1,0,0,0,2)];A=[]
for q in Q:
    h=H();h.P,h.D,h.S,h.K=q[0],q[1],q[3],q[4];h.mood=Mood(6,60);A.append(Player(habits=h))
eye=Player();dice=[random.Random(seed*77) for _ in A];res=[[] for _ in A]
plan=[('',dict(STEPS[i*5//60])) for i in range(60)]
worlds=[('',dict(kind='pit',pace=9,cups=4)),('',dict(pace=9,cups=4)),('most',dict(pace=9,cups=4,swaps=6)),('left',dict(pace=9,cups=4,swaps=6))]
random.Random(seed).shuffle(worlds)
for w in worlds: plan+=[w]*G
s=seed*100000
for rule,kw in plan:
    while 1:
        s+=1;g=Ruled(rule,seed=s,**kw) if rule else Round(seed=s,**kw)
        if not rule or g.clear: break
    eye.begin()
    for f in g.show(): eye.watch(f)
    st=g.dice.getstate()
    for i,(q,p) in enumerate(zip(Q,A)):
        p.sight=eye.sight;g.dice.setstate(st);c=p.choose(dice[i]);ok,op=g.answer(c.x,c.y);p.learn(ok,op);h=p.habits;h.mood.feel(not ok)
        if q[2] and not ok and (j:=h.jolt())>0:
            for v in h.nodes.values(): v[:]=[x*(1-.5*j) for x in v]
        res[i].append(int(ok))
for q,r in zip(Q,res):
    b=[r[60+G*k:60+G*(k+1)] for k in range(4)];print(json.dumps([seed,*q,sum(r[60:])/(4*G),sum(sum(x[:10]) for x in b)/40,sum(sum(x[-10:]) for x in b)/40]))
