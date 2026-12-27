import json,collections as c
R=[json.loads(l) for l in open('/tmp/hrun') if l[0]=='['];m=lambda v:sum(v)/len(v)
se=lambda v:(sum((x-m(v))**2 for x in v)/max(1,len(v)-1)/len(v))**.5
for k in('text','game'):
    d=c.defaultdict(dict)
    for r in R:
        if r[0]==k:d[tuple(r[2:6])][r[1]]=r[6:]
    base=d[0,0,0,0];print(f"\n{k}: прогонов {len(base)}. очки (выше лучше) | сразу после 1-й смены | после возврата | верно % | соврал/проиграл % | против пустого")
    for q,v in sorted(d.items(),key=lambda x:-m([z[0] for z in x[1].values()])):
        df=[v[s][0]-base[s][0] for s in v];n='+'.join(a for a,b in zip('ДНСК',q) if b) or 'без всего'
        print(f"  {n:10}{m([z[0] for z in v.values()]):+.3f} | {m([z[1] for z in v.values()]):+.3f} | {m([z[2] for z in v.values()]):+.3f} | {100*m([z[3] for z in v.values()]):.1f} | {100*m([z[4] for z in v.values()]):.1f} | {m(df):+.3f} ±{2*se(df):.3f}")
    for i,a in enumerate('ДНСК'):
        e=[m([d[q][s][0]-d[q[:i]+(0,)+q[i+1:]][s][0] for q in d if q[i]]) for s in base];print(f"  сама ручка {a}: {m(e):+.3f} ±{2*se(e):.3f}")
f=c.defaultdict(list)
for r in R:
    if r[0]=='feed':f[r[2],r[3]].append(r[4:])
for q,v in sorted(f.items()):print('кормёжка',q,f"до {100*m([x[0] for x in v]):.1f}% -> в конце {100*m([x[1] for x in v]):.1f}%",[round(100*x[1],1) for x in v])
