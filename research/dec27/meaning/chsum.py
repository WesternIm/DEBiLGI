import glob,json,collections as C
R=C.defaultdict(list)
for f in glob.glob('/tmp/ch-*'):
    for l in open(f):
        if l[0]=='[':x=json.loads(l);R[x[0],f.split('-')[-1]].append(x[3])
        elif 'Error' in l:print(f,l)
for q,v in sorted(R.items()):print(*q,len(v),{k:round(sum(x[k] for x in v)/len(v),1) for k in v[0]},'на 100:',[x['100'] for x in v])
