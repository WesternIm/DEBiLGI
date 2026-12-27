import json,glob,collections as C
n=C.Counter();ch=[]
for f in sorted(glob.glob('/tmp/nap-?.log')):
    R={}
    for l in open(f):
        x=json.loads(l)
        if x[0]=='дыры':
            for k,p in x[1]:n['дыра '+k]+=1
        elif x[0]=='приснилось':print(f[-5],'СОН:',x[1],'->',x[2])
        elif len(x)==7:R[x[0],x[2]]=x
        elif len(x)==8:R[x[0],x[2]]=x
    for i in sorted({i for _,i in R}):
        d,s,w=(R[t,i] for t in('день','утро сон','утро ждал'))
        for t,x in(('день',d),('сон',s),('ждал',w)):
            o=x[4];n[t,x[1],'молчит' if o is None else 'не знаю' if 'не знаю' in o.lower() else 'сказал']+=1
        if s[4]!=w[4]:ch.append((f[-5],s[1],s[3],s[5],d[4],'| СПАЛ:',s[4],'| НЕ СПАЛ:',w[4]))
        elif d[4]!=s[4]:n['оба иначе чем днём']+=1
        if d[1]=='задача' and any(x[4] and 'не знаю' not in x[4].lower() for x in(d,s,w)):print('ЗАДАЧА',d[3][:120],'надо',d[5],'|',d[4],'|',s[4],'|',w[4])
for k,v in sorted(n.items(),key=str):print(k,v)
print('СОН ИЗМЕНИЛ',len(ch));[print(*x) for x in ch]
