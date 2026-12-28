import json,re,collections as C
def cl(o):return 'молчит' if o is None else 'не знаю' if 'не знаю' in o.lower() else 'сказал'
for b in('old','new'):
    n=C.Counter();out=[];ch=[];dr=[]
    for k in range(4):
        R={}
        for l in open(f'/tmp/s/{b}-{k}.log'):
            x=json.loads(l)
            if x[0]=='дыры':n['дыр']+=len(x[1])
            elif x[0]=='ночь':print(b,k,x[1])
            elif x[0]=='приснилось':dr.append(x[1:])
            elif x[0] in('день','утро сон','утро ждал'):R[x[0],x[2]]=x
        for (t,i),x in R.items():
            n[t,x[1],cl(x[4])]+=1
            if x[1]!='чат' and x[4] and 'не знаю' not in x[4].lower():out.append((k,t,x[3][:110],'НАДО',x[5],'|',x[4][:130]))
        for i in {i for _,i in R}:
            s,w=R['утро сон',i],R['утро ждал',i]
            if s[4]!=w[4]:ch.append((k,s[1],s[3][:80],s[5],'ДЕНЬ',R['день',i][4],'СПАЛ',s[4],'НЕТ',w[4]))
    print('=====',b);[print(k,v) for k,v in sorted(n.items(),key=str)]
    print('СНЫ',len(dr));[print(str(d)[:400]) for d in dr]
    print('ИЗМЕНИЛОСЬ',len(ch));[print(c) for c in ch]
    print('СКАЗАЛ');[print(*o) for o in sorted(out,key=lambda o:(o[2],o[1]))]
