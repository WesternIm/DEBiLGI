import json,random
A=[json.load(open(f'/tmp/s/duo-{s}.json')) for s in range(5) if __import__('os').path.exists(f'/tmp/s/duo-{s}.json')]
Z=[x for a in A for x in a];n=len(Z);p=lambda v:round(100*v/n,1)
print('n',n,'лучший',p(sum(x['lens'] for x in Z)),'чтец',p(sum(x['pick'] for x in Z)),'тройка',p(sum(x['any'] for x in Z)))
for key,win in(('lm','lens'),('m','pick')):
    s=sorted(Z,key=lambda x:-x[key])
    for f in(.2,.33,.5,1):
        h=s[:int(f*n)];r=s[int(f*n):];print(key,f'сразу отвечает {f:.0%}: верно из них',round(100*sum(x[win] for x in h)/len(h)),'| остальное спрашивает с тремя вариантами, верный среди них',round(100*sum(x['any'] for x in r)/max(1,len(r))),'| всего в итоге верно',p(sum(x[win] for x in h)+sum(x['any'] for x in r)),'вранья',p(sum(not x[win] for x in h)))
both=[x for x in Z if x['lens']==x['pick'] and x['got']==x['cand'][0]];print('согласны',p(len(both)),'верно',round(100*sum(x['lens'] for x in both)/len(both)))
