import sys,json
from brain import *
kind,seed,mode=sys.argv[1],int(sys.argv[2]),sys.argv[3];mean=lambda v:sum(v)/len(v)
def stream(seed):
    a,b=(('en','tr'),('ru','kk'),('tr','en'),('en','tr'),('kk','ru'))[seed%5];n=22000;x=corpus(a,seed,2*n);return x[:n]+corpus(b,seed,n)+x[n:],n
if mode=='dev':
    for a in(.03,.1,.3):
        if kind=='text': s,n=stream(seed);r=mean(text(s,1,0,a)[0,0])
        else: r=mean(game(1,0,0,0,a,seed,2000))
        print(json.dumps([kind,'dev',seed,a,r]))
else:
    a=float(mode)
    for D in(0,1):
        for N in(0,1):
            if kind=='text':
                s,n=stream(seed);o=text(s,D,N,a)
                for (K,S),v in o.items(): print(json.dumps([kind,seed,D,N,S,K,mean(v),mean(v[n:n+4000]),mean(v[2*n:2*n+4000]),mean([x==1 for x in v]),mean([x==-1 for x in v])]))
            else:
                for S in(0,1):
                    for K in(0,1): v=game(D,N,S,K,a,seed,2000);print(json.dumps([kind,seed,D,N,S,K,mean(v),mean(v[2000:2500]),mean(v[4000:4500]),mean([x==1 for x in v]),mean([x==-1 for x in v])]),flush=True)
