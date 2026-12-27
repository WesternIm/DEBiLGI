"""Свои догадки не еда: 22000 букв с ответами, потом 44000, где ответ виден лишь у каждой десятой. Кормить себя догадками или нет."""
import sys,json
from brain import *
s=int(sys.argv[1]);L=('ru','en','tr')[s%3];t=corpus(L,s,66000);n=22000;op=lambda i:i<n or i%10==0;mean=lambda v:sum(v)/len(v)
for D in(0,1):
    for f in('нет','да'): 
        v=text(t,D,0,.05,op,f)[0,0];r=[x==1 for x in v];print(json.dumps(['feed',s,D,f,mean(r[n-4000:n]),mean(r[-8000:])]))
