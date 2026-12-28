import glob,re,time,sys;sys.path.insert(0,'/tmp/s')
import numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import svds
from collections import Counter
from sklearn.cluster import MiniBatchKMeans
S=[]
for f in sorted(glob.glob('/tmp/ud/UD_Russian-*/*.conllu')):
    s=[]
    for l in open(f,encoding='utf-8'):
        if l[0]=='#':continue
        if l=='\n':S.append(s);s=[];continue
        a=l.split('\t',2)
        if a[0].isdigit() and any(c.isalpha() for c in a[1]):s.append(a[1].lower())
c=Counter(w for s in S for w in s);print('слов',sum(c.values()),'фраз',len(S))
W=[w for w,n in c.most_common() if n>=3];V={w:i for i,w in enumerate(W)};n=len(W);a=[];b=[]
for s in S:
    I=[V.get(w,-1) for w in s]
    for i,x in enumerate(I):
        if x>=0:
            for y in I[i+1:i+6]:
                if y>=0 and y!=x:a.append(x);b.append(y)
a,b=np.array(a),np.array(b);M=sp.coo_matrix((np.ones(2*len(a),dtype=np.float32),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
r=np.asarray(M.sum(1)).ravel()+1e-9;q=r**.75;q/=q.sum();M=M.tocoo();v=np.log(M.data/(r[M.row]*q[M.col]));k=v>0
u,s,_=svds(sp.csr_matrix((v[k],(M.row[k],M.col[k])),shape=(n,n)).astype(np.float32),k=120,random_state=0);E=u*np.sqrt(s);E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
def save(name,W,E):
    K=MiniBatchKMeans(80,random_state=0,n_init=3).fit(E);np.savez('/tmp/s/web-'+name,w=np.array(W),e=E.astype(np.float32),k=K.labels_)
save('big',W,E)
f=np.load('/tmp/debilgi/book.company.npz');e=f['vectors'].astype(np.float32);e/=np.linalg.norm(e,axis=1,keepdims=True)+1e-9;save('bot',[str(w).lower() for w in f['words']],e)
p=np.random.RandomState(1).permutation(n);save('fake',W,E[p])
for x in('президент','году','париж','врач'):
    if x in V:print(x,[W[i] for i in np.argsort(-(E@E[V[x]]))[1:7]])
