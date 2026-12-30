"""Temps CPU (4 fils) des produits matrice-vecteur des 210 matrices pour un token : dense, SVD, et DCT 8x8 a decompresser."""
import torch,time,pandas as pd,numpy as np
from scipy.fft import idctn
torch.set_num_threads(4); torch.manual_seed(0); D=[(576,576),(192,576),(192,576),(576,576),(1536,576),(1536,576),(576,1536)]*30
def chrono(f,R):
    f(); t=[]
    for _ in range(R): a=time.perf_counter(); f(); t.append(time.perf_counter()-a)
    return 1000*float(np.median(t))
W=[torch.randn(a,b) for a,b in D]; x={n:torch.randn(n) for n in (576,1536)}; r=[dict(methode='dense',ms=chrono(lambda:[w@x[w.shape[1]] for w in W],60))]
for f in (.9,.75,.5,.25):
    F=[(torch.randn(a,int(f*a*b/(a+b))),torch.randn(int(f*a*b/(a+b)),b)) for a,b in D]; r.append(dict(methode=f'SVD {f:.0%} des nombres',ms=chrono(lambda:[u@(v@x[v.shape[1]]) for u,v in F],60)))
C=[np.random.randn(a//8,b//8,8,8).astype('f4') for a,b in D]
r.append(dict(methode='DCT : decompression seule de toutes les matrices',ms=chrono(lambda:[idctn(c,axes=(2,3),norm='ortho',workers=4) for c in C],4)))
d=pd.DataFrame(r); d['acceleration']=d.ms[0]/d.ms; print(d.round(2).to_string(index=False)); d.round(3).to_csv('/tmp/w/out/latence.csv',index=False)
