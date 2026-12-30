"""Temps CPU (4 fils) des 210 produits pour un token : matrices completes, contre groupes (k produits puis recopie avec echelle)."""
import torch,time,numpy as np,pandas as pd
torch.manual_seed(0); D=[(576,576),(192,576),(192,576),(576,576),(1536,576),(1536,576),(576,1536)]*30
x={n:torch.randn(n) for n in (576,1536)}; W=[torch.randn(a,b) for a,b in D]; r=[]
def ch(f):
    [f() for _ in range(5)]; t=[]
    for _ in range(100): a=time.perf_counter(); f(); t.append(time.perf_counter()-a)
    return 1000*float(np.median(t))
r.append(('complet',ch(lambda:[w@x[w.shape[1]] for w in W])))
for fr in (.9,.75,.5,.25):
    F=[(torch.randn(int(fr*a),b),torch.randint(int(fr*a),(a,)),torch.randn(a)) for a,b in D]; r.append((f'groupes {fr:.0%}',ch(lambda:[(c@x[c.shape[1]])[g]*s for c,g,s in F])))
d=pd.DataFrame(r,columns=['methode','ms']); d['acceleration']=d.ms[0]/d.ms; print(d.round(2)); d.round(3).to_csv('out/latence_groupes.csv',index=False)
