from commun import *; import pandas as pd
from sklearn.datasets import load_sample_image
m,tok=modele(); rng=np.random.default_rng(0)
def ener(A):
    A=np.asarray(A,float); h,w=[x//8*8 for x in A.shape]; A=A[:h,:w]; A=A-A.mean(); s=np.linalg.svd(A,compute_uv=False)**2; k=max(1,int(.25*h*w/(h+w)))
    f=lambda X:(lambda e:e[:len(e)//4].sum()/e.sum())(np.sort((X**2).ravel())[::-1])
    C=dctn(A.reshape(h//8,8,w//8,8).transpose(0,2,1,3),axes=(2,3),norm='ortho'); lf=(C[:,:,:4,:4]**2).sum()/(C**2).sum()
    return dict(svd_quart_nombres=100*s[:k].sum()/s.sum(),dct_basses_freq=100*lf,dct_quart_plus_grands=100*f(C),brut_quart_plus_grands=100*f(A))
R=[]; img=load_sample_image('china.jpg').mean(-1); R.append(dict(objet='photo (china.jpg)',**ener(img)))
g={}
for n,x in lineaires(m): g.setdefault(n.split('.')[-1],[]).append(x.weight.detach().numpy())
allw=[]
for t,L in g.items(): d=pd.DataFrame([ener(a) for a in L]); allw.append(d); R.append(dict(objet=t,**d.mean()))
E=m.model.embed_tokens.weight.detach().numpy(); R.append(dict(objet='embedding',**ener(E[:4096])))
o=g['o_proj'][15]; R.append(dict(objet='hasard gaussien 576x576',**ener(rng.normal(size=(576,576)))))
R.append(dict(objet='photo, lignes et colonnes melangees',**ener(img[rng.permutation(img.shape[0])][:,rng.permutation(img.shape[1])])))
R.append(dict(objet='o_proj couche 15',**ener(o))); R.append(dict(objet='o_proj couche 15 melangee',**ener(o[rng.permutation(576)][:,rng.permutation(576)])))
d=pd.DataFrame(R).round(1); print(d.to_string(index=False)); d.to_csv('/tmp/w/out/spectre.csv',index=False)
