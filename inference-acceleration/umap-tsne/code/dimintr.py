# dimension intrinseque (TwoNN) des lignes des matrices, contre hasard gaussien de meme covariance
import sys
from commun import *; import pandas as pd
from sklearn.neighbors import NearestNeighbors
torch.set_num_threads(4); m,tok=modele(); rng=np.random.default_rng(0); R=[]
def twonn(A):
    d=NearestNeighbors(n_neighbors=3).fit(A).kneighbors(A)[0]; r=d[:,2]/np.maximum(d[:,1],1e-12); r=np.sort(r)[:int(.9*len(r))]; r=r[r>1]
    n=len(d); F=np.arange(1,len(r)+1)/n; x=np.log(r); y=-np.log(1-F); return (x@y)/(x@x)
for t in ['q_proj','o_proj','gate_proj','up_proj','down_proj']:
    for l in (2,15,27):
        W=[x for n,x in lineaires(m) if n.endswith(t)][l].weight.detach().numpy()
        if t=='down_proj': W=W.T  # 1536 neurones en lignes
        A=W-W.mean(0); L=np.linalg.svd(A,full_matrices=False); G=rng.normal(size=A.shape)@(np.diag(L[1])@L[2])/np.sqrt(len(A))
        N=W/np.linalg.norm(W,axis=1,keepdims=True); c=N@N.T; np.fill_diagonal(c,-1)
        g=G/np.linalg.norm(G,axis=1,keepdims=True); cg=g@g.T; np.fill_diagonal(cg,-1)
        s2=(L[1]**2)/(L[1]**2).sum(); R.append(dict(matrice=t,couche=l,lignes=W.shape[0],colonnes=W.shape[1],dim_twonn=twonn(W),dim_twonn_hasard=twonn(G),acp_dims_90pct=int(np.searchsorted(s2.cumsum(),.9)+1),cos_plus_proche_voisin_median=np.median(c.max(1)),idem_hasard=np.median(cg.max(1))))
d=pd.DataFrame(R).round(3); print(d.to_string(index=False)); d.to_csv('/tmp/w/out/dimension_intrinseque.csv',index=False)
