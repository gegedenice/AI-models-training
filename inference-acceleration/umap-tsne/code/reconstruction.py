"""Peut-on revenir de la carte a la matrice ? 7 types de matrices, 3 couches, plus deux temoins."""
from commun import *; from cartes import *; import pandas as pd
from sklearn.datasets import load_digits
p=int(sys.argv[1]); torch.set_num_threads(1); m,_=modele(); L=lineaires(m); O=[]
for t in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
    for l in (2,15,27):
        W=[x for n,x in L if n.endswith(t)][l].weight.detach().numpy(); O.append((t,l,W.T if t=='down_proj' else W))
rng=np.random.default_rng(0); O+=[('temoin : chiffres manuscrits','',load_digits().data[:1536]),('temoin : hasard gaussien','',rng.normal(size=(1536,576)))]
R=[]
for t,l,W in O[p::4]:
    A=(W-W.mean(0)).astype('f8')
    for nom in ['UMAP 2','UMAP 32','UMAP 64','t-SNE 2','AnchorMap 2','AnchorMap 3']:
        Y=carte(nom,W); d=Y.shape[1]; v,li,a=perte(A,dec_voisins(A,Y)),perte(A,dec_lineaire(A,Y)),perte(A,acp(A,d))
        R.append(dict(matrice=t,couche=l,lignes=len(W),carte=nom,perte_voisins=v,perte_lineaire=li,perte_meilleure=min(v,li),perte_acp_meme_dim=a))
pd.DataFrame(R).to_csv(f'out/rec{p}.csv',index=False)
