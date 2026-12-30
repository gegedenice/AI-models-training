"""Cartes non lineaires des neurones (UMAP, t-SNE, AnchorMap) : outils communs."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, umap
from openTSNE import TSNE
from anchormap import AnchorMap
from sklearn.neighbors import NearestNeighbors
def carte(nom,X):
    X=np.ascontiguousarray(X,dtype='f4')
    if nom.startswith('UMAP'): return umap.UMAP(n_components=int(nom.split()[1]),random_state=0,n_jobs=1).fit_transform(X)
    if nom=='t-SNE 2': return np.asarray(TSNE(random_state=0,n_jobs=1).fit(X))
    return AnchorMap(n_components=int(nom.split()[1]),device='cpu',n_jobs=1).fit_transform(X)
def perte(A,R):
    """energie perdue (%), A centre, apres echelle optimale (avantage donne a la methode)"""
    c=(A*R).sum()/max((R*R).sum(),1e-12); return 100*((A-c*R)**2).sum()/(A**2).sum()
def dec_voisins(A,Y,k=5):
    """decodeur local : chaque ligne reconstruite par ses k voisines sur la carte (sans elle-meme)"""
    d,i=NearestNeighbors(n_neighbors=k+1).fit(Y).kneighbors(Y); w=1/(d[:,1:]+1e-6); w/=w.sum(1,keepdims=True); return (A[i[:,1:]]*w[...,None]).sum(1)
def dec_lineaire(A,Y): Y=Y-Y.mean(0); return Y@np.linalg.lstsq(Y,A,rcond=None)[0]
def acp(A,d): U,s,V=np.linalg.svd(A,full_matrices=False); return (U[:,:d]*s[:d])@V[:d]
