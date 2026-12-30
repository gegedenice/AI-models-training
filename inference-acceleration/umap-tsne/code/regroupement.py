"""Usage qui ferait gagner du temps : regrouper les neurones voisins sur la carte. Chaque groupe garde UNE direction (la meilleure au sens
des moindres carres), chaque neurone une echelle : k produits scalaires au lieu de m. Tout est fait dans l'espace pondere par les activations."""
from commun import *; from cartes import *; import pandas as pd
from sklearn.cluster import KMeans
from scipy.linalg import eigh
import time
torch.set_num_threads(int(os.environ.get("FILS",1))); torch.set_grad_enabled(False); m,tok=modele()
X=textes(tok,['sympy','networkx','sklearn'],32); P=torch.cat([m(x).logits.argmax(-1) for x in X.split(2)]); W0={n:x.weight.detach().clone() for n,x in lineaires(m)}
# covariance des entrees calculee une fois, relue ensuite
if sys.argv[1]=='preparer':
    C={}; H=[x.register_forward_pre_hook(lambda _,a,n=n:C.__setitem__(n,C.get(n,0)+a[0].reshape(-1,a[0].shape[-1]).T@a[0].reshape(-1,a[0].shape[-1]))) for n,x in lineaires(m)]
    Xc=textes(tok,['scipy','statsmodels'],96); [m.model(x) for x in Xc.split(4)]; [h.remove() for h in H]; S={}
    for n,c in C.items(): c=c.double()/Xc.numel(); c+=1e-3*c.diagonal().mean()*torch.eye(len(c)); L=torch.linalg.cholesky(c); S[n]=(L.float(),torch.linalg.inv(L).float())
    torch.save(S,'S.pt'); sys.exit()
S=torch.load('S.pt',mmap=True)
rows=[]
def mes():
    a=l=0
    for i in range(0,len(X),2):
        x=X[i:i+2]; q=torch.log_softmax(m(x).logits,-1); a+=(P[i:i+2]==q.argmax(-1)).float().sum().item(); l-=q[:,:-1].gather(-1,x[:,1:,None]).sum().item()
    return dict(accord=100*a/X.numel(),perplexite=math.exp(l/X[:,1:].numel()))
def grouper(B,g):
    R=np.zeros_like(B)
    for j in np.unique(g):
        I=np.flatnonzero(g==j); b=B[I]
        if len(I)==1: R[I]=b; continue
        G=b@b.T if len(I)<b.shape[1] else b.T@b; v=eigh(G.astype('f8'),subset_by_index=[len(G)-1]*2)[1][:,0].astype('f4'); R[I]=np.outer(v,v@b) if len(I)<b.shape[1] else np.outer(b@v,v)
    return R
E0={}
def essai(nom,f,fr):
    e=s=0
    for n,x in lineaires(m):
        W=W0[n]; Lc,Li=S[n]; B=(W@Lc); R=f(n,W,B,fr); e+=(R-B).pow(2).sum().item(); s+=B.pow(2).sum().item(); x.weight.data=R@Li
    rows.append(dict(methode=nom,produits=fr,perte_energie_ponderee=100*e/s,**mes())); print(rows[-1],round(time.process_time()),flush=True)
    for n,x in lineaires(m): x.weight.data=W0[n]
cache={}
def gr(nom,brut):
    """brut : les groupes sont cherches sur les poids seuls ; sinon dans l'espace pondere. La direction du groupe est toujours ajustee dans l'espace pondere."""
    def f(n,W,B,fr):
        b=B.numpy(); k=int(fr*len(b)); u=W.numpy() if brut else b; u=u/np.linalg.norm(u,axis=1,keepdims=True)
        if nom=='hasard': g=np.random.default_rng(0).permutation(len(b))%k
        else:
            if n not in cache: cache[n]=u if nom=='direct' else carte(nom,u)
            g=KMeans(k,n_init=1,max_iter=15,random_state=0).fit(cache[n]).labels_
        return torch.tensor(grouper(b,g))
    return f
def svd_p(n,W,B,fr):
    U,s,V=torch.linalg.svd(B,full_matrices=False); a,b=W.shape; k=max(1,int(fr*a*b/(a+b))); return (U[:,:k]*s[:k])@V[:k]
# usage : regroupement.py methode brut(0/1) fraction [fraction...]
nom,brut=sys.argv[1],int(sys.argv[2]); fs=list(map(float,sys.argv[3:]))
if nom=='SVD': rows.append(dict(methode='reference',produits=1,perte_energie_ponderee=0,**mes())); print(rows[-1])
for fr in fs: essai('SVD ponderee (rappel)' if nom=='SVD' else f"groupes : {nom}, {'poids seuls' if brut else 'poids x activations'}",svd_p if nom=='SVD' else gr(nom,brut),fr)
