# Test 2 : remplacer des tetes d'attention par un filtre de Laplace (somme d'exponentielles), sans reentrainement
from scipy.optimize import nnls
pos=torch.arange(T); dist=(pos[:,None]-pos[None,:]); causal=dist>=0
prof=torch.zeros(L,H,T); cnt=torch.zeros(T)
def grab(li,q,k,v,o):
    A=(q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])).masked_fill(~causal,-1e9).softmax(-1)[:,:,256:]   # requetes 256..511
    d=dist[256:].clamp(min=0); 
    for h in range(H): prof[li,h].index_add_(0,d[causal[256:]],A[:,h][:,causal[256:]].sum(0))
    return o
with torch.no_grad():
    for b in Xf[:32].split(16): m(b,head_fn=grab)
cnt=torch.zeros(T).index_add_(0,dist[256:].clamp(min=0)[causal[256:]],torch.ones(int(causal[256:].sum())))*32
prof=prof/cnt   # poids moyen d'attention a la distance d
hl=np.unique(np.round(np.geomspace(.3,3000,48),3)); lam_grid=0.5**(1/hl)   # grille de demi-vies : transformee de Laplace inverse discrete
dd=np.arange(T); B=lam_grid[None,:]**dd[:,None]
FIT={}; frows=[]
for l in range(L):
    for h in range(H):
        y=prof[l,h].numpy(); w=1/np.sqrt(np.maximum(y,1e-4))   # moindres carres ponderes, coefficients positifs
        c,_=nnls(B*w[:,None],y*w); kern=B@c; nz=c>1e-6
        FIT[(l,h)]=torch.tensor(kern,dtype=torch.float); frows.append(dict(couche=l+1,tete=h,termes=int(nz.sum()),R2=1-((y-kern)**2).sum()/((y-y.mean())**2).sum(),poids_10_derniers=float(y[:10].sum()/y.sum()),demi_vies=' '.join(f'{x:g}' for x in hl[nz])))
fit=pd.DataFrame(frows)
Wk_=lambda l,h:(FIT[(l,h)][dist.clamp(min=0)]*causal)   # matrice de Toeplitz = filtre causal ; en decodage : 'termes' recurrences, aucun cache
omean={}
def grab2(li,q,k,v,o):
    omean.setdefault(li,[]).append(o.mean((0,2))); return o
with torch.no_grad():
    for b in Xf[:32].split(16): m(b,head_fn=grab2)
omean={l:torch.stack(v).mean(0) for l,v in omean.items()}
def make(conv,kind,W=16):
    def fn(li,q,k,v,o):
        o=o.clone()
        for (l,h) in conv:
            if l!=li: continue
            if kind=='laplace': A=Wk_(l,h); A=A/A.sum(-1,keepdim=True); o[:,h]=A@v[:,h]
            elif kind.startswith('fenetre'):
                msk=causal&(dist<(4 if kind=='fenetre4' else W)); o[:,h]=F.scaled_dot_product_attention(q[:,h:h+1],k[:,h:h+1],v[:,h:h+1],attn_mask=msk)[:,0]
            elif kind=='moyenne': o[:,h]=omean[l][h]
        return o
    return fn
heads=[(l,h) for l in range(L) for h in range(H)]
Xs=Xf[32:64]
with torch.no_grad(): Ps=torch.cat([m(b) for b in Xs.split(16)]); lps=F.log_softmax(Ps,-1)
def kl_on(fn,X=Xs,lp_=None):
    with torch.no_grad(): Q=torch.cat([m(b,head_fn=fn) for b in X.split(16)])
    q=F.log_softmax(Q,-1)[:,64:]; p=lps[:,64:]; return float((p.exp()*(p-q)).sum(-1).mean())
single={kind:{hd:kl_on(make([hd],kind)) for hd in heads} for kind in ('laplace','fenetre','fenetre4','moyenne')}
fit['KL_seule_laplace']=[single['laplace'][hd] for hd in heads]; fit['KL_seule_fenetre16']=[single['fenetre'][hd] for hd in heads]; fit['KL_seule_moyenne']=[single['moyenne'][hd] for hd in heads]; fit['KL_seule_fenetre4']=[single['fenetre4'][hd] for hd in heads]
print(fit.drop(columns='demi_vies').round(4).to_string(index=False),flush=True); fit.round(5).to_csv('laplace_tetes.csv',index=False)
rows=[]
for kind in ('laplace','fenetre4','fenetre','moyenne'):
    order=sorted(heads,key=lambda hd:single[kind][hd])   # ordre choisi sur la validation
    for N in (4,8,12,16,24):
        with torch.no_grad(): Q=torch.cat([m(b,head_fn=make(order[:N],kind)) for b in Xt.split(16)])
        rows.append(dict(methode=kind,tetes_converties=f'{N}/32',**score(Q)))
# melange : chaque tete prend la meilleure des deux (Laplace ou fenetre 16), selon la validation
best={hd:min(('laplace','fenetre'),key=lambda k:single[k][hd]) for hd in heads}; order=sorted(heads,key=lambda hd:single[best[hd]][hd])
for N in (4,8,12,16,24):
    sel=order[:N]; fl=make([h for h in sel if best[h]=='laplace'],'laplace'); fw=make([h for h in sel if best[h]=='fenetre'],'fenetre')
    with torch.no_grad(): Q=torch.cat([m(b,head_fn=lambda li,q,k,v,o:fw(li,q,k,v,fl(li,q,k,v,o))) for b in Xt.split(16)])
    rows.append(dict(methode='laplace ou fenetre (meilleure par tete)',tetes_converties=f'{N}/32',**score(Q)))
res=pd.DataFrame(rows); print(res.round(3).to_string(index=False)); res.round(4).to_csv('laplace_conversion.csv',index=False)
