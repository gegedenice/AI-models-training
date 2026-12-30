"""SVD guidee par les activations + court reentrainement par distillation, SmolLM2-135M.
Chaque matrice W (sortie x entree) devient deux matrices B (sortie x k) et A (k x entree), initialisees par la SVD de W.L (L : Cholesky de la covariance
des entrees), puis seules A et B sont entrainees a reproduire les probabilites du modele d'origine (KL). Mesures sur des textes jamais vus : accord top-1,
KL, perplexite, puis temps par token en generation (CPU et GPU si present)."""
import os,sys,time,math,json,torch,torch.nn as nn,torch.nn.functional as F,numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from commun import modele,textes,lineaires
dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0)
FR=[float(x) for x in os.environ.get('FRACS','0.5,0.75').split(',')]; STEPS=int(os.environ.get('STEPS','300')); BS=int(os.environ.get('BS','8')); LR=float(os.environ.get('LR','1e-4'))
NTR,NCAL,NTE=[int(x) for x in os.environ.get('N','400,64,32').split(',')]; T0=time.time(); log=lambda *a:print(*a,f'[{time.time()-T0:.0f}s]',flush=True)
torch.set_num_threads(int(os.environ.get('THREADS','4')))
prof,tok=modele(); prof.to(dev).requires_grad_(False)
X=textes(tok,['sympy','networkx','sklearn','scipy','statsmodels'],NTR+NCAL+NTE); Xtr,Xcal,Xte=X[:NTR],X[NTR:NTR+NCAL],X[NTR+NCAL:]   # documents disjoints
@torch.no_grad()
def lp(m,x): return torch.log_softmax(m(x.to(dev)).logits.float(),-1)
Pte=[lp(prof,x) for x in Xte.split(8)]
@torch.no_grad()
def evalue(m):
    a=k=l=0
    for x,p in zip(Xte.split(8),Pte):
        x=x.to(dev); q=lp(m,x); a+=(p.argmax(-1)==q.argmax(-1)).sum().item(); k+=(p.exp()*(p-q)).sum().item(); l-=q[:,:-1].gather(-1,x[:,1:,None]).sum().item()
    return dict(accord=round(100*a/Xte.numel(),2),KL=round(k/Xte.numel(),4),perplexite=round(math.exp(l/Xte[:,1:].numel()),3))
C={}; H=[x.register_forward_pre_hook(lambda _,a,n=n:C.__setitem__(n,C.get(n,0)+(lambda z:z.T@z)(a[0].reshape(-1,a[0].shape[-1]).double()))) for n,x in lineaires(prof)]
with torch.no_grad(): [prof.model(x.to(dev)) for x in Xcal.split(8)]
[h.remove() for h in H]
class Facteurs(nn.Module):
    def __init__(s,W,c,f):
        super().__init__(); m,n=W.shape; k=max(1,int(f*m*n/(m+n))); c=c/c.diagonal().mean(); c=c+1e-3*torch.eye(n,device=c.device,dtype=c.dtype); L=torch.linalg.cholesky(c)
        U,S,V=torch.linalg.svd(W.double()@L,full_matrices=False); r=S[:k].sqrt()
        s.B=nn.Parameter((U[:,:k]*r).float()); s.A=nn.Parameter((r[:,None]*V[:k]@torch.linalg.inv(L)).float())
    def forward(s,x): return (x@s.A.T)@s.B.T
def eleve(f):
    m,_=modele(); m.to(dev).requires_grad_(False)
    for n,x in lineaires(m):
        p,c=n.rsplit('.',1); setattr(m.model.get_submodule(p),c,Facteurs(x.weight.data,C[n],f))
    return m
@torch.no_grad()
def latence(m,d,N=64):
    m.to(d); x=Xte[:1,:16].to(d); t=[]
    for i in range(2):
        if d=='cuda': torch.cuda.synchronize()
        a=time.perf_counter(); m.generate(x,max_new_tokens=N,min_new_tokens=N,do_sample=False); 
        if d=='cuda': torch.cuda.synchronize()
        t.append(time.perf_counter()-a)
    m.to(dev); return round(1000*min(t)/N,2)
R=[dict(modele='origine',fraction=1,etapes=0,**evalue(prof),ms_cpu=latence(prof,'cpu'),ms_gpu=latence(prof,'cuda') if dev=='cuda' else None)]; log(R[-1])
for f in FR:
    m=eleve(f); P=[p for p in m.parameters() if p.requires_grad]; opt=torch.optim.AdamW(P,lr=LR,weight_decay=0); sch=torch.optim.lr_scheduler.OneCycleLR(opt,LR,total_steps=max(STEPS,1),pct_start=.05)
    R.append(dict(modele='SVD guidee',fraction=f,etapes=0,**evalue(m))); log(R[-1]); m.train()
    for s in range(STEPS):
        x=Xtr[torch.randint(0,NTR,(BS,))].to(dev)
        with torch.no_grad(): p=lp(prof,x)
        with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'): q=torch.log_softmax(m(x).logits.float(),-1)
        loss=(p.exp()*(p-q)).sum(-1).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P,1.); opt.step(); sch.step()
        if s%max(1,STEPS//6)==0: log('fraction',f,'etape',s,'KL entrainement',round(loss.item(),4))
    m.eval(); R.append(dict(modele='SVD guidee + reentrainement',fraction=f,etapes=STEPS,**evalue(m),ms_cpu=latence(m,'cpu'),ms_gpu=latence(m,'cuda') if dev=='cuda' else None)); log(R[-1])
    del m,opt; torch.cuda.empty_cache() if dev=='cuda' else None
json.dump(R,open(os.environ.get('OUT','resultats.json'),'w'),indent=1); log('FIN')
