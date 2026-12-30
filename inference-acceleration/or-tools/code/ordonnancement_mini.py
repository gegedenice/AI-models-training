#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-27 11:00 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_znx2n7y1ktvpqh41cqq3v7751s · succeeded ─────────────────────────────────────────────
import os,glob,sysconfig,random,time,math
os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True); C=os.environ['CS_WORKDIR']+'/.cache/'
src='''
import torch,torch.nn as nn,torch.nn.functional as F
class Block(nn.Module):
    def __init__(s,d,h):
        super().__init__();s.h=h;s.n1=nn.RMSNorm(d);s.n2=nn.RMSNorm(d);s.qkv=nn.Linear(d,3*d,bias=False);s.o=nn.Linear(d,d,bias=False);s.a=nn.Linear(d,4*d);s.b=nn.Linear(4*d,d)
    def forward(s,x):
        B,T,D=x.shape;q,k,v=[t.view(B,T,s.h,-1).transpose(1,2) for t in s.qkv(s.n1(x)).chunk(3,-1)]
        x=x+s.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D))
        return x+s.b(F.gelu(s.a(s.n2(x))))
class GPT(nn.Module):
    def __init__(s,V=256,d=96,L=24,h=4,T=128):
        super().__init__();s.e=nn.Embedding(V,d);s.p=nn.Embedding(T,d);s.bl=nn.ModuleList(Block(d,h) for _ in range(L));s.n=nn.RMSNorm(d);s.hd=nn.Linear(d,V,bias=False)
        for n,p in s.named_parameters():
            if p.dim()==2: nn.init.normal_(p,0,.02/( (2*L)**.5 if n.endswith(('.o.weight','.b.weight')) else 1))
    def forward(s,x):
        h=s.e(x)+s.p.weight[:x.shape[1]]
        for b in s.bl: h=b(h)
        return s.hd(s.n(h))
'''
open(C+'mini.py','w').write(src); exec(src)
torch.manual_seed(0);random.seed(0);torch.set_num_threads(4)
roots=[sysconfig.get_paths()['stdlib']]+[p for p in __import__('sys').path if p.endswith('-packages')]
fs=sorted({f for r in roots for f in glob.glob(r+'/**/*.py',recursive=True) if 3000<os.path.getsize(f)<200000})
random.shuffle(fs); fs=fs[:4000]; n=len(fs)
rd=lambda L:torch.tensor(list(b'\n'.join(open(f,'rb').read() for f in L)),dtype=torch.uint8)
tr,fit,val,te=rd(fs[:int(.8*n)]),rd(fs[int(.8*n):int(.88*n)]),rd(fs[int(.88*n):int(.92*n)]),rd(fs[int(.92*n):])
torch.save(dict(fit=fit,val=val,te=te),C+'data.pt'); print('fichiers',n,[len(t) for t in (tr,fit,val,te)],flush=True)
m=GPT(); opt=torch.optim.AdamW(m.parameters(),2e-3,betas=(.9,.95),weight_decay=.05)
LIM=600;t0=time.time();st=0;ls=[]
while time.time()-t0<LIM:
    f=(time.time()-t0)/LIM;lr=2e-3*min(1,(st+1)/100)*(.05+.95*.5*(1+math.cos(math.pi*f)))
    for g in opt.param_groups:g['lr']=lr
    i=torch.randint(0,len(tr)-129,(32,));b=torch.stack([tr[j:j+129] for j in i]).long()
    l=F.cross_entropy(m(b[:,:-1]).flatten(0,1),b[:,1:].flatten());opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();ls.append(l.item());st+=1
    if st%200==0:print(st,round(time.time()-t0),round(sum(ls[-100:])/100,3),flush=True)
torch.save(m.state_dict(),C+'mini.pt')
with torch.no_grad():
    i=torch.randint(0,len(te)-129,(200,));b=torch.stack([te[j:j+129] for j in i]).long();o=m(b[:,:-1])
    print('steps',st,'perte test',F.cross_entropy(o.flatten(0,1),b[:,1:].flatten()).item(),'exactitude',(o.argmax(-1)==b[:,1:]).float().mean().item())

# ── cell 2 · run_4frdytwdsbaxkdmzc5jtws422a · succeeded ─────────────────────────────────────────────
import torch,torch.nn as nn,torch.nn.functional as F,numpy as np,time,itertools,json,random
torch.set_grad_enabled(False); L=24; m=GPT(); m.load_state_dict(torch.load(C+'mini.pt')); m.eval().requires_grad_(False); D=torch.load(C+'data.pt'); T=128
def win(x,n,seed):
    g=torch.Generator().manual_seed(seed); i=torch.randint(0,len(x)-T,(n,),generator=g); return torch.stack([x[j:j+T] for j in i]).long()
cal=win(D['val'],48,2)
emb=lambda x:m.e(x)+m.p.weight[:x.shape[1]]
f=lambda i,h:m.bl[i](h)-h
def run(S,x):                      # S : liste d'etages, chaque etage = couches lancees en parallele sur le meme etat
    h=emb(x)
    for g in S: h=h+sum(f(i,h) for i in g)
    return h
lp=lambda h:F.log_softmax(m.hd(m.n(h)),-1)
Pc=lp(run([[i] for i in range(L)],cal)); pc=Pc.exp(); NE=0
def klh(h): return (pc*(Pc-lp(h))).sum(-1).mean().item()
def kl(S):
    global NE; NE+=1; return klh(run(S,cal))
# etats et deltas exacts
H=[emb(cal)]; dl=[]
for i in range(L): dl.append(f(i,H[-1])); H.append(H[-1]+dl[-1])
def suffix(h,a,skip=()):
    for k in range(a,L):
        if k not in skip: h=h+f(k,h)
    return h
t=time.time()
E=np.zeros((L,L)); Bk=np.zeros((L,L)); P2=np.zeros((L,L)); D1=np.zeros(L)
for i in range(L):
    D1[i]=klh(suffix(H[i],i+1))
    for j in range(i+1,L):
        E[i,j]=klh(suffix(H[j]+f(j,H[j]-dl[i]),j+1))           # j ne voit pas i
        Bk[i,j]=klh(suffix(H[i]+f(i,H[i]+dl[j]),i+1))          # i voit deja j
        P2[i,j]=klh(suffix(H[i],i+1,(j,)))
P2=np.triu(P2-D1[:,None]-D1[None],1)
np.savez(C+'couts.npz',E=E,Bk=Bk,P2=P2,D1=D1)
print('mesure',round(time.time()-t),'s'); print('suppression seule',D1.round(3)); print('E voisins',np.diag(E,1).round(3)); print('E par distance',[round(float(np.diag(E,k).mean()),4) for k in range(1,L)]); print('B par distance',[round(float(np.diag(Bk,k).mean()),4) for k in range(1,L)]); print('interaction suppression: min/med/max',P2[np.triu_indices(L,1)].min().round(3),np.median(P2[np.triu_indices(L,1)]).round(3),P2[np.triu_indices(L,1)].max().round(3))
t=time.time(); kl([[i] for i in range(L)]); print('1 evaluation',time.time()-t)

# ── cell 3 · run_bsv4sevy0azjsjr0bk6dd5nhjn · succeeded ─────────────────────────────────────────────
from ortools.sat.python import cp_model
from scipy.stats import spearmanr
import pickle
CM=1.2                                      # etage parallele = 1,2 couche (mesure sur SmolLM2/A10G dans le test "stations")
cost=lambda S: sum(1 if len(g)==1 else CM for g in S)
def sur(S):                                 # cout additif
    st={i:s for s,g in enumerate(S) for i in g}; c=0
    for i in range(L):
        if i not in st: c+=D1[i]
        for j in range(i+1,L):
            if i in st and j in st:
                if st[i]>=st[j]: c+=E[i,j]
                if st[i]>st[j]: c+=Bk[i,j]
            elif i not in st and j not in st: c+=P2[i,j]
    return c
def solve(B,mono=False,lim=60,hint=None,forbid=()):
    M=cp_model.CpModel(); n=int(B); K=100000; q=lambda v:int(round(K*float(v))); obj=[]
    x=[[M.NewBoolVar('') for s in range(n)] for i in range(L)]; k=[M.NewBoolVar('') for _ in range(L)]; st=[M.NewIntVar(0,n-1,'') for _ in range(L)]
    for i in range(L):
        M.Add(sum(x[i])==k[i]); M.Add(st[i]==sum(s*x[i][s] for s in range(n))).OnlyEnforceIf(k[i]); M.Add(st[i]==0).OnlyEnforceIf(k[i].Not()); obj.append(q(D1[i])*(1-k[i]))
    u=[M.NewBoolVar('') for _ in range(n)]; mu=[M.NewBoolVar('') for _ in range(n)]
    for s in range(n):
        c=sum(x[i][s] for i in range(L)); M.Add(c>=u[s]); M.Add(c<=1+(L-1)*mu[s]); M.Add(c<=L*u[s])
        if s: M.Add(u[s]<=u[s-1])
    M.Add(10*sum(u)+2*sum(mu)<=int(round(10*B)))
    for i in range(L):
        for j in range(i+1,L):
            both=[k[i],k[j]]
            if mono: M.Add(st[i]<=st[j]).OnlyEnforceIf(both)
            g=M.NewBoolVar(''); M.Add(st[i]<st[j]).OnlyEnforceIf(both+[g.Not()]); obj.append(q(E[i,j])*g)
            if not mono: h=M.NewBoolVar(''); M.Add(st[i]<=st[j]).OnlyEnforceIf(both+[h.Not()]); obj.append(q(Bk[i,j])*h)
            z=M.NewBoolVar(''); M.AddBoolOr(k[i],k[j],z); M.AddImplication(z,k[i].Not()); M.AddImplication(z,k[j].Not()); obj.append(q(P2[i,j])*z)
    for sol in forbid:                       # au moins 3 affectations differentes
        M.Add(sum(x[i][s] for s,g in enumerate(sol) for i in g)<=sum(map(len,sol))-3)
    if hint:
        w={i:s for s,g in enumerate(hint) for i in g}
        for i in range(L):
            M.AddHint(k[i],i in w)
            for s in range(n): M.AddHint(x[i][s],w.get(i)==s)
    M.Minimize(sum(obj)); sv=cp_model.CpSolver(); sv.parameters.max_time_in_seconds=lim; sv.parameters.num_workers=4; sv.parameters.random_seed=0
    r=sv.Solve(M); S=[[i for i in range(L) if sv.Value(x[i][s])] for s in range(n)]
    return [g for g in S if g],sv.StatusName(r),sv.ObjectiveValue()/K,sv.BestObjectiveBound()/K,sv.WallTime()
def neigh(S,B,rg):
    while True:
        R=[list(g) for g in S]; act={i:s for s,g in enumerate(R) for i in g}; i=rg.randrange(L)
        if i in act: R[act[i]].remove(i)
        o=rg.random()
        if o<.5: R[rg.randrange(len(R))].append(i)
        elif o<.8: R.insert(rg.randrange(len(R)+1),[i])
        elif i not in act: continue
        if rg.random()<.4:
            a=rg.randrange(L)
            if a!=i:
                for g in R:
                    if a in g: g.remove(a)
                R[rg.randrange(len(R))].append(a)
        R=[sorted(g) for g in R if g]
        if R and R!=S and cost(R)<=B+1e-9: return R
def local(S,B,n,seed=0):
    rg=random.Random(seed); b=kl(S)
    for _ in range(n-1):
        R=neigh(S,B,rg); v=kl(R)
        if v<b: S,b=R,v
    return S,b
PL={}; LOG=[]
for B in (12,8):
    t=time.time(); p={}
    p['premieres couches']=[[i] for i in range(B)]
    c=[[[i] for i in range(L) if not a<=i<a+L-B] for a in range(B+1)]; p['bloc contigu supprime']=min(c,key=kl)
    S=list(range(L))
    while len(S)>B: S=min(([y for y in S if y!=z] for z in S),key=lambda q:kl([[y] for y in q]))
    p['suppression gloutonne']=[[i] for i in S]
    c=[]                                       # groupes consecutifs de taille g entre deux zones sequentielles
    for g in range(2,17):
        for a in range(0,L):
            for b in range(a+g,L+1,g):
                R=[[i] for i in range(a)]+[list(range(s,s+g)) for s in range(a,b,g)]+[[i] for i in range(b,L)]
                if B-1.2<cost(R)<=B+1e-9: c.append(R)
    p['groupes paralleles reguliers']=min(c,key=kl); ng=len(c)
    s0=min(p.values(),key=sur)
    s,a,o,bd,w=solve(B,True,40); p['solveur, ordre conserve']=s; LOG.append((B,'ordre',a,o,bd,w))
    s,a,o,bd,w=solve(B,False,90,s); p['solveur, ordre libre']=s; LOG.append((B,'libre',a,o,bd,w))
    best=min((v for k_,v in p.items() if not k_.startswith('solveur')),key=kl)
    p['recherche locale (900 essais)']=local(best,B,900)[0]
    p['solveur + recherche locale (100 essais)']=local(min([p['solveur, ordre conserve'],p['solveur, ordre libre']],key=kl),B,100)[0]
    PL[B]=p; pickle.dump((PL,LOG),open(C+'plans.pkl','wb')); print('budget',B,'groupes reguliers testes',ng,LOG[-2:],round(time.time()-t),'s')
    for k_,v in p.items(): print(f'{k_:42s} cout {cost(v):5.1f} couches {sum(map(len,v)):2d} KL {kl(v):.3f} additif {sur(v):.3f}',v,flush=True)
rg=random.Random(5); Z=[]
for B in (12,8):
    S=PL[B]['groupes paralleles reguliers']
    for _ in range(60):
        S=neigh(S,B,rg); Z.append((B,kl(S),sur(S)))
Z=np.array(Z); print('Spearman additif/vrai',[round(spearmanr(Z[Z[:,0]==B,1],Z[Z[:,0]==B,2])[0],2) for B in (12,8)])

# ── cell 4 · run_wdkasat73e0019p13bd8rea5a5 · succeeded ─────────────────────────────────────────────
import pandas as pd
# reference plus juste : zones sequentielles aux deux bouts, milieu coupe en groupes de tailles egales a 1 pres
def regular(B):
    c=[]
    for a in range(0,B):
        for b in range(0,B-a):
            n=int((B-a-b)/CM+1e-9); mid=list(range(a,L-b))
            if n>=1 and len(mid)>=2*n: c.append([[i] for i in range(a)]+[list(map(int,g)) for g in np.array_split(mid,n)]+[[i] for i in range(L-b,L)])
    return min(c,key=kl),len(c)
# meme probleme (ordre conserve, aucune couche supprimee) par programmation dynamique, sans solveur
def dp(B):
    t=time.time(); G=lambda a,b:sum(E[i,j] for i in range(a,b) for j in range(i+1,b)); W=round(10*B); F_={(0,0):(0.,[])}
    for b in range(1,L+1):
        for a in range(b):
            c=10 if b-a==1 else 12; g=G(a,b)
            for w in range(W-c+1):
                if (a,w) in F_ and F_[a,w][0]+g<F_.get((b,w+c),(9e9,))[0]: F_[b,w+c]=(F_[a,w][0]+g,F_[a,w][1]+[list(range(a,b))])
    v=min((F_[L,w] for w in range(W+1) if (L,w) in F_),key=lambda z:z[0]); return v[1],v[0],time.time()-t
for B in (12,8):
    r,n=regular(B); PL[B]['groupes paralleles reguliers']=r; S,o,s=dp(B); PL[B]['prog dynamique']=S
    print(B,'regulier',n,'candidats KL',round(kl(r),3),r,'| DP',round(o,5),round(s,3),'s KL',round(kl(S),3),S==PL[B]['solveur, ordre conserve'],flush=True)
pickle.dump((PL,LOG),open(C+'plans.pkl','wb'))
Xf,Xt=win(D['fit'],1200,1),win(D['te'],500,3)
full=[[i] for i in range(L)]
def feats(S,X): return torch.cat([run(S,b) for b in X.split(100)])
Yf,Yt=feats(full,Xf),feats(full,Xt); tt=m.hd(m.n(Yt)).argmax(-1); nx=Xt[:,1:]
def ridge(a,y):
    a=torch.cat([a.flatten(0,1),torch.ones(a.shape[0]*T,1)],1); return torch.linalg.solve(a.T@a+1e-3*(a.T@a).diagonal().mean()*torch.eye(a.shape[1]),a.T@y.flatten(0,1))
def mlp(a,y,W):
    torch.manual_seed(0); net=nn.Sequential(nn.RMSNorm(96),nn.Linear(96,384),nn.GELU(),nn.Linear(384,96)); nn.init.zeros_(net[3].weight); nn.init.zeros_(net[3].bias)
    A=a.flatten(0,1); base=torch.cat([A,torch.ones(len(A),1)],1)@W; Q=F.log_softmax(m.hd(m.n(y.flatten(0,1))),-1); st=800
    with torch.enable_grad():
        o=torch.optim.AdamW(net.parameters(),2e-3); sc=torch.optim.lr_scheduler.OneCycleLR(o,3e-3,total_steps=st)
        for _ in range(st):
            i=torch.randint(0,len(A),(2048,)); q=lp(base[i]+net(A[i])); l=(Q[i].exp()*(Q[i]-q)).sum(-1).mean(); o.zero_grad(); l.backward(); o.step(); sc.step()
    return net
out=[]; OK={}
for B in (12,8):
    for k_,S in PL[B].items():
        if k_ in('solveur, ordre libre','prog dynamique'): continue
        a,b=feats(S,Xf),feats(S,Xt); W=ridge(a,Yf); lin=torch.cat([b,torch.ones(*b.shape[:2],1)],-1)@W; net=mlp(a,Yf,W); r=dict(budget=B,methode=k_,cout=round(cost(S),1),couches_calculees=sum(map(len,S)))
        for nm,h in (('brut',b),('lineaire',lin),('mlp',lin+net(b))):
            p=m.hd(m.n(h)).argmax(-1); OK[B,k_,nm]=(p==tt).float().mean(1).numpy(); r['accord_'+nm]=round(100*(p==tt).float().mean().item(),1); r['exactitude_'+nm]=round(100*(p[:,:-1]==nx).float().mean().item(),1)
        r['plan']=json.dumps(S); out.append(r); print({k:v for k,v in r.items() if k!='plan'},flush=True)
df=pd.DataFrame(out); df.to_csv('ordonnancement_mini_modele.csv',index=False)
print('exactitude complet',round(100*(tt[:,:-1]==nx).float().mean().item(),1))
rng=np.random.default_rng(0)
for B in (12,8):
    for nm in('brut','mlp'):
        for ref in('groupes paralleles reguliers','suppression gloutonne','recherche locale (900 essais)'):
            d=100*(OK[B,'solveur, ordre conserve',nm]-OK[B,ref,nm]); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]; print(B,nm,'solveur -',ref,round(d.mean(),1),np.percentile(bs,[2.5,97.5]).round(1))

