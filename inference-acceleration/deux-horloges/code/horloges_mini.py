#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-25 19:02 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_7hc54sesccc7vjpg9k17eb20j1 · succeeded ─────────────────────────────────────────────

import os,time,json,torch,torch.nn as nn,torch.nn.functional as F,numpy as np,pandas as pd
C=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(C+'mini.py').read()); torch.manual_seed(0); torch.set_num_threads(4)
m=GPT(); m.load_state_dict(torch.load(C+'mini.pt')); m.eval().requires_grad_(False); D=torch.load(C+'data.pt')
A,Cc,Lr,d,T=4,4,24,96,128; B0=Lr-Cc           # A couches rapides au debut, Cc a la fin, B0-A au milieu
def win(x,n,seed):
    g=torch.Generator().manual_seed(seed); i=torch.randint(0,len(x)-T,(n,),generator=g); return torch.stack([x[j:j+T] for j in i]).long()
X={'fit':win(D['fit'],3000,1),'val':win(D['val'],300,2),'te':win(D['te'],800,3)}
pos=torch.arange(T)
def exact(x):
    H=m.states(x); return H
def late(E,y,t0,own):   # y: etat approche a l'entree de la couche B0 ; E: etats exacts ; t0[t]: derniere position rafraichie
    n=y.shape[1]; q=pos[:n,None]; k=pos[None,:n]
    mE=(k<=t0[:n,None]); mA=(k>t0[:n,None])&(k<=q); mask=torch.cat([mE,mA],1) if not own else None
    for i in range(B0,Lr):
        b=m.bl[i]; Bz=y.shape[0]; sh=lambda z:[u.view(Bz,n,b.h,-1).transpose(1,2) for u in b.qkv(b.n1(z)).chunk(3,-1)]
        q_,k_,v_=sh(y)
        if own: o=F.scaled_dot_product_attention(q_,k_,v_,is_causal=True)
        else:
            _,ke,ve=sh(E[i][:,:n]); o=F.scaled_dot_product_attention(q_,torch.cat([ke,k_],2),torch.cat([ve,v_],2),attn_mask=mask)
        y=y+b.o(o.transpose(1,2).reshape(Bz,n,d)); y=y+b.b(F.gelu(b.a(b.n2(y))))
    return m.hd(m.n(y))
class Sc(nn.Module):
    """kind: exit (lecture sur h_{A+Cc}), saut (h_A), lent (h_A + dernier etat exact du milieu), temoin (h_A + h_A(t0))"""
    def __init__(s,kind):
        super().__init__(); s.kind=kind; f={'exit':d,'saut':d,'lent':3*d,'temoin':2*d}[kind.split('_')[0]]
        s.lag=nn.Embedding(8,f); nn.init.zeros_(s.lag.weight); s.lin=nn.Linear(f,d); nn.init.zeros_(s.lin.weight); nn.init.zeros_(s.lin.bias)
        s.net=nn.Sequential(nn.RMSNorm(f),nn.Linear(f,4*d),nn.GELU(),nn.Linear(4*d,d)); nn.init.zeros_(s.net[3].weight)
    def forward(s,H,t0):
        k=s.kind.split('_')[0]; n=H[0].shape[1]; lag=pos[:n]-t0[:n]; h=H[A+Cc] if k=='exit' else H[A]; u=[h]
        if k in('lent','temoin'): u.append(H[A][:,t0[:n]])
        if k=='lent': u.append(H[B0][:,t0[:n]])
        u=torch.cat(u,-1)+s.lag(lag); y=h+s.lin(u)+s.net(u)
        return m.hd(m.n(y)) if k=='exit' else late(H,y,t0,s.kind.endswith('_nonrepare'))
def clock(r,ph): p=pos+ph; return (pos-(p%r)).clamp(min=0)
def evalu(s,x,r):
    ag=torch.zeros(8,2); kl=0.;n=0; runs=[]
    with torch.no_grad():
        for b in x.split(100):
            H=exact(b); P=m.hd(m.n(H[-1]))
            for ph in ((0,) if r==8 else (0,)):
                t0=clock(r,ph); q=s(H,t0); lag=pos-t0; ok=(q.argmax(-1)==P.argmax(-1)); sel=(pos>=16)&(lag>0)
                for j in range(1,r): z=ok[:,(pos>=16)&(lag==j)]; ag[j]+=torch.tensor([z.sum(),z.numel()])
                p=F.log_softmax(P[:,sel],-1); kl+=(p.exp()*(p-F.log_softmax(q[:,sel],-1))).sum().item(); n+=int(sel.sum())*len(b)
                st=[t for t in range(16,T-r+1) if t%r==0]; w=torch.stack([ok[:,t+1:t+r].long().cumprod(1).sum(1) for t in st],1); runs.append(w.float())
    return dict(accord_rapide=100*float(ag[1:r,0].sum()/ag[1:r,1].sum()),kl=kl/n,par_retard=[round(100*float(ag[j,0]/ag[j,1]),1) for j in range(1,r)],suite=float(torch.cat(runs).mean()))
MOD={};out=[]
def train(kind,steps=1500):
    torch.manual_seed(0); s=Sc(kind); o=torch.optim.AdamW(s.parameters(),2e-3,weight_decay=.05); sc=torch.optim.lr_scheduler.OneCycleLR(o,3e-3,total_steps=steps); t=time.time()
    for k in range(steps):
        b=X['fit'][torch.randint(0,3000,(24,))]; r=int(torch.randint(2,9,(1,))); t0=clock(r,int(torch.randint(0,r,(1,))))
        with torch.no_grad(): H=exact(b); p=F.log_softmax(m.hd(m.n(H[-1])),-1)
        sel=pos>t0; q=F.log_softmax(s(H,t0)[:,sel],-1); l=(p[:,sel].exp()*(p[:,sel]-q)).sum(-1).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(s.parameters(),1.); o.step(); sc.step()
    s.requires_grad_(False); MOD[kind]=s
    for r in (2,4,8):
        e=evalu(s,X['te'],r); c=(r-1)*(A+Cc)+Lr; e.update(methode=kind,r=r,accord_total=(100+(r-1)*e['accord_rapide'])/r,couches_par_token=c/r,couches_par_token_verifie=c/(1+e['suite'])); out.append(e); print(json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in e.items()}),flush=True)
    print(kind,round(time.time()-t),'s',flush=True)
for k in ('exit','saut','temoin','lent','saut_nonrepare'): train(k)
torch.save({k:v.state_dict() for k,v in MOD.items()},C+'horloges.pt'); pd.DataFrame(out).to_csv('horloges_mini_modele.csv',index=False); print('FIN')

