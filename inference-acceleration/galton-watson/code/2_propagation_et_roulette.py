import torch,os,math,numpy as np,pandas as pd,time,json,torch.nn as nn,torch.nn.functional as F
from transformers import LlamaForCausalLM
C=os.environ['CS_WORKDIR']+'/.cache/'; torch.set_num_threads(4); T=256; L=16
m=LlamaForCausalLM.from_pretrained(C+'gw_llama').eval(); m.requires_grad_(False); D=torch.load(C+'gw_data.pt'); W=m.lm_head.weight.detach().clone()
win=lambda x,n:torch.stack([x[j:j+T] for j in np.linspace(0,len(x)-T-1,n).astype(int)]).long()
lay=m.model.layers; PE=m.model.rotary_emb(torch.zeros(1,1,128),torch.arange(T)[None])
def run(ids,w=None,h=None,start=0,states=False):      # w[l] : poids applique a l'increment de la couche l (0 = couche non calculee)
    h=m.model.embed_tokens(ids) if h is None else h; S=[h]
    for l in range(start,L):
        if w is None: h=lay[l](h,position_embeddings=PE)
        elif w[l]!=0: h=h+w[l]*(lay[l](h,position_embeddings=PE)-h)
        S.append(h)
    return S if states else h
pr=lambda h:(m.model.norm(h)@W.T).softmax(-1)
with torch.no_grad():
    ids=win(D['test'],24); S=run(ids,states=True); P=pr(S[-1]); ref=m(ids).logits.softmax(-1); print('controle reimplementation',float((P-ref).abs().max()))
    tg=ids[:,1:]; print('exactitude du modele complet',float((P[:,:-1].argmax(-1)==tg).float().mean()))
    en=lambda a,b:((a-b).pow(2).sum(-1)/b.pow(2).sum(-1)).mean().item()
    tv=lambda q:float((q-P).clamp(min=0).sum(-1).mean()); ag=lambda q:float((q.argmax(-1)==P.argmax(-1)).float().mean())*100
    # A. une couche sautee : energie relative de l'erreur a chaque etage suivant
    A=np.full((L,L+1),np.nan)
    for l in range(L):
        w=[1.]*L; w[l]=0; s=run(ids,w,states=True)
        for j in range(l+1,L+1): A[l,j]=en(s[j],S[j])
    R=A[:,1:]/A[:,:-1]; fac=pd.DataFrame(A,index=[f'saut {l}' for l in range(L)]); fac.to_csv('gw_propagation.csv')
    print('energie relative (%) a la naissance, a la fin, et facteur total'); print(pd.DataFrame({'naissance':[A[l,l+1]*100 for l in range(L)],'fin':A[:,L]*100,'facteur':[A[l,L]/A[l,l+1] for l in range(L)]}).round(2).to_string())
    print('facteur moyen par etage (taux de reproduction)',{j:(round(float(np.nanmean(R[:,j])),2),round(float(np.nanmin(R[:,j])),2),round(float(np.nanmax(R[:,j])),2)) for j in range(1,L)})
    # B. propriete de branchement : les lignees sont-elles independantes (energies additives) ?
    g=np.random.default_rng(0); rows=[]
    for n in (2,4,6,8):
        for r in range(12):
            K=g.choice(np.arange(1,15),n,replace=False); w=[1.]*L
            for k in K: w[k]=0
            rows.append(dict(n=n,mesure=en(run(ids,w),S[-1]),somme=sum(A[k,L] for k in K)))
    b=pd.DataFrame(rows); b['rapport']=b.mesure/b.somme; print(b.groupby('n').rapport.describe()[['mean','min','max']].round(2)); b.to_csv('gw_additivite.csv',index=False)
    # C. contamination : une seule position abimee (couche l sautee a la position 64), nombre de positions touchees ensuite
    rows=[]
    for l in (1,4,8,12):
        h=S[l+1].clone(); h[:,64]=S[l][:,64]; s=run(ids,h=h,start=l+1,states=True)
        for th in (1e-4,1e-3,1e-2):
            rows.append(dict(couche=l,seuil=th,**{f'etage {l+1+j}':round(float((((s[j]-S[l+1+j]).pow(2).sum(-1)/S[l+1+j].pow(2).sum(-1))>th).float().sum(1).mean()),1) for j in range(len(s))}))
    c=pd.DataFrame(rows); print(c.to_string()); c.to_csv('gw_contamination.csv',index=False)
    # D. roulette russe sur les couches
    rows=[]
    for cible in (8,12):
        p=(cible-2)/14; acc={'roulette avec poids 1/p':[], 'roulette sans poids':[]}
        for r in range(16):
            keep=g.random(14)<p
            for nom,po in (('roulette avec poids 1/p',1/p),('roulette sans poids',1.)):
                q=pr(run(ids,[1.]+[po*float(k) for k in keep]+[1.])); acc[nom].append(q); rows.append(dict(couches=cible,methode=nom,tirages=1,TV=tv(q),accord=ag(q)))
        for nom,v in acc.items():
            for M in (4,16):
                for i in range(0,16,M): q=sum(v[i:i+M])/M; rows.append(dict(couches=cible,methode=nom,tirages=M,TV=tv(q),accord=ag(q)))
        reg=[1.]*L; 
        for k in np.linspace(1,14,L-cible).round().astype(int): reg[k]=0
        q=pr(run(ids,reg)); rows.append(dict(couches=cible,methode='saut regulier fixe',tirages=1,TV=tv(q),accord=ag(q)))
        q=pr(S[cible]); rows.append(dict(couches=cible,methode='premieres couches',tirages=1,TV=tv(q),accord=ag(q)))
    d=pd.DataFrame(rows); d=d.groupby(['couches','methode','tirages'])[['TV','accord']].mean().round(3); print(d.to_string()); d.to_csv('gw_roulette_couches.csv')
