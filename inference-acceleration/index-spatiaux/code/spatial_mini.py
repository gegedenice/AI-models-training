#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-28 16:30 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_10vg2g34rx7b07w3vx9ns4bgpm · succeeded ─────────────────────────────────────────────
import os,glob,random,time,math,sysconfig,sys,torch
from transformers import LlamaConfig,LlamaForCausalLM
from tokenizers import Tokenizer,models,trainers,pre_tokenizers
C=os.environ['CS_WORKDIR']+'/.cache/'; os.makedirs(C,exist_ok=True)
random.seed(0);torch.manual_seed(0);torch.set_num_threads(4)
roots=[sysconfig.get_paths()['stdlib']]+[p for p in sys.path if p.endswith('-packages')]
fs=sorted({f for r in roots for f in glob.glob(r+'/**/*.py',recursive=True) if 3000<os.path.getsize(f)<150000}); random.shuffle(fs); fs=fs[:7000]
rd=lambda f:open(f,errors='ignore').read()
n=len(fs); cut={'train':(0,.6),'fit':(.6,.75),'val':(.75,.78),'rel':(.78,.89),'thr':(.89,.93),'test':(.93,1)}
tk=Tokenizer(models.BPE()); tk.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.train_from_iterator((rd(f) for f in fs[:1200]),trainers.BpeTrainer(vocab_size=4096,special_tokens=['<e>'],show_progress=False))
D={}
for k,(a,b) in cut.items():
    ids=[]
    for i in range(int(a*n),int(b*n),100):
        for e in tk.encode_batch([rd(f) for f in fs[i:min(i+100,int(b*n))]]): ids+=[0]+e.ids
    D[k]=torch.tensor(ids,dtype=torch.int32)
torch.save(D,C+'toy_data.pt'); print('fichiers',n,{k:len(v) for k,v in D.items()},flush=True)
T=256
cfg=LlamaConfig(vocab_size=4096,hidden_size=128,intermediate_size=384,num_hidden_layers=16,num_attention_heads=4,num_key_value_heads=2,tie_word_embeddings=True,max_position_embeddings=1024)
m=LlamaForCausalLM(cfg); print('params',sum(p.numel() for p in m.parameters()))
opt=torch.optim.AdamW(m.parameters(),3e-3,betas=(.9,.95),weight_decay=.05); LIM=1000; t0=time.time(); st=0; ls=[]; tr=D['train']
while time.time()-t0<LIM:
    f=(time.time()-t0)/LIM; lr=3e-3*min(1,(st+1)/100)*(.03+.97*.5*(1+math.cos(math.pi*f)))
    for g in opt.param_groups: g['lr']=lr
    i=torch.randint(0,len(tr)-T-1,(16,)); b=torch.stack([tr[j:j+T] for j in i]).long()
    l=m(input_ids=b,labels=b).loss; opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); ls.append(l.item()); st+=1
    if st%200==0: print(st,round(time.time()-t0),round(sum(ls[-100:])/100,3),flush=True)
m.save_pretrained(C+'toy_llama'); print('fin',st,sum(ls[-100:])/100)

# ── cell 2 · run_mgv4z5ape6d8kxstx6gds3bj4w · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import torch,json,os,numpy as np,pandas as pd,time,torch.nn.functional as F
    torch.set_grad_enabled(False); torch.set_num_threads(4)
    W0=os.environ['CS_WORKDIR']; C=W0+'/.cache/'
    src=open(W0+'/code/spatial_analyse.py').read(); exec(src)
    from transformers import LlamaForCausalLM
    m=LlamaForCausalLM.from_pretrained(C+'toy_llama').eval(); D=torch.load(C+'toy_data.pt'); T=256; W=m.lm_head.weight.detach().clone(); L=16
    NW=dict(fit=1000,val=60,rel=600,thr=250,test=400)
    def win(x,n):
        a=np.linspace(0,len(x)-T-1,n).astype(int); return torch.stack([x[j:j+T] for j in a]).long()
    KS=(6,8,10,12,14)
    def etats(ids):
        H={k:[] for k in KS}; Z=[]
        for b in ids.split(50):
            o=m.model(b,output_hidden_states=True); Z.append(o.last_hidden_state.flatten(0,1))
            for k in KS: h=o.hidden_states[k]; H[k].append((h/h.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()).flatten(0,1))
        return {k:torch.cat(v) for k,v in H.items()},torch.cat(Z)
    E={};Z={};
    for s,n in NW.items():
        ids=win(D[s],n); print(s,len(D[s]),end=' '); e,z=etats(ids); E[s]=e; Z[s]=z
        if s=='test': print('exactitude complet',((z@W.T).argmax(-1).view(n,T)[:,:-1]==ids[:,1:]).float().mean().item())
    idx=index_sortie(Z['test'][torch.randperm(len(Z['test']))[:2000]],W,Cs=(64,256,1024)); print('INDEX',json.dumps(idx,ensure_ascii=False),flush=True)
    R=[];LE=[];CO=[]
    for k in KS:
        le,o,c,inf=analyse(k,{s:E[s][k] for s in E},Z,W,NW,steps=1000); R+=o; LE.append(dict(k=k,**le)); CO.append((k,c))
        log(k,inf); print(json.dumps({a:round(b,1) for a,b in le.items()},ensure_ascii=False)); 
        d=pd.DataFrame(o); print(d.pivot(index='critere',columns='cible',values='couverture_a_cible').join(d[d.cible==.98].set_index('critere')[['couverture','accord_obtenu']]).to_string()); print(json.dumps(c,ensure_ascii=False),flush=True)
        json.dump(dict(R=R,LE=LE,CO=CO,idx=idx),open(C+'toy_res.json','w'))
except Exception:
    __import__("builtins").print("cell 2 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 3 · run_x2psarjbwmrg5gssdndkd4hzej · succeeded ─────────────────────────────────────────────
src=open(W0+'/code/spatial_analyse.py').read(); exec(src)
print('exactitude complet',.3437)
R=[];LE=[];CO=[]
for k in (6,10,14):
    le,o,c,inf=analyse(k,{s:E[s][k] for s in E},Z,W,NW,steps=1000); R+=o; LE.append(dict(k=k,**le)); CO.append((k,c))
    log(k,inf); print(json.dumps({a:round(b,1) for a,b in le.items()},ensure_ascii=False))
    d=pd.DataFrame(o); print(d.pivot(index='critere',columns='cible',values='couverture_a_cible').join(d[d.cible==.98].set_index('critere')[['couverture','accord_obtenu']]).to_string()); print(json.dumps(c,ensure_ascii=False),flush=True)
    json.dump(dict(R=R,LE=LE,CO=CO,idx=idx),open(C+'toy_res.json','w'))
pd.DataFrame(R).to_csv('arret_mini_modele.csv',index=False); pd.DataFrame(LE).to_csv('lecture_mini_modele.csv',index=False)

# ── cell 4 · run_v13s7gnzty048st1x1bzrqchqx · succeeded ─────────────────────────────────────────────
def base_equilibree(W,Zc,eq=True):
    # W.z = (W A).(A^-1 z) pour toute A inversible ; A choisie pour que tokens et etats aient la meme covariance, axes tries par poids
    Sw=(W.T@W/len(W)).double(); Sz=(Zc.T@Zc/len(Zc)).double(); I=torch.eye(len(Sw),dtype=torch.float64)
    if not eq: Q=torch.linalg.eigh(Sw)[1].flip(1); return Q.float(),Q.float()
    Lw=torch.linalg.cholesky(Sw+1e-6*Sw.diagonal().mean()*I); Lz=torch.linalg.cholesky(Sz+1e-6*Sz.diagonal().mean()*I)
    U,s,Vt=torch.linalg.svd(Lw.T@Lz); A=torch.linalg.solve(Lw.T,U)*s.sqrt(); Ai=(Lz@Vt.T)/s.sqrt()     # A Ai^T = I
    A=torch.linalg.inv(Ai).T
    return A.float(),Ai.float()   # w' = w A ; z' = z Ai
def verifies(W,z,Zc,C,r,eq):
    M=Zc.mean(0,keepdim=True) if C==1 else (torch.zeros(1,W.shape[1]) if C==0 else kmoyennes(Zc,C)); a=cellule(z,M); T_=M@W.T; R=Zc-M[cellule(Zc,M)]; A,Ai=base_equilibree(W,R,eq); w=W@A; y=(z-M[a])@Ai
    b=T_[a]+y[:,:r]@w[:,:r].T+y[:,r:].norm(dim=1,keepdim=True)*w[:,r:].norm(dim=1); ex=z@W.T; assert (b-ex).min()>-1e-2, float((b-ex).min())
    return 100*(b>=ex.max(1,keepdim=True).values-1e-3).float().mean().item()
g=torch.Generator().manual_seed(0); z=Z['test'][torch.randperm(len(Z['test']),generator=g)[:2000]]; Zc=Z['rel']; rows=[]
for eq in (False,True):
    for C_ in (0,1,64,1024):
        rows.append(dict(metrique='equilibree' if eq else 'initiale',origines=C_,**{f'r={r}':round(verifies(W,z,Zc,C_,r,eq),2) for r in (0,8,16,32,64)}))
df=pd.DataFrame(rows); print(df.to_string()); df.to_csv('index_exact_mini_modele.csv',index=False)

