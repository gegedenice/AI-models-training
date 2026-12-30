#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-29 10:10 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_ba1rzt1h6w9zds880bnf6rxb2j · succeeded ─────────────────────────────────────────────
import os,glob,random,time,math,sysconfig,sys,torch
from transformers import LlamaConfig,LlamaForCausalLM
from tokenizers import Tokenizer,models,trainers,pre_tokenizers
C=os.environ['CS_WORKDIR']+'/.cache/'; os.makedirs(C,exist_ok=True)
random.seed(0);torch.manual_seed(0);torch.set_num_threads(4)
roots=[sysconfig.get_paths()['stdlib']]+[p for p in sys.path if p.endswith('-packages')]
fs=sorted({f for r in roots for f in glob.glob(r+'/**/*.py',recursive=True) if 3000<os.path.getsize(f)<150000}); random.shuffle(fs); fs=fs[:7000]
rd=lambda f:open(f,errors='ignore').read()
n=len(fs); cut={'train':(0,.6),'fit':(.6,.85),'val':(.85,.9),'test':(.9,1)}
tk=Tokenizer(models.BPE()); tk.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.train_from_iterator((rd(f) for f in fs[:1200]),trainers.BpeTrainer(vocab_size=4096,special_tokens=['<e>'],show_progress=False))
D={}
for k,(a,b) in cut.items():
    ids=[]
    for i in range(int(a*n),int(b*n),100):
        for e in tk.encode_batch([rd(f) for f in fs[i:min(i+100,int(b*n))]]): ids+=[0]+e.ids
    D[k]=torch.tensor(ids,dtype=torch.int32)
torch.save(D,C+'gw_data.pt'); print('fichiers',n,{k:len(v) for k,v in D.items()},flush=True)
T=256
cfg=LlamaConfig(vocab_size=4096,hidden_size=128,intermediate_size=384,num_hidden_layers=16,num_attention_heads=4,num_key_value_heads=2,tie_word_embeddings=True,max_position_embeddings=1024)
m=LlamaForCausalLM(cfg); print('params',sum(p.numel() for p in m.parameters()))
opt=torch.optim.AdamW(m.parameters(),3e-3,betas=(.9,.95),weight_decay=.05); LIM=1200; t0=time.time(); st=0; ls=[]; tr=D['train']
while time.time()-t0<LIM:
    f=(time.time()-t0)/LIM; lr=3e-3*min(1,(st+1)/100)*(.03+.97*.5*(1+math.cos(math.pi*f)))
    for g in opt.param_groups: g['lr']=lr
    i=torch.randint(0,len(tr)-T-1,(16,)); b=torch.stack([tr[j:j+T] for j in i]).long()
    l=m(input_ids=b,labels=b).loss; opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); ls.append(l.item()); st+=1
    if st%200==0: print(st,round(time.time()-t0),round(sum(ls[-100:])/100,3),flush=True)
m.save_pretrained(C+'gw_llama'); print('fin',st,sum(ls[-100:])/100)

# ── cell 2 · run_cjqa5h49gmp48q5q8dxhe992p2 · succeeded ─────────────────────────────────────────────
exec(open('2_propagation_et_roulette.py').read())

# ── cell 3 · run_3ystwy9y5mfqtjmrxc2a0zsark · succeeded ─────────────────────────────────────────────
exec(open('3_sortie_au_sort.py').read())

# ── cell 4 · run_sy4kwzw49jk9xe6mezdtbn4bnv · succeeded ─────────────────────────────────────────────
with torch.no_grad():
    # choix des couches sur la validation, mesure sur le test
    iv=win(D['val'],24); Sv=run(iv,states=True); fin=np.array([en(run(iv,[float(j!=l) for j in range(L)]),Sv[-1]) for l in range(L)])
    ids=win(D['test'],24); S=run(ids,states=True); P=pr(S[-1]); rows=[]; g2=np.random.default_rng(1)
    for cible in (8,12):
        n=L-cible; best=np.argsort(fin[1:15])[:n]+1
        def mes(nom,ks): 
            w=[1.]*L
            for k in ks: w[k]=0
            h=run(ids,w); q=pr(h); rows.append(dict(couches=cible,choix=nom,sautees=' '.join(map(str,sorted(int(k) for k in ks))),energie_predite=fin[list(ks)].sum(),energie=en(h,S[-1]),TV=tv(q),accord=ag(q)))
        mes('additif (moindres erreurs)',best)
        for r in range(40): mes('hasard',g2.choice(np.arange(1,15),n,replace=False))
    a=pd.DataFrame(rows); a.to_csv('gw_choix_couches.csv',index=False); print(a[a.choix!='hasard'].round(3).to_string())
    for c_,x in a[a.choix=='hasard'].groupby('couches'): print(c_,x[['energie_predite','energie','TV','accord']].describe().loc[['mean','min','max']].round(3).to_string(),'\nSpearman predit/mesure',round(x.energie_predite.corr(x.energie,method='spearman'),2),'predit/TV',round(x.energie_predite.corr(x.TV,method='spearman'),2))

# ── cell 5 · run_16hb9yf0d61qd1hfenv1rdmgd1 · succeeded ─────────────────────────────────────────────
torch.manual_seed(1); rg=np.random.default_rng(0); CT=[]
boot=lambda x:np.percentile([x[rg.integers(0,len(x),len(x))].mean() for _ in range(2000)],[2.5,97.5]).round(3).tolist()
for k,lam in ((6,8),(10,8)):
    # references entrainees aussi longtemps que la tete a renvoi (3000 + 3 x 1500 pas) et porte plus longue
    net=fit(fit(Tete(),k,kl,3000),k,tvl,4500,1.5e-3); pt=porte(net,k,3000)
    def f(h,p): q=net(h)[0].softmax(-1); return (q-p).clamp(min=0).sum(-1),pt(h,q)
    (tvv,pv),(tvt,pt_)=mesures(f,k,'val'),mesures(f,k,'test')
    dn=Tete(); dn.load_state_dict(torch.load(C+f'gw_renvoi_{k}_{lam}.pt'))
    def f2(h,p): a,d=dn(h); q=torch.cat([a,d],-1).softmax(-1)[:,:-1]; return q.sum(-1),(q-p).clamp(min=0).sum(-1)
    Mt,Ot=mesures(f2,k,'test')
    ths=np.quantile(pt_,np.linspace(.01,.6,300)); er=np.array([(tvt*(pt_<=t)).mean() for t in ths]); th=ths[np.argmin(abs(er-Ot.mean()))]; ex_=pt_<=th
    cv={('fixe',G):cout(np.ones_like(tvv),1-tvv,k,G).mean() for G in range(1,9)}; cv.update({('adaptatif',t):cout((pv<=t)*1.,1-tvv,k,24).mean() for t in np.linspace(.1,.9,17)})
    b=min(cv,key=cv.get); cs=cout(np.ones_like(tvt),1-tvt,k,b[1]) if b[0]=='fixe' else cout((pt_<=b[1])*1.,1-tvt,k,24)
    le=4 if k==6 else 8; ce=PW[(k,'renvoi exact','',le)]
    r=dict(K=k,TV_tete=float(tvt.mean()),renvoi_saute=float(Mt.mean()),renvoi_erreur=float(Ot.mean()),seuil_saute=float(ex_.mean()),seuil_erreur=float((tvt*ex_).mean()),IC_ecart_saute=boot(Mt.mean(1)-ex_.mean(1)),IC_erreur_renvoi=boot(Ot.mean(1)),speculatif=str(b),cout_speculatif=float(cs.mean()),cout_renvoi_exact=float(ce.mean()),IC_ecart_cout=boot(ce-cs),erreur_p99=float(np.quantile(Ot,.99)))
    CT.append(r); print(json.dumps(r,indent=1),flush=True)
    # loi obtenue, par tirage reel : emettre depuis q, sinon tirer dans le reste (p-q)+
    with torch.no_grad():
        H,Z=E['test']; i=torch.randint(0,len(Z),(64,)); p=(Z[i]@W.T).softmax(-1); a,d=dn(H[k][i]); qq=torch.cat([a,d],-1).softmax(-1); q=qq[:,:-1]; res_=(p-q).clamp(min=0); loi=q+qq[:,-1:]*res_/res_.sum(-1,keepdim=True)
        n_=200000; x=torch.multinomial(qq,n_,replacement=True); y=torch.multinomial(res_,n_,replacement=True); z=torch.where(x==4096,y,x); emp=torch.zeros_like(p).scatter_add_(1,z,torch.ones_like(z,dtype=torch.float))/n_; ctl=torch.zeros_like(p).scatter_add_(1,torch.multinomial(p,n_,replacement=True),torch.ones_like(z,dtype=torch.float))/n_
        t_=lambda u,v:float((u-v).abs().sum(-1).mean()/2); print('TV loi calculee vs complet',t_(loi,p),'depassement',float((q-p).clamp(min=0).sum(-1).mean()),'| tirages vs loi calculee',t_(emp,loi),'bruit de tirage seul',t_(ctl,p))
pd.DataFrame(CT).to_csv('gw_controles.csv',index=False)

