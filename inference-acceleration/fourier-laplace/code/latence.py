# Latence d'un pas de decodage (1 token, cache KV), dimensions de SmolLM2-135M (poids aleatoires : la latence n'en depend pas)
import torch,time,pandas as pd,torch.nn.functional as F
torch.set_num_threads(4); torch.manual_seed(0)
d,nh,nkv,dh,ff,NL,Vv=576,9,3,64,1536,30,49152
Wq,Wk,Wv,Wo=[torch.randn(a,b)/24 for a,b in ((d,nh*dh),(d,nkv*dh),(d,nkv*dh),(nh*dh,d))]; Wg,Wu,Wd=torch.randn(d,ff)/24,torch.randn(d,ff)/24,torch.randn(ff,d)/40; E=torch.randn(Vv,d)/24
K=4; lam=torch.tensor([.5,.8,.95,.99]); a=torch.ones(K)
def step(x,Kc,Vc,S,Z,nconv):
    # nconv groupes KV (sur 3) remplaces par des filtres de Laplace (K exponentielles) : etat S (K,dh) par groupe, pas de cache
    q=(x@Wq).view(nh,dh); k=(x@Wk).view(nkv,dh); v=(x@Wv).view(nkv,dh); na=nkv-nconv; out=[]
    if na:
        qa=q[:na*3].view(na,3,dh); o=F.scaled_dot_product_attention(qa,Kc[:na],Vc[:na]); out.append(o.reshape(-1,dh))
    if nconv:
        S.mul_(lam.view(1,K,1)).add_(v[na:,None]); Z.mul_(lam.view(1,K)).add_(1)
        o=(a.view(1,K,1)*S).sum(1)/(a*Z).sum(1,keepdim=True); out.append(o.repeat_interleave(3,0))
    o=torch.cat(out).reshape(-1)@Wo; x=x+o; z=x; return x+(F.silu(z@Wg)*(z@Wu))@Wd
rows=[]
with torch.no_grad():
    for n in (512,2048,8192,32768):
        for nconv in (0,1,2,3):
            Kc=torch.randn(nkv-nconv,n,dh); Vc=torch.randn(nkv-nconv,n,dh); S=torch.zeros(nconv,K,dh); Z=torch.zeros(nconv,K); x=torch.randn(d)
            for _ in range(5): step(x,Kc,Vc,S,Z,nconv)
            t=time.perf_counter(); R=60
            for _ in range(R): y=step(x,Kc,Vc,S,Z,nconv)
            ms=(time.perf_counter()-t)/R*1000
            rows.append(dict(contexte=n,groupes_KV_convertis=f'{nconv}/3',ms_par_couche=ms))
    t=time.perf_counter()
    for _ in range(30): E@x
    ms_out=(time.perf_counter()-t)/30*1000
df=pd.DataFrame(rows); df['ms_par_token_30_couches']=df.ms_par_couche*NL+ms_out
base=df[df.groupes_KV_convertis=='0/3'].set_index('contexte').ms_par_token_30_couches; df['acceleration']=base.loc[df.contexte].values/df.ms_par_token_30_couches
df['memoire_cache_KV_Mo']=[2*int(g[0]) and 0 or 0 for g in df.groupes_KV_convertis]
df['memoire_cache_KV_Mo']=(3-df.groupes_KV_convertis.str[0].astype(int))*2*df.contexte*dh*4*NL/1e6
print('couche de sortie ms',round(ms_out,2)); print(df.round(2).to_string(index=False)); df.round(3).to_csv('latence_laplace.csv',index=False)
