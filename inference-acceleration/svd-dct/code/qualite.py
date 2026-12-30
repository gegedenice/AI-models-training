from commun import *; import pandas as pd,time
part=int(sys.argv[1]); torch.set_num_threads(1); m,tok=modele(); X=textes(tok,['sympy','networkx','sklearn'],32); P=logits(m,X)
W0={n:x.weight.detach().clone() for n,x in lineaires(m)}
@torch.no_grad()
def mes(X):
    a=k=l=0
    for i in range(0,len(X),8):
        x=X[i:i+8]; p=P[i:i+8]; q=torch.log_softmax(m(x).logits,-1); a+=(p.argmax(-1)==q.argmax(-1)).float().sum().item(); k+=(p.exp()*(p-q)).sum().item(); l-=q[:,:-1].gather(-1,x[:,1:,None]).sum().item()
    return dict(accord=100*a/X.numel(),KL=k/X.numel(),perplexite=math.exp(l/X[:,1:].numel()))
rows=[dict(methode='reference',reglage='',bits=float('nan'),err=0,**mes(X))]
def essai(nom,reg,f):
    t=time.time(); b=e=s=N=0
    for n,x in lineaires(m):
        R,bb=f(n,W0[n]); x.weight.data=R; k=R.numel(); b+=bb*k; N+=k; e+=(R-W0[n]).pow(2).sum().item(); s+=W0[n].pow(2).sum().item()
    rows.append(dict(methode=nom,reglage=reg,bits=b/N,err=100*e/s,**mes(X))); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in rows[-1].items()},round(time.time()-t,1),flush=True)
if part==0:
    print(rows[0])
    for f in (.9,.75,.5,.25): essai('SVD',f'{f:.0%} des nombres',lambda n,W:svd(W,f))
    for b in (4,3,2): essai('quantification',f'{b} bits',lambda n,W:quant(W,b))
if part==1:
    torch.set_grad_enabled(False)
    C={}; H=[x.register_forward_pre_hook(lambda _,a,n=n:C.__setitem__(n,C.get(n,0)+a[0].reshape(-1,a[0].shape[-1]).T@a[0].reshape(-1,a[0].shape[-1]))) for n,x in lineaires(m)]
    Xc=textes(tok,['scipy','statsmodels'],96); [m.model(x) for x in Xc.split(8)]; [h.remove() for h in H]; S={}
    for n,c in C.items(): c=c.double()/Xc.numel(); c+=1e-3*c.diagonal().mean()*torch.eye(len(c)); L=torch.linalg.cholesky(c); S[n]=(L.float(),torch.linalg.inv(L).float())
    for f in (.9,.75,.5,.25): essai('SVD ponderee par les activations',f'{f:.0%} des nombres',lambda n,W:svd(W,f,S[n]))
if part==2:
    for p in (.3,.6,1.2,2.): essai('JPEG : DCT 8x8 + pas uniforme + entropie',f'pas {p}',lambda n,W:jpeg(W,p))
if part==3:
    for p in (.3,.6,1.2,2.): essai('meme chose sans DCT',f'pas {p}',lambda n,W:jpeg(W,p,dct=False))
    for p in (.3,.6): essai('JPEG avec sa table (hautes frequences sacrifiees)',f'pas {p}',lambda n,W:jpeg(W,p,table=True))
pd.DataFrame(rows).to_csv(f'/tmp/w/out/q{part}.csv',index=False)
