torch.manual_seed(0); KS=(6,10); NW=dict(fit=5000,val=150,test=400); E={}
rms=lambda h:h/h.pow(2).mean(-1,keepdim=True).add(1e-6).sqrt()
with torch.no_grad():
    for s,n in NW.items():
        ids=win(D[s],n); H={k:[] for k in KS}; Z=[]
        for b in ids.split(50):
            S=run(b,states=True); Z.append(m.model.norm(S[-1]))
            for k in KS: H[k].append(rms(S[k]))
        E[s]=({k:torch.cat(v).view(-1,128) for k,v in H.items()},torch.cat(Z).view(-1,128))
torch.save(E,C+'gw_etats.pt'); print('etats',{s:len(E[s][1]) for s in E},flush=True)
class Tete(nn.Module):
    def __init__(s): super().__init__(); s.a=nn.Linear(128,768); s.b=nn.Linear(768,128); s.n=nn.RMSNorm(128); s.d=nn.Linear(768,1); s.g=nn.Parameter(torch.tensor(float(W.norm(dim=1).mean()*0+1)))
    def forward(s,h):
        u=F.gelu(s.a(h)); z=s.n(h+s.b(u)); return s.g*F.linear(z*m.model.norm.weight,W),s.d(u)
def lot(k,bs=768):
    H,Z=E['fit']; i=torch.randint(0,len(Z),(bs,)); return H[k][i],(Z[i]@W.T).softmax(-1)
def fit(net,k,loss,steps,lr=2e-3,params=None):
    o=torch.optim.AdamW(params or net.parameters(),lr,weight_decay=.01)
    for t in range(steps):
        for g_ in o.param_groups: g_['lr']=lr*min(1,(t+1)/50)*.5*(1+math.cos(math.pi*t/steps))
        h,p=lot(k); l=loss(net,h,p); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); o.step()
    return net
import copy
kl=lambda n,h,p:-(p*n(h)[0].log_softmax(-1)).sum(-1).mean()
tvl=lambda n,h,p:(n(h)[0].softmax(-1)-p).clamp(min=0).sum(-1).mean()
def renvoi(lam):
    def f(n,h,p):
        a,d=n(h); q=torch.cat([a,d],-1).softmax(-1)[:,:-1]; return -q.sum(-1).mean()+lam*(q-p).clamp(min=0).sum(-1).mean()
    return f
class Porte(nn.Module):       # predit l'erreur TV de la tete a partir de l'etat et de la confiance
    def __init__(s): super().__init__(); s.f=nn.Sequential(nn.Linear(131,256),nn.GELU(),nn.Linear(256,1))
    def forward(s,h,q): e=-(q*q.clamp(min=1e-9).log()).sum(-1,keepdim=True); t=q.topk(2,-1).values; return s.f(torch.cat([h,e,t],-1)).sigmoid()[:,0]
def porte(net,k,steps=1200):
    P_=Porte()
    def l(n,h,p):
        with torch.no_grad(): q=net(h)[0].softmax(-1); y=(q-p).clamp(min=0).sum(-1)
        return F.mse_loss(n(h,q),y)
    return fit(P_,k,l,steps)
@torch.no_grad()
def mesures(f,k,s):
    H,Z=E[s]; O=[]
    for a,b in zip(H[k].split(4096),Z.split(4096)): O.append(f(a,(b@W.T).softmax(-1)))
    return [torch.cat(x).view(-1,T).numpy() for x in zip(*O)]
def cout(M,al,K,N):       # cout attendu en couches par token ; M proba d'emettre sans renvoi, al proba que le token emis soit garde, N longueur max
    B,T_=M.shape; Co=np.zeros((B,T_+N+2)); Mx=np.pad(M,((0,0),(0,N+1)),constant_values=0); ax=np.pad(al,((0,0),(0,N+1)),constant_values=1)
    for t in range(T_-1,-1,-1):
        tot=0; pe=1.; pa=1.; perdu=0.
        for n_ in range(N+1):
            d=(1-Mx[:,t+n_]) if n_<N else 1.
            tot=tot+pe*d*((n_+1)*K+(L-K)+perdu+pa*Co[:,t+n_+1])
            if n_<N: perdu=perdu+pa*(1-ax[:,t+n_])*Co[:,t+n_+1]; pa=pa*ax[:,t+n_]; pe=pe*Mx[:,t+n_]
        Co[:,t]=tot
    return Co[:,0]/T_
LAM=(2,4,8,16,32,64,128); RES=[]; PW={}; t0=time.time()
for k in KS:
    base=fit(Tete(),k,kl,3000); htv=fit(copy.deepcopy(base),k,tvl,1500,1e-3); gates={'KL':(base,porte(base,k)),'TV':(htv,porte(htv,k))}; print(k,'tetes',round(time.time()-t0),flush=True)
    for nom,(net,pt) in gates.items():
        def f(h,p):
            q=net(h)[0].softmax(-1); return (q-p).clamp(min=0).sum(-1),pt(h,q),q.max(-1).values,(q.argmax(-1)==p.argmax(-1)).float(),-(q*q.clamp(min=1e-9).log()).sum(-1)
        me={s:mesures(f,k,s) for s in ('val','test')}; tvv,pv,_,_,_=me['val']; tvt,pt_,cf,ac,en_=me['test']; print(k,nom,'TV moyenne',tvt.mean().round(3),'accord',ac.mean().round(3),flush=True)
        # sortie anticipee par seuil, sans verification
        for crit,vv,vt in (('erreur predite',pv,pt_),('confiance',-me['val'][2],-cf),('entropie',me['val'][4],en_)):
            for th in np.quantile(vv,np.linspace(.02,1,50)):
                RES.append(dict(K=k,methode='seuil '+crit,tete=nom,reglage=float(th),val_erreur=float((tvv*(vv<=th)).mean()),erreur=float((tvt*(vt<=th)).mean()),saute=float((vt<=th).mean()),cout=float(cout((vt<=th)*1.,np.ones_like(tvt),k,24).mean())))
        # decodage speculatif exact, brouillon = sortie anticipee
        for G in range(1,11): RES.append(dict(K=k,methode='speculatif longueur fixe',tete=nom,reglage=G,val_cout=float(cout(np.ones_like(tvv),1-tvv,k,G).mean()),erreur=0.,cout=float(cout(np.ones_like(tvt),1-tvt,k,G).mean())))
        for th in np.linspace(.1,.9,17):
            c_=cout((pt_<=th)*1.,1-tvt,k,24); PW[(k,'spec arret',nom,round(float(th),3))]=c_; RES.append(dict(K=k,methode='speculatif arret adaptatif',tete=nom,reglage=float(th),val_cout=float(cout((pv<=th)*1.,1-tvv,k,24).mean()),erreur=0.,cout=float(c_.mean())))
    # brouillon attenue : q = c p_k
    for c0 in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
        r=mesures(lambda h,p:((c0*base(h)[0].softmax(-1)-p).clamp(min=0).sum(-1),),k,'test')[0]; RES.append(dict(K=k,methode='attenuation uniforme',reglage=c0,erreur=float(r.mean()),saute=c0,cout=float(cout(np.full_like(r,c0),np.ones_like(r),k,24).mean())))
    net=copy.deepcopy(base)
    for lam in LAM:
        net=fit(net,k,renvoi(lam),1500,1.5e-3)
        def f(h,p): a,d=net(h); q=torch.cat([a,d],-1).softmax(-1)[:,:-1]; return q.sum(-1),(q-p).clamp(min=0).sum(-1)
        (Mv,Ov),(Mt,Ot)=mesures(f,k,'val'),mesures(f,k,'test'); al=lambda M,O:1-np.clip(O/np.maximum(M,1e-9),0,1)
        c1=cout(Mt,np.ones_like(Mt),k,24); c2=cout(Mt,al(Mt,Ot),k,24); PW[(k,'renvoi exact','',lam)]=c2; PW[(k,'renvoi','',lam)]=c1
        RES.append(dict(K=k,methode='jeton de renvoi',reglage=lam,val_erreur=float(Ov.mean()),erreur=float(Ot.mean()),saute=float(Mt.mean()),cout=float(c1.mean())))
        RES.append(dict(K=k,methode='jeton de renvoi, verifie (exact)',reglage=lam,val_cout=float(cout(Mv,al(Mv,Ov),k,24).mean()),erreur=0.,saute=float(Mt.mean()),cout=float(c2.mean())))
        print(k,lam,'saute',Mt.mean().round(3),'erreur',Ot.mean().round(4),'cout',c1.mean().round(2),'exact',c2.mean().round(2),round(time.time()-t0),flush=True)
        torch.save(net.state_dict(),C+f'gw_renvoi_{k}_{lam}.pt')
res=pd.DataFrame(RES); res.to_csv('gw_sortie_au_sort.csv',index=False); import pickle; pickle.dump(PW,open(C+'gw_pw.pkl','wb'))
for k in KS:
    r=res[res.K==k]; print('\nK',k)
    ex=r[r.val_cout.notna()]; print(ex.loc[ex.groupby('methode').val_cout.idxmin(),['methode','tete','reglage','val_cout','cout']].to_string())
    for eps in (.005,.01,.02,.05):
        for meth,g_ in r[r.saute.notna()&(r.erreur>0)].groupby('methode'):
            for te,gg in g_.fillna({'tete':'-'}).groupby('tete'):
                gg=gg.sort_values('erreur'); 
                if gg.erreur.min()<=eps<=gg.erreur.max(): print(eps,meth,te,'saute %.1f %%'%(100*np.interp(eps,gg.erreur,gg.saute)),'couches/token %.2f'%np.interp(eps,gg.erreur,gg.cout))
