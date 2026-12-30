
import os,time,json,itertools,csv
C=os.environ['CS_WORKDIR']+'/.cache/'
while not os.path.exists(C+'mini.pt'): time.sleep(3)
time.sleep(8)
exec(open(C+'mini.py').read()); import numpy as np
torch.manual_seed(1);torch.set_num_threads(4);torch.set_grad_enabled(False)
m=GPT();m.load_state_dict(torch.load(C+'mini.pt'));m.eval();D=torch.load(C+'data.pt');L=24;d=96;k=4;W=m.hd.weight
t0=time.time()
def data(t,n):
    i=torch.randperm((len(t)-129)//129)[:n]*129; return torch.stack([t[j:j+129] for j in i]).long()
B={s:data(D[s],n) for s,n in (('fit',1200),('val',250),('te',400))}
H={}
for s,b in B.items():
    P=[m.states(c) for c in b[:,:-1].split(100)]; H[s]=[torch.cat([p[l] for p in P]) for l in range(L+1)]
Z={s:m.n(H[s][L]) for s in H}; f2=lambda x:x.reshape(-1,x.shape[-1])
class R:   # moindres carres regularises, forme close
    def __init__(s,X,Y,lam=1e-4):
        X,Y=f2(X),f2(Y);s.mu,s.sd=X.mean(0),X.std(0)+1e-6;U=((X-s.mu)/s.sd).double();s.b=Y.mean(0);T=(Y-s.b).double()
        s.A=torch.linalg.solve(U.T@U+lam*len(U)*torch.eye(U.shape[1]).double(),U.T@T).float()
    def __call__(s,X): return ((X-s.mu)/s.sd)@s.A+s.b
def met(z,s='te'):
    a=F.log_softmax(Z[s]@W.T,-1);q=F.log_softmax(z@W.T,-1)
    kl=(a.exp()*(a-q)).sum(-1).mean(1);ag=(a.argmax(-1)==q.argmax(-1)).float().mean(1);ac=(q.argmax(-1)==B[s][:,1:]).float().mean(1);return kl.numpy(),ag.numpy()*100,ac.numpy()*100
def klfit(X,r,hid=0,steps=1200):   # affine la lecture finale sur la KL (et MLP optionnel)
    U=f2((X-r.mu)/r.sd);T=f2(Z['fit']);A=r.A.clone().requires_grad_();b=r.b.clone().requires_grad_();ps=[A,b]
    if hid: M=nn.Sequential(nn.Linear(U.shape[1],hid),nn.SiLU(),nn.Linear(hid,d));nn.init.zeros_(M[2].weight);nn.init.zeros_(M[2].bias);ps+=list(M.parameters())
    g=lambda u:u@A+b+(M(u) if hid else 0);o=torch.optim.Adam(ps,1e-3);sc=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps)
    with torch.enable_grad():
        for _ in range(steps):
            i=torch.randint(0,len(U),(2048,));p=F.log_softmax(T[i]@W.T.detach(),-1);l=(p.exp()*(p-F.log_softmax(g(U[i])@W.T.detach(),-1))).sum(-1).mean();o.zero_grad();l.backward();o.step();sc.step()
    return lambda X:g((X-r.mu)/r.sd).detach()
RES=[];PER={}
def rep(name,mm,X,runs,depth,kl=True,hid=0):
    r=R(X['fit'],Z['fit']);
    for tag,g in [('mc',r)]+([('kl',klfit(X['fit'],r,hid))] if kl else []):
        a=met(g(X['te']));PER[name,mm,tag]=a;ix=np.random.default_rng(0).integers(0,400,(1000,400));ci=np.percentile(a[1][ix].mean(1),[2.5,97.5])
        RES.append(dict(methode=name,m=mm,lecture=tag,couches_calculees=k+runs,profondeur_sequentielle=k+depth,kl=round(float(a[0].mean()),4),top1=round(float(a[1].mean()),2),bas=round(float(ci[0]),2),haut=round(float(ci[1]),2),exactitude=round(float(a[2].mean()),2)));print(json.dumps(RES[-1]),round(time.time()-t0),flush=True)
full=met(Z['te']);print('modele complet exactitude',full[2].mean())
cos=[F.cosine_similarity(H['te'][l+1]-H['te'][l],H['te'][l+2]-H['te'][l+1],dim=-1).mean().item() for l in range(L-1)];print('cos deltas successifs',[round(c,2) for c in cos])
h0={s:H[s][k] for s in H}
run=lambda j,x:torch.cat([m.bl[j](c) for c in x.split(100)])
rep('lineaire',0,h0,0,0);rep('mlp',0,h0,0,0,hid=1024)
pred={j:R(h0['fit'],H['fit'][j]) for j in range(k,L)}
hh={j:{s:pred[j](h0[s]) for s in H} for j in range(k,L)}
u={j:{s:run(j,hh[j][s])-hh[j][s] for s in H} for j in range(k,L)}
ub={j:{s:run(j,h0[s])-h0[s] for s in H} for j in range(k,L)}
print('u ok',round(time.time()-t0),flush=True)
cat=lambda S,uu:{s:torch.cat([h0[s]]+[uu[j][s] for j in S],-1) for s in H}
even=lambda n:sorted({int(round(v)) for v in np.linspace(k,L-1,n+2)[1:-1]}) if n<20 else list(range(k,L))
def greedy(n):
    S=[]
    for _ in range(n):
        S.append(min((j for j in range(k,L) if j not in S),key=lambda j:((R(cat(S+[j],u)['fit'][::3],Z['fit'][::3])(cat(S+[j],u)['val'])-Z['val'])**2).mean().item()))
    return sorted(S)
def seq(S):
    x=dict(h0);us=[]
    for j in S:
        r=R(x['fit'],H['fit'][j]);y={s:r(x[s]) for s in H};x={s:run(j,y[s]) for s in H};us.append({s:x[s]-y[s] for s in H})
    return x,{s:torch.cat([h0[s]]+[q[s] for q in us],-1) for s in H}
SG=greedy(8);print('greedy8',SG)
for n in (2,4,8):
    S=even(n);G=greedy(n) if n<8 else SG;print('n',n,'regulier',S,'glouton',G)
    rep('prefixe_long',n,{s:H[s][k+n] for s in H},n,n)
    c={}
    for nm,T in (('reg',S),('glo',G)): c[nm]=seq(T);c[nm+'v']=float(((R(c[nm][0]['fit'],Z['fit'])(c[nm][0]['val'])-Z['val'])**2).mean())
    b='reg' if c['regv']<=c['glov'] else 'glo';print('reparation: placement',b)
    rep('elagage_repare',n,c[b][0],n,n)
    rep('assimilation_seq',n,c[b][1],n,n)
    rep('assim_parallele_reg',n,cat(S,u),n,1,kl=False);X=cat(G,u);rep('assim_parallele',n,X,n,1)
    rep('ablation_sans_prevision',n,cat(G,ub),n,1)
    rep('ablation_sans_gain',n,{s:h0[s]+sum(u[j][s] for j in G) for s in H},n,1)
    if n<8:
        u2={}
        for j in G: r=R(X['fit'],H['fit'][j]);u2[j]={s:run(j,r(X[s]))-r(X[s]) for s in H}
        rep('assim_2_passes',n,{s:torch.cat([X[s]]+[u2[j][s] for j in G],-1) for s in H},2*n,2)
rep('toutes_en_parallele',20,cat(range(k,L),u),20,1)
def pair(a,b):
    q=PER[a][1]-PER[b][1];ix=np.random.default_rng(0).integers(0,400,(2000,400));return a,b,round(float(q.mean()),2),np.percentile(q[ix].mean(1),[2.5,97.5]).round(2).tolist()
for n in (2,4,8):
    for o in ('prefixe_long','elagage_repare','ablation_sans_prevision','ablation_sans_gain'): print(pair(('assim_parallele',n,'kl'),(o,n,'kl')))
    print(pair(('assimilation_seq',n,'kl'),('elagage_repare',n,'kl')))
with open('assimilation_mini.csv','w',newline='') as f: w=csv.DictWriter(f,RES[0].keys());w.writeheader();w.writerows(RES)
print('FIN',round(time.time()-t0))

