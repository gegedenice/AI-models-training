
import os,time,json,csv
C=os.environ['CS_WORKDIR']+'/.cache/'
exec(open(C+'mini.py').read()); import numpy as np
torch.manual_seed(1);torch.set_num_threads(4);torch.set_grad_enabled(False)
m=GPT();m.load_state_dict(torch.load(C+'mini.pt'));m.eval();D=torch.load(C+'data.pt');L=24;d=96;k=4;W=m.hd.weight;t0=time.time()
def data(t,n):
    i=torch.randperm((len(t)-129)//129)[:n]*129; return torch.stack([t[j:j+129] for j in i]).long()
B={s:data(D[s],n) for s,n in (('fit',1200),('val',250),('te',400))}; B={s:B[s] for s in ('fit','te')}   # memes sequences que le premier passage
S=[5,15,17,19]; keep=[4,8]+S+[24]; H={}
for s,b in B.items():
    acc={l:[] for l in keep}
    for c in b[:,:-1].split(100):
        st=m.states(c)
        for l in keep: acc[l].append(st[l])
    H[s]={l:torch.cat(v) for l,v in acc.items()}
Z={s:m.n(H[s][L]) for s in H}; f2=lambda x:x.reshape(-1,x.shape[-1])
class R:
    def __init__(s,X,Y,lam=1e-4):
        X,Y=f2(X),f2(Y);s.mu,s.sd=X.mean(0),X.std(0)+1e-6;U=((X-s.mu)/s.sd).double();s.b=Y.mean(0);T=(Y-s.b).double()
        s.A=torch.linalg.solve(U.T@U+lam*len(U)*torch.eye(U.shape[1]).double(),U.T@T).float()
    def __call__(s,X): return ((X-s.mu)/s.sd)@s.A+s.b
aT=F.log_softmax(Z['te']@W.T,-1)
def met(z):
    q=F.log_softmax(z@W.T,-1); return (aT.exp()*(aT-q)).sum(-1).mean(1).numpy(),(aT.argmax(-1)==q.argmax(-1)).float().mean(1).numpy()*100
def klfit(X,r,hid=0,steps=1200):
    U=f2((X-r.mu)/r.sd);T=f2(Z['fit']);A=r.A.clone().requires_grad_();b=r.b.clone().requires_grad_();ps=[A,b]
    if hid: M=nn.Sequential(nn.Linear(U.shape[1],hid),nn.SiLU(),nn.Linear(hid,d));nn.init.zeros_(M[2].weight);nn.init.zeros_(M[2].bias);ps+=list(M.parameters())
    g=lambda u:u@A+b+(M(u) if hid else 0);o=torch.optim.Adam(ps,1e-3);sc=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps)
    with torch.enable_grad():
        for _ in range(steps):
            i=torch.randint(0,len(U),(2048,));p=F.log_softmax(T[i]@W.T.detach(),-1);l=(p.exp()*(p-F.log_softmax(g(U[i])@W.T.detach(),-1))).sum(-1).mean();o.zero_grad();l.backward();o.step();sc.step()
    return lambda X:g((X-r.mu)/r.sd).detach()
PER={};RES=[]
def rep(n,X,tags=('kl','mlp')):
    r=R(X['fit'],Z['fit'])
    for t in tags:
        a=met(klfit(X['fit'],r,1024 if t=='mlp' else 0)(X['te']));PER[n,t]=a;ix=np.random.default_rng(0).integers(0,400,(1000,400));ci=np.percentile(a[1][ix].mean(1),[2.5,97.5])
        RES.append(dict(methode=n,lecture=t,kl=round(float(a[0].mean()),4),top1=round(float(a[1].mean()),2),bas=round(float(ci[0]),2),haut=round(float(ci[1]),2)));print(RES[-1],round(time.time()-t0),flush=True)
h0={s:H[s][k] for s in H}; run=lambda j,x,f=None:torch.cat([(f or m.bl[j])(c) for c in x.split(100)])
nocx=lambda j:(lambda x:x+m.bl[j].b(F.gelu(m.bl[j].a(m.bl[j].n2(x)))))
u,un={},{}
for j in S:
    p=R(h0['fit'],H['fit'][j]); y={s:p(h0[s]) for s in H}; u[j]={s:run(j,y[s])-y[s] for s in H}; un[j]={s:run(j,y[s],nocx(j))-y[s] for s in H}
cat=lambda q:{s:torch.cat([h0[s]]+[q[j][s] for j in S],-1) for s in H}
rep('lineaire_4couches',h0); rep('prefixe_long',{s:H[s][8] for s in H})
x=dict(h0);us=[]
for j in S: r=R(x['fit'],H['fit'][j]);y={s:r(x[s]) for s in H};x={s:run(j,y[s]) for s in H}
rep('elagage_repare',x)
rep('assim_parallele',cat(u)); rep('stations_sans_contexte',cat(un))
def pair(a,b):
    q=PER[a][1]-PER[b][1];ix=np.random.default_rng(0).integers(0,400,(2000,400));print(a,'-',b,round(float(q.mean()),2),np.percentile(q[ix].mean(1),[2.5,97.5]).round(2))
for t in ('kl','mlp'):
    for o in ('lineaire_4couches','prefixe_long','elagage_repare','stations_sans_contexte'): pair(('assim_parallele',t),(o,t))
with open('controles_m4.csv','w',newline='') as f: w=csv.DictWriter(f,RES[0].keys());w.writeheader();w.writerows(RES)

