import os,time,json,torch,numpy as np,pandas as pd,torch.nn.functional as F
C=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(C+'mini.py').read()); torch.manual_seed(0); torch.set_num_threads(4)
m=GPT(); m.load_state_dict(torch.load(C+'mini.pt')); m.eval().requires_grad_(False); Dd=torch.load(C+'data.pt')
def win(x,n,seed):
    g=torch.Generator().manual_seed(seed); i=torch.randint(0,len(x)-T,(n,),generator=g); return torch.stack([x[j:j+T] for j in i]).long()
Xf,Xt=win(Dd['val'],64,1),win(Dd['test'],96,2)
def run(X,**kw):
    with torch.no_grad(): return torch.cat([m(b,**kw) for b in X.split(16)])
P=run(Xt); lp=F.log_softmax(P,-1); top=P.argmax(-1)
def score(Q,lo=64):
    q=F.log_softmax(Q,-1)[:,lo:]; p=lp[:,lo:]
    return dict(KL=float((p.exp()*(p-q)).sum(-1).mean()),accord=float((Q[:,lo:].argmax(-1)==top[:,lo:]).float().mean()*100))
lossf=float(F.cross_entropy(P[:,:-1].flatten(0,1),Xt[:,1:].flatten())); print('perte test (nats/octet)',round(lossf,3),flush=True)
