
import os,glob,sysconfig,random,time,math,json
os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True)
C=os.environ['CS_WORKDIR']+'/.cache/'
src='''
import torch,torch.nn as nn,torch.nn.functional as F
class Block(nn.Module):
    def __init__(s,d,h):
        super().__init__();s.h=h;s.n1=nn.RMSNorm(d);s.n2=nn.RMSNorm(d);s.qkv=nn.Linear(d,3*d,bias=False);s.o=nn.Linear(d,d,bias=False);s.a=nn.Linear(d,4*d);s.b=nn.Linear(4*d,d)
    def forward(s,x):
        B,T,D=x.shape;q,k,v=[t.view(B,T,s.h,-1).transpose(1,2) for t in s.qkv(s.n1(x)).chunk(3,-1)]
        x=x+s.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D))
        return x+s.b(F.gelu(s.a(s.n2(x))))
class GPT(nn.Module):
    def __init__(s,V=256,d=96,L=24,h=4,T=128):
        super().__init__();s.e=nn.Embedding(V,d);s.p=nn.Embedding(T,d);s.bl=nn.ModuleList(Block(d,h) for _ in range(L));s.n=nn.RMSNorm(d);s.hd=nn.Linear(d,V,bias=False)
        for n,p in s.named_parameters():
            if p.dim()==2: nn.init.normal_(p,0,.02/( (2*L)**.5 if n.endswith(('.o.weight','.b.weight')) else 1))
    def states(s,x):
        h=s.e(x)+s.p.weight[:x.shape[1]];H=[h]
        for b in s.bl: h=b(h);H.append(h)
        return H
    def forward(s,x): return s.hd(s.n(s.states(x)[-1]))
'''
open(C+'mini.py','w').write(src); exec(src)
torch.manual_seed(0);random.seed(0);torch.set_num_threads(4)
roots=[sysconfig.get_paths()['stdlib'],sysconfig.get_paths()['purelib']]
fs=sorted({f for r in roots for f in glob.glob(r+'/**/*.py',recursive=True) if 3000<os.path.getsize(f)<200000})
random.shuffle(fs); fs=fs[:4000]; n=len(fs)
rd=lambda L:torch.tensor(list(b'\n'.join(open(f,'rb').read() for f in L)),dtype=torch.uint8)
tr,fit,val,te=rd(fs[:int(.8*n)]),rd(fs[int(.8*n):int(.88*n)]),rd(fs[int(.88*n):int(.92*n)]),rd(fs[int(.92*n):])
torch.save(dict(fit=fit,val=val,te=te),C+'data.pt'); print('fichiers',n,'octets',[len(t) for t in (tr,fit,val,te)],flush=True)
m=GPT();print('params',sum(p.numel() for p in m.parameters()))
opt=torch.optim.AdamW(m.parameters(),2e-3,betas=(.9,.95),weight_decay=.05)
LIM=780;t0=time.time();st=0;ls=[]
while time.time()-t0<LIM:
    f=(time.time()-t0)/LIM;lr=2e-3*min(1,(st+1)/100)*(.05+.95*.5*(1+math.cos(math.pi*f)))
    for g in opt.param_groups:g['lr']=lr
    i=torch.randint(0,len(tr)-129,(32,));b=torch.stack([tr[j:j+129] for j in i]).long()
    l=F.cross_entropy(m(b[:,:-1]).flatten(0,1),b[:,1:].flatten());opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();ls.append(l.item());st+=1
    if st%100==0:print(st,round(time.time()-t0),sum(ls[-100:])/100,flush=True)
torch.save(m.state_dict(),C+'mini.pt')
with torch.no_grad():
    i=torch.randint(0,len(te)-129,(200,));b=torch.stack([te[j:j+129] for j in i]).long();o=m(b[:,:-1])
    print('steps',st,'perte test',F.cross_entropy(o.flatten(0,1),b[:,1:].flatten()).item(),'exactitude',(o.argmax(-1)==b[:,1:]).float().mean().item())

