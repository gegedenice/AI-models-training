import torch,torch.nn as nn,torch.nn.functional as F,math
V,D,H,L,T=256,128,4,8,512
def rope(x,pos):
    d=x.shape[-1]; f=1/(10000**(torch.arange(0,d,2,dtype=torch.float)/d)); a=pos[:,None].float()*f[None]
    c,s=a.cos(),a.sin(); x1,x2=x[...,0::2],x[...,1::2]
    return torch.stack([x1*c-x2*s,x1*s+x2*c],-1).flatten(-2)
class Blk(nn.Module):
    def __init__(s):
        super().__init__(); s.n1=nn.RMSNorm(D); s.qkv=nn.Linear(D,3*D,bias=False); s.o=nn.Linear(D,D,bias=False)
        s.n2=nn.RMSNorm(D); s.g=nn.Linear(D,3*D,bias=False); s.u=nn.Linear(D,3*D,bias=False); s.dn=nn.Linear(3*D,D,bias=False)
    def qkv_(s,x,pos):
        B,n,_=x.shape; q,k,v=[u.view(B,n,H,-1).transpose(1,2) for u in s.qkv(s.n1(x)).chunk(3,-1)]
        return rope(q,pos),rope(k,pos),v
    def mlp(s,x): z=s.n2(x); return s.dn(F.silu(s.g(z))*s.u(z))
    def forward(s,x,pos,head_fn=None,li=None):
        q,k,v=s.qkv_(x,pos); o=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        if head_fn is not None: o=head_fn(li,q,k,v,o)
        B,_,n,_=o.shape; x=x+s.o(o.transpose(1,2).reshape(B,n,D)); return x+s.mlp(x)
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.Embedding(V,D); s.bl=nn.ModuleList(Blk() for _ in range(L)); s.n=nn.RMSNorm(D)
    def head(s,x): return s.n(x)@s.e.weight.T
    def forward(s,ids,states=False,head_fn=None):
        x=s.e(ids); pos=torch.arange(ids.shape[1]); S=[x]
        for i,b in enumerate(s.bl): x=b(x,pos,head_fn,i); S.append(x)
        return S if states else s.head(x)
