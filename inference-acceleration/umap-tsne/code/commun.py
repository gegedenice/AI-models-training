"""Compression facon image des matrices de SmolLM2-135M-Instruct (poids 4 bits du paquet PyPI llm-smollm2, decompresses en float32)."""
import torch,numpy as np,ast,glob,os,sys,math
from scipy.fft import dctn,idctn
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.manual_seed(0); GG='/tmp/w/gg/llm_smollm2'; GF='SmolLM2-135M-Instruct.Q4_1.gguf'
SP=glob.glob('/tmp/w/v/lib/python3*/site-packages')[0]
def modele():
    m=AutoModelForCausalLM.from_pretrained(GG,gguf_file=GF,dtype=torch.float32).eval(); return m,AutoTokenizer.from_pretrained(GG,gguf_file=GF)
def textes(tok,pk,n,L=256):
    """documentation (anglais technique) : docstrings de plus de 1500 caracteres, un extrait par docstring"""
    o=[]
    for p in pk:
        for f in sorted(glob.glob(f'{SP}/{p}/**/*.py',recursive=True)):
            if '/tests/' in f: continue
            try: t=ast.parse(open(f).read())
            except Exception: continue
            for x in ast.walk(t):
                if isinstance(x,(ast.FunctionDef,ast.ClassDef,ast.Module)):
                    d=ast.get_docstring(x)
                    if d and len(d)>1500: o.append(d)
    o=[o[i] for i in np.random.default_rng(0).permutation(len(o))]; r=[]
    for d in o:
        i=tok(d).input_ids
        if len(i)>=L: r.append(i[:L])
        if len(r)==n: break
    assert len(r)==n; return torch.tensor(r)
def lineaires(m): return [(n,x) for n,x in m.model.named_modules() if isinstance(x,torch.nn.Linear)]
@torch.no_grad()
def logits(m,X): return torch.cat([torch.log_softmax(m(x).logits,-1) for x in X.split(8)])
def mesure(P,Q,X):
    kl=(P.exp()*(P-Q)).sum(-1).mean().item(); nll=-Q[:,:-1].gather(-1,X[:,1:,None]).mean().item()
    return dict(accord=100*(P.argmax(-1)==Q.argmax(-1)).float().mean().item(),KL=kl,perplexite=math.exp(nll))
def entropie(q):
    c=np.unique(q,return_counts=True)[1]; p=c/c.sum(); return float(-(p*np.log2(p)).sum())
# --- chaque methode : W (sortie x entree) -> (W approche, bits par poids)
def svd(W,frac,S=None,bits=16):
    m,n=W.shape; k=max(1,int(frac*m*n/(m+n)))
    if S is None: U,s,V=torch.linalg.svd(W,full_matrices=False); R=(U[:,:k]*s[:k])@V[:k]
    else: # SVD ponderee par les activations (principe de SVD-LLM) : S = L L^T covariance des entrees
        U,s,V=torch.linalg.svd(W@S[0],full_matrices=False); R=((U[:,:k]*s[:k])@V[:k])@S[1]
    return R,bits*k*(m+n)/(m*n)
def quant(W,b,bloc=32):
    """grille lineaire min-max par bloc ; ici blocs le long des sorties pour ne pas retomber sur la grille du fichier d'origine ; 2x8 bits par bloc"""
    A=W.T.reshape(-1,bloc); lo=A.min(1,keepdim=True)[0]; s=(A.max(1,keepdim=True)[0]-lo)/(2**b-1)+1e-12
    return (torch.round((A-lo)/s)*s+lo).reshape(W.T.shape).T.contiguous(),b+16/bloc
JP=np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]])/16.
def jpeg(W,pas,dct=True,table=False):
    """blocs 8x8, DCT, division par un pas (ou la table JPEG), arrondi, codage entropique ideal (entropie d'ordre 0 par frequence)"""
    m,n=W.shape; A=W.numpy().astype(np.float64); B=A.reshape(m//8,8,n//8,8).transpose(0,2,1,3); C=dctn(B,axes=(2,3),norm='ortho') if dct else B
    T=pas*A.std()*(JP if table else np.ones((8,8))); q=np.round(C/T); b=np.mean([entropie(q[:,:,i,j]) for i in range(8) for j in range(8)]) if dct else entropie(q)
    R=q*T; R=idctn(R,axes=(2,3),norm='ortho') if dct else R
    return torch.tensor(R.transpose(0,2,1,3).reshape(m,n),dtype=torch.float32),float(b)
