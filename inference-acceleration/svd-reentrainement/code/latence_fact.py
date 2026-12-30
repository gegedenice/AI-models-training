"""Temps par token en generation (CPU, 4 fils), modele complet vs toutes les matrices factorisees (valeurs aleatoires de meme forme : le temps n'en depend pas)."""
import torch,time,sys,os; sys.path.insert(0,os.path.dirname(__file__)); from commun import modele,lineaires
import torch.nn as nn; torch.set_num_threads(4); m,tok=modele(); x=torch.randint(0,49152,(1,16))
class Fa(nn.Module):
    def __init__(s,o,i,k): super().__init__(); s.A=nn.Linear(i,k,bias=False); s.B=nn.Linear(k,o,bias=False)
    def forward(s,x): return s.B(s.A(x))
@torch.no_grad()
def ms(N=128):
    t=[]
    for _ in range(3): a=time.perf_counter(); m.generate(x,max_new_tokens=N,min_new_tokens=N,do_sample=False); t.append(time.perf_counter()-a)
    return round(1000*min(t)/N,2)
W={n:x.weight.shape for n,x in lineaires(m)}; print('origine',ms(),flush=True)
for f in (.75,.5,.25):
    for n,(o,i) in W.items():
        p,c=n.rsplit('.',1); setattr(m.model.get_submodule(p),c,Fa(o,i,int(f*o*i/(o+i))))
    print(f,ms(),flush=True)
# part de la couche de sortie (49152 x 576) dans un token
h=torch.randn(1,1,576); a=time.perf_counter(); [m.lm_head(h) for _ in range(50)]; print('couche de sortie ms',round((time.perf_counter()-a)/50*1000,2))
