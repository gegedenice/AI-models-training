# Test 1 : spectre temporel (le long des tokens) des etats et des mises a jour de chaque couche
with torch.no_grad(): S=torch.stack([torch.stack(m(b,states=True)) for b in Xt[:48].split(16)],1).flatten(1,2)  # (L+1,N,T,D)
lo=64; rows=[]
def frac(x,r):  # part d'energie (moyenne sur les tokens retiree) sous la frequence de Nyquist d'un echantillonnage tous les r tokens
    X=torch.fft.rfft(x[:,lo:]-x[:,lo:].mean(1,keepdim=True),dim=1).abs()**2; f=torch.fft.rfftfreq(T-lo)
    return float(X[:,f<=1/(2*r)].sum()/X.sum())
for l in range(L):
    Dl=S[l+1]-S[l]
    for nom,x in (('etat h',S[l+1]),('mise a jour de la couche',Dl)):
        rows.append(dict(couche=l+1,signal=nom,**{f'basse_freq_r{r}':frac(x,r) for r in (2,4,8)}))
bruit=torch.randn(48,T,D); rows.append(dict(couche=0,signal='bruit blanc (reference)',**{f'basse_freq_r{r}':frac(bruit,r) for r in (2,4,8)}))
spec=pd.DataFrame(rows); print(spec.round(3).to_string(index=False),flush=True); spec.round(4).to_csv('fourier_spectre.csv',index=False)
# prevision des couches du milieu (3 a 6) aux tokens non rafraichis : 0 (sortie anticipee), maintien, extrapolation lineaire
a,b=2,6; pos=torch.arange(T); out=[]
with torch.no_grad(): MU=torch.cat([(lambda S_:S_[b]-S_[a])(m(x_,states=True)) for x_ in Xf[:32].split(16)]).mean((0,1))  # moyenne sur la validation
for r in (2,4,8):
    t0=pos-(pos%r); t1=(t0-r).clamp(min=0); skip=(pos%r)!=0
    for nom in ('saut (sortie anticipee)','saut + mise a jour moyenne','maintien (bloqueur ordre 0)','extrapolation lineaire','passe-bas ideal (non causal, oracle)'):
        M=S[b]-S[a]
        if nom.startswith('saut +'): R=MU.expand_as(M)
        elif nom.startswith('saut'): R=torch.zeros_like(M)
        elif nom.startswith('maintien'): R=M[:,t0]
        elif nom.startswith('extra'): fr=((pos-t0)/r).view(1,T,1); R=M[:,t0]+fr*(M[:,t0]-M[:,t1])
        else:
            Xf_=torch.fft.rfft(M,dim=1); f=torch.fft.rfftfreq(T); Xf_[:,f>1/(2*r)]=0; R=torch.fft.irfft(Xf_,n=T,dim=1)
        hb=S[a]+torch.where(skip.view(1,T,1),R,M); x=hb
        with torch.no_grad():
            for i in range(b,L): x=m.bl[i](x,pos)
            Q=m.head(x)
        q=F.log_softmax(Q,-1)[:,lo:]; p=lp[:48,lo:]; sel=skip[lo:]
        out.append(dict(r=r,methode=nom,KL_tokens_non_rafraichis=float((p.exp()*(p-q)).sum(-1)[:,sel].mean()),accord_tokens_non_rafraichis=float((Q[:,lo:].argmax(-1)==top[:48,lo:])[:,sel].float().mean()*100)))
pr=pd.DataFrame(out); print(pr.round(3).to_string(index=False)); pr.round(4).to_csv('fourier_prevision.csv',index=False)
