"""Descriptive pilot summaries. Repeated positions are nested within inputs."""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


root = Path("results")
def read(name):
    return pd.read_csv(root/(name+".csv.gz"),dtype={"init":str})

d,o,g,q,s = map(read,["depth","outputs","trajectory","pairs","spectral"])
models = d.model.unique()
end = d[d.depth==d.groupby("model").depth.transform("max")]
z = end.query("epsilon == .001 and direction=='isotropic'")
assert len(end)==len(o)==6480 and len(d)==167400
assert d.query("depth==start").gain.eq(1).all()
assert o.actual.gt(0).all() and o.kl.ge(-1e-12).all()
assert o.top1.isin([0,1]).all() and o.overlap.between(0,1).all()
o["error"] = (o.actual/o.epsilon-1).abs()
print("max injection error",o.groupby("epsilon").error.max())
print(z.groupby(["model","init","start"])[["gain","relative_gain","exponent"]].median().round(4))
print("trained early")
print(end.query("init=='trained' and start==0").groupby(["model","direction","epsilon"]).gain.median().unstack().round(3))
print(o.query("init=='trained'").groupby(["model","epsilon"]).agg({"kl":"median","top1":"mean","overlap":"mean"}))
print("early outcomes")
print(o.query("init=='trained' and start==0 and direction=='isotropic'").groupby(["model","epsilon"]).agg({"kl":"median","top1":"mean","overlap":"mean"}))
for m in models:
    sub=z.query("model==@m and init=='trained' and start==0")
    print(m,sub.gain.quantile([.25,.5,.75]).values,sub.relative_gain.quantile([.25,.5,.75]).values)
    for a,b in z.query("model==@m and init=='trained'").groupby("start"):
        print(a,"gain<1",sum(b.gain<1),len(b))
    spec=s.query("model==@m and iteration==5 and init=='trained'")
    print(spec[["start","width","seed","final_gain","residual","fd_error"]].round(4).to_string(index=False))
    h=g.query("model==@m and init=='trained'")
    traj=h.groupby(["input","position"]).agg({"step":"sum","angle":"mean","effective_rank":"first","nll":"first"})
    print(traj.median().round(3),h.groupby("position").explained.first().values)
    print("rho",traj.rank().corr().nll.values)
    r=q.query("model==@m and init=='trained' and relation!='wiki'")
    print(r.groupby(["depth","relation"])[["cosine","l2"]].mean().loc[[0,h.depth.max()]].round(4))
    print("local contraction", (d.query("model==@m and init=='trained' and start==0 and depth>0 and direction=='isotropic' and epsilon==.001").local_log_gain<0).mean())
print("checks",s.fd_error.max(),s.query("iteration==5").residual.max())

plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"svg.fonttype":"none","axes.titleweight":"bold"})
colors=["#006d77","#bc4b20","#6355a5"]
fig,axes=plt.subplots(2,2,figsize=(8,5.6),layout="constrained")
for j,m in enumerate(models):
    for i,metric in enumerate(["gain","relative_gain"]):
        ax=axes[i,j]
        for c,init in enumerate(["trained","71","97"]):
            sub=d.query("model==@m and init==@init and direction=='isotropic' and epsilon==.001 and start==0")
            v=sub.groupby("depth")[metric].quantile([.25,.5,.75]).unstack()
            ax.plot(v.index,v[.5],color=colors[c],label="Pretrained" if not c else "Random "+init,lw=2 if not c else 1.3,ls=["-","--",":"][c])
            ax.fill_between(v.index,v[.25],v[.75],color=colors[c],alpha=.14)
        ax.axhline(1,lw=.7,color="#333333")
        ax.set_yscale("log")
        ax.grid(axis="y",alpha=.2)
        if i==0: ax.set_title(m)
        else: ax.set_xlabel("Completed blocks")
        if not j: ax.set_ylabel(["Absolute gain","Norm-adjusted gain"][i])
axes[0,0].legend(frameon=False,fontsize=8)
fig.savefig(root/"gain.pdf")
fig.savefig(root/"gain.png",dpi=220)

fig,axes=plt.subplots(2,2,figsize=(8,5.7),layout="constrained")
for j,m in enumerate(models):
    h=g.query("model==@m and init=='trained' and position==9 and input<4")
    ax=axes[0,j]
    for b,f in h.groupby("input"):
        ax.plot(f.pc1,f.pc2,color=colors[b//2],lw=1,ls="--" if b%2 else "-",label=["Cat A","Cat B","Rail A","Rail B"][b])
        ax.scatter(f.pc1.iloc[-1],f.pc2.iloc[-1],color=colors[b//2],s=22)
    ax.set_title(m+"  /  PCA %.1f%%"%(100*h.explained.iloc[0]))
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    if not j: ax.legend(fontsize=7,frameon=False)
    ax=axes[1,j]
    for c,label in enumerate(["related","unrelated"]):
        f=q.query("model==@m and init=='trained' and position==9 and relation==@label")
        for _,line in f.groupby(["first","second"]):
            ax.plot(line.depth,line.cosine,color=colors[c],alpha=.25,lw=.8)
        ax.plot(f.groupby("depth").cosine.mean(),color=colors[c],label=label.capitalize())
    ax.set_xlabel("Completed blocks")
    ax.set_ylabel("Full-space cosine distance")
    if not j: ax.legend(frameon=False,fontsize=8)
fig.savefig(root/"geometry.pdf")
fig.savefig(root/"geometry.png",dpi=220)

fig,axes=plt.subplots(2,2,figsize=(8,5.6),layout="constrained")
for j,m in enumerate(models):
    ax=axes[0,j]
    for i,kind in enumerate(["isotropic","orthogonal","aligned"]):
        y=end.query("model==@m and init=='trained' and direction==@kind and start==0")
        ax.plot(y.groupby("epsilon").gain.median(),label=kind.capitalize(),color=colors[i],
                ls=["-","--",":"][i],marker=["o","x","^"][i],markersize=4)
    ax.set_title(m)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvspan(1e-6,1e-5,color="#888888",alpha=.12)
    if not j:
        ax.set_ylabel("Median absolute gain")
        ax.legend(frameon=False,fontsize=8)
    ax=axes[1,j]
    v=o.query("model==@m and init=='trained'")
    for i,(a,rows) in enumerate(v.groupby("start")):
        ax.plot(rows.groupby("epsilon").kl.median(),color=colors[i],marker="o",ms=3,label=f"Start {a}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Requested relative perturbation")
    ax.set_ylabel("Median KL (nats)")
    ax.legend(frameon=False,fontsize=8)
fig.savefig(root/"precision.pdf")
fig.savefig(root/"precision.png",dpi=220)

