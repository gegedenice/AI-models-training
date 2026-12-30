"""Convert per-model captures to tidy measurements, retaining nesting IDs."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

C = json.loads(Path("pilot.json").read_text())
dest = Path("results")
dest.mkdir(exist_ok=True)
directions = [("aligned",0)] + [(kind,s) for s in C["seeds"] for kind in ("isotropic","orthogonal")]
paths, outputs, geometry, pairs, spectral, vectors = [],[],[],[],[],[]
for fn in sorted(Path("raw").glob("*_checks.json")):
    name = fn.stem.removesuffix("_checks")
    key = name.split("_")
    info = json.loads(fn.read_text())
    assert info["repeat_exact"] and info["native_max_error"]<1e-4
    L = info["config"]["num_hidden_layers"]
    raw = np.load("raw/"+name+"_probe.npz")
    for a in [0,L//2,L-4]:
        for p in C["positions"]:
            suffix = f"{a}_{p}"
            d,cos = raw[suffix].astype(float).transpose(1,0,2,3)
            scale = raw["scale_"+suffix].astype(float)
            kl,top,shared = raw["output_"+suffix]
            assert np.all(d>0) and kl.min()>-1e-12
            rel = d/scale[:,None,:]
            for r in range(d.shape[1]):
                kind,seed = directions[r//len(C["eps"])]
                eps = C["eps"][r%len(C["eps"])]
                for b in range(d.shape[2]):
                    ids = key+[b,p,a,kind,seed,eps]
                    outputs.append(ids+[rel[0,r,b],kl[r,b],int(top[r,b]),shared[r,b]/C["k"]])
                    v = d[:,r,b]
                    gain = v/v[0]
                    normalized = rel[:,r,b]/rel[0,r,b]
                    for i in range(len(v)):
                        paths.append(ids+[a+i,scale[i,b],v[i],rel[i,r,b],cos[i,r,b],gain[i],
                            normalized[i],np.log(gain[i])/i if i else None,
                            np.log(v[i]/v[i-1]) if i else None])
    geo = json.loads(str(np.load("raw/"+name+"_geometry.npz")["data"]))
    for p,g in geo.items():
        for i in range(L+1):
            for b,nll in enumerate(g["nll"]):
                geometry.append(key+[b,int(p),i,nll,g["rank"][b],
                    g["length"][i-1][b] if i else 0,
                    g["angle"][i-1][b] if 0<i<L else None,*g["pc"][i][b],sum(g["variance"])])
            for j,(b,c) in enumerate(combinations(range(len(g["nll"])),2)):
                label = "wiki" if c>=4 else ("related" if b//2==c//2 else "unrelated")
                pairs.append(key+[int(p),i,b,c,label,g["l2"][i][j],g["cosine"][i][j]])
    for tag,s in json.loads(Path("raw/"+name+"_spec.json").read_text()).items():
        ids = key+list(map(int,tag.split("_")))
        for i,(sigma,resid) in enumerate(s["trace"]):
            spectral.append(ids+[i,sigma,resid,s["gain"],s["fd"]])
        for j,(u,v) in enumerate(zip(s["vector"],s["left"])):
            vectors.append(ids+[j,u,v])

base = "model init "
probe = "input position start direction seed epsilon "
def save(name,rows,cols):
    df = pd.DataFrame(rows,columns=(base+cols).split())
    assert df.init.nunique()==3 and np.isfinite(df.select_dtypes("number").fillna(0)).all().all()
    df.to_csv(dest/(name+".csv.gz"),index=False,float_format="%.9g")
    print(name,len(df))

save("depth",paths,probe+"depth norm l2 relative cosine gain relative_gain exponent local_log_gain")
save("outputs",outputs,probe+"actual kl top1 overlap")
save("trajectory",geometry,"input position depth nll effective_rank step angle pc1 pc2 explained")
save("pairs",pairs,"position depth first second relation l2 cosine")
save("spectral",spectral,"start width seed iteration sigma residual final_gain fd_error")
save("directions",vectors,"start width seed coordinate right left")

