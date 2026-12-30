"""Cluster-level sensitivity and a lexical confound check."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results")
d,o,p = [pd.read_csv(root/(f+".csv.gz"),dtype={"init":str}) for f in ("depth","outputs","pairs")]
rng = np.random.default_rng(128)
for m in d.model.unique():
    info=json.loads(Path(f"raw/{m}_trained_checks.json").read_text())
    ids=info["ids"]
    L=info["config"]["num_hidden_layers"]
    q=p.query("model==@m and init=='trained' and relation!='wiki' and depth==@L").copy()
    q["same"]=[ids[r.first][r.position]==ids[r.second][r.position] for r in q.itertuples()]
    print(m,q.groupby(["same","relation"]).cosine.agg(["mean","size"]))
    h=d.query("model==@m and init=='trained' and depth==@L and start==0")
    b=h.query("direction=='isotropic' and epsilon==.001")
    draws=rng.integers(6,size=(5000,6))
    for metric in ("gain","relative_gain"):
        x=b.groupby("input")[metric].apply(list).tolist()
        print(metric,np.quantile(np.median(np.asarray(x)[draws],axis=(1,2)),[.025,.975]))
    print(h.groupby(["direction","epsilon"]).gain.median().unstack().to_string())
    print(b.groupby("position").gain.median())
    print(o.query("model==@m and init=='trained' and epsilon==.1").groupby("start").top1.mean())
    print("summary of random controls")
    print(d.query("model==@m and depth==@L and start==0 and direction=='isotropic' and epsilon==.001").groupby("init").gain.quantile([.25,.75]))

