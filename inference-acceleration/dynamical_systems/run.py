"""Run in the experiment directory. No optimizer, cache or generation."""
import json, platform, time, subprocess
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
from stability import spectral

C = json.loads(Path("pilot.json").read_text())
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
out = Path("raw")
out.mkdir(exist_ok=True)
wiki = snapshot_download("Salesforce/wikitext", repo_type="dataset", revision=C["wiki"],
                         allow_patterns=["wikitext-2-raw-v1/test*.parquet"])
rows = pq.read_table(next(Path(wiki).rglob("*.parquet")), columns=["text"])["text"].to_pylist()
texts = C["prompts"] + [x.strip() for x in rows if len(x.strip()) > 300][:2]
subprocess.run(["python","-m","pip","freeze"], stdout=open(out/"packages.txt","w"),check=True)
pos = C["positions"]
T = max(pos)+1
N = len(texts)
idx = torch.arange(N)
norm = lambda x: x.double().norm(dim=-1)


def experiment(model, ids, name):
    start = time.perf_counter()
    model.eval().requires_grad_(False)
    m = model.model
    L = len(m.layers)
    positions = torch.arange(T)[None]
    rope = m.rotary_emb(m.embed_tokens(ids[:1,:T]), positions)
    mask = torch.full((1,1,T,T), -torch.inf).triu(1)

    def layer(i, x):
        y = m.layers[i](x, attention_mask=mask, position_ids=positions,
                        position_embeddings=rope, use_cache=False)
        return y[0] if isinstance(y, tuple) else y

    states = [m.embed_tokens(ids[:,:T])]
    for i in range(L):
        states.append(layer(i,states[-1]))
    def head(x):
        return model.lm_head(m.norm(x))
    native = model(ids[:,:T], use_cache=False).logits
    err = (native-head(states[-1])).abs().max().item()
    assert err < 1e-4, err
    assert torch.equal(native,model(ids[:,:T],use_cache=False).logits)
    base = torch.stack(states)[:,:,pos]
    nll = -native[:,pos].double().log_softmax(-1).gather(-1,ids[:,[p+1 for p in pos],None]).squeeze(-1)
    # Store only measured geometry, not a bulk dump of activations.
    geometry = {}
    for j,p in enumerate(pos):
        x = base[:,:,j].double()
        dx = x.diff(dim=0)
        unit = dx/norm(dx)[...,None]
        angle = (unit[1:]*unit[:-1]).sum(-1).clamp(-1,1).acos()
        pairs = torch.cdist(x,x)
        cos = x/norm(x)[...,None]
        cd = torch.cdist(cos,cos).square()/2
        flat = x.flatten(0,1)
        u,s,_ = torch.linalg.svd(flat-flat.mean(0),full_matrices=False)
        eig = torch.linalg.svdvals(x.transpose(0,1)-x.mean(0)[:,None]).square()
        geometry[str(p)] = dict(length=norm(dx).tolist(),angle=angle.tolist(),
            rank=(eig.sum(1).square()/eig.square().sum(1)).tolist(),
            l2=pairs[:,*torch.triu_indices(N,N,1)].tolist(),
            cosine=cd[:,*torch.triu_indices(N,N,1)].tolist(),
            pc=(u[:,:2]*s[:2]).reshape(L+1,N,2).tolist(),
            variance=(s[:2].square()/s.square().sum()).tolist(),nll=nll[:,j].tolist())
    file = out/name
    np.savez_compressed(str(file)+"_geometry.npz", data=np.array(json.dumps(geometry)))
    checks = dict(native_max_error=err,repeat_exact=True,params=sum(w.numel() for w in model.parameters()),
                  ids=ids.tolist(),config=model.config.to_dict(),platform=platform.platform(),python=platform.python_version())
    spec = {}
    for a in [0,L//2,L-4]:
        p = pos[-1]
        h = states[a][:1]
        for width in [1,4]:
            def f(v):
                y = torch.cat([h[:,:p],v[None,None]],1)
                for i in range(a,a+width):
                    y = layer(i,y)
                return y[0,p]
            for seed in C["seeds"]:
                trace,fd,v,tangent = spectral(f,h[0,p],seed,C["iterations"])
                key = f"{a}_{width}_{seed}"
                spec[key] = dict(trace=trace,fd=fd,vector=v.tolist(),
                                 left=(tangent/tangent.norm()).tolist(),gain=tangent.norm().item())
    checks["spectral_seconds"] = time.perf_counter()-start
    Path(str(file)+"_spec.json").write_text(json.dumps(spec))
    print(name,"spectral done",checks["spectral_seconds"],flush=True)

    archive = {}
    for a in [0,L//2,L-4]:
        for p in pos:
            x = states[a][:,p].double()
            u = x/norm(x)[:,None]
            directions = [u]
            for seed in C["seeds"]:
                r = torch.randn(x.shape,generator=torch.Generator().manual_seed(seed),dtype=x.dtype)
                orth = r-(r*u).sum(-1,keepdim=True)*u
                directions.extend([r/norm(r)[:,None],orth/norm(orth)[:,None]])
            delta = torch.stack([v*norm(x)[:,None]*e for v in directions for e in C["eps"]])
            h = states[a].repeat(len(delta)+2,1,1)
            h.view(-1,N,T,x.size(-1))[2:,:,p] = (x+delta).float()
            track = []
            for i in range(a,L+1):
                y = h[:,p].reshape(-1,N,x.size(-1)).double()
                assert torch.equal(y[0],y[1])
                z = y/norm(y)[...,None]
                track.append(torch.stack([norm(y[2:]-y[0]),norm(z[2:]-z[0]).square()/2]))
                if i<L:
                    h = layer(i,h)
            log = head(h[:,p]).reshape(-1,N,model.config.vocab_size).double().log_softmax(-1)
            kl = ((log[0]-log[2:])*log[0].exp()).sum(-1)
            k = log.topk(C["k"]).indices
            top = k[2:,:,0]==k[0,:,0]
            shared = (k[2:,:,:,None]==k[0,:,None,:]).any(-1).sum(-1)
            key = f"{a}_{p}"
            archive[key] = torch.stack(track).numpy()
            archive["output_"+key] = torch.stack([kl,top,shared]).numpy()
            archive["scale_"+key] = norm(torch.stack(states[a:])[:,:,p]).numpy()
    np.savez_compressed(str(file)+"_probe.npz",**{k:v.astype("float32") for k,v in archive.items()})
    checks["seconds"] = time.perf_counter()-start
    Path(str(file)+"_checks.json").write_text(json.dumps(checks))
    print(name,checks["seconds"],flush=True)


for repo,rev in zip(C["models"],C["revisions"]):
    folder = snapshot_download(repo,revision=rev,allow_patterns=["*.json","*.safetensors"])
    tok = AutoTokenizer.from_pretrained(folder)
    ids = torch.tensor([tok.encode(t,add_special_tokens=False)[:T+1] for t in texts])
    trained = AutoModelForCausalLM.from_pretrained(folder,torch_dtype=torch.float32,attn_implementation="eager")
    for seed in [None]+C["random_init"]:
        torch.manual_seed(seed or 0)
        model = trained if seed is None else AutoModelForCausalLM.from_config(trained.config,attn_implementation="eager")
        assert next(model.parameters()).dtype == torch.float32
        experiment(model,ids,repo.split("/")[-1]+"_"+str(seed or "trained"))
        del model
    del trained

