# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch","transformers","datasets","pysr","scikit-learn","numpy","huggingface_hub"]
# ///
"""Remplacer les couches k..63 de Monad par une fonction f(h_k) : sortie anticipee, lineaire, MLP, PySR.
MODE=cheap (GPU: bases + latence) | pysr (CPU) ; KS=couches ; DRY=1 = modele aleatoire local, sans PySR.
Lancements : MODE=cheap KS=48,56,60,63 | MODE=cheap KS=8,16,24,32,40 | MODE=pysr KS=32,48,60,16,63 SEC=30 | MODE=cheap KS=32 SRK=32 SEC=10 PROCS=4
Prevoir 32 Go de RAM pour MODE=pysr avec 8 processus."""
import os, sys, json, time, math, copy
import numpy as np
E = os.environ.get
MODE, DRY = E("MODE", "cheap"), E("DRY") == "1"
KS = [int(x) for x in E("KS", "8,16,24,32,40,48,56,60,63").split(",")]
SEC = int(E("SEC", "45")); PROCS = int(E("PROCS", "8")); NDIM = int(E("NDIM", "256"))
NFIT, NVAL, NTEST, L = (8, 2, 3, 48) if DRY else (800, 100, 200, 512)
FORMS = E("FORMS", "direct,residual").split(",")

def fit_sr(job):
    """Un regresseur symbolique par dimension de sortie ; equation choisie sur validation."""
    d, X, y, Xv, yv, seed = job
    if DRY:
        b = np.linalg.lstsq(X[:, :2], y, rcond=None)[0]
        return d, f"{b[0]:.6f}*x0 + {b[1]:.6f}*x1", 5
    from pysr import PySRRegressor
    m = PySRRegressor(maxsize=20, niterations=100000, timeout_in_seconds=SEC, binary_operators=["+", "*"],
        unary_operators=["cos", "exp", "sin", "inv(x) = 1/x"], extra_sympy_mappings={"inv": lambda x: 1 / x},
        elementwise_loss="loss(p, t) = (p - t)^2", parallelism="serial", batching=True, batch_size=500,
        random_state=seed, progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull")
    m.fit(X, y)
    best = (np.mean((yv - y.mean()) ** 2), f"{y.mean():.6f}", 1)
    for i, r in m.equations_.iterrows():
        with np.errstate(all="ignore"):
            p = np.asarray(m.predict(Xv, index=i), dtype=float)
        e = np.mean((p - yv) ** 2)
        if np.isfinite(e) and e < best[0]: best = (e, str(r["equation"]), int(r["complexity"]))
    return d, best[1], best[2]

def main():
    import torch, torch.nn as nn, torch.nn.functional as F, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda *a: print(*a, flush=True)
    log("ENV", torch.__version__, transformers.__version__, dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "cpus", os.cpu_count())
    torch.manual_seed(0); rng = np.random.default_rng(0)
    if DRY:
        cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=768, num_hidden_layers=64, num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True)
        model = LlamaForCausalLM(cfg).float().eval(); tok = None
        docs = [torch.randint(0, 512, (L,)) for _ in range(NFIT + NVAL + NTEST)]; wiki = docs[-3:]
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        tok = AutoTokenizer.from_pretrained("PleIAs/Monad")
        model = AutoModelForCausalLM.from_pretrained("PleIAs/Monad", dtype=torch.float32).to(dev).eval()
        files = sorted(f for f in HfApi().list_repo_files("PleIAs/SYNTH", repo_type="dataset") if f.endswith(".parquet"))
        need, seen, docs = NFIT + NVAL + NTEST, set(), []
        shards = [files[int(i)] for i in np.linspace(0, len(files) - 1, 5)]
        for s in shards:
            n = 0
            for r in load_dataset("PleIAs/SYNTH", data_files=s, split="train", streaming=True):
                key = r["query_seed_url"] or r["query"]
                if r["language"] != "en" or key in seen: continue   # un seul document par article source
                t = f"<|im_start|>user\n{r['query']}<|im_end|>\n<|im_start|>assistant\n<think>\n{r['synthetic_reasoning']}\n</think>\n{r['synthetic_answer']}<|im_end|>"
                ids = tok(t, return_tensors="pt").input_ids[0][:L]
                if len(ids) < 128: continue
                seen.add(key); docs.append(ids); n += 1
                if n >= math.ceil(need / 5): break
        docs = [docs[i] for i in rng.permutation(len(docs))][:need]
        w = "\n".join(r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"))
        wiki = [tok(c, return_tensors="pt").input_ids[0][:L] for c in w.split("\n = ") if len(c) > 1500][:100]
    split = {"fit": docs[:NFIT], "val": docs[NFIT:NFIT + NVAL], "test": docs[NFIT + NVAL:], "wiki": wiki}
    layers, norm, W = model.model.layers, model.model.norm, model.lm_head.weight.detach()

    # --- activations : h_k = entree du bloc k ; z = norm(h_64) = entree de lm_head
    H, Z, Y, D = {}, {}, {}, {}
    with torch.no_grad():
        x = docs[0][None].to(dev); o = model(x, output_hidden_states=True); raw = {}
        hk = [layers[i].register_forward_hook(lambda m, a, r, i=i: raw.__setitem__(i, r[0] if isinstance(r, tuple) else r)) for i in (62, 63)]
        model(x); [h.remove() for h in hk]
        log("INDICES n_hidden_states", len(o.hidden_states), "| hs[0]==embedding", torch.equal(o.hidden_states[0], model.model.embed_tokens(x)),
            "| hs[63]==sortie bloc 62", torch.allclose(o.hidden_states[63], raw[62]), "| hs[64]==norm(sortie bloc 63)", torch.allclose(o.hidden_states[64], norm(raw[63]), atol=1e-4))
        for s, ds in split.items():
            h, z, y, di = {k: [] for k in KS}, [], [], []
            for j, ids in enumerate(ds):
                o = model.model(ids[None].to(dev), output_hidden_states=True)
                for k in KS: h[k].append(o.hidden_states[k][0, 1:-1].cpu())     # sans <bos>, avec token suivant connu
                z.append(o.last_hidden_state[0, 1:-1].cpu()); y.append(ids[2:]); di += [j] * (len(ids) - 2)
            H[s] = {k: torch.cat(v) for k, v in h.items()}; Z[s] = torch.cat(z); Y[s] = torch.cat(y); D[s] = np.array(di)
            log("DATA", s, "docs", len(ds), "tokens", len(Y[s]))
    rms = lambda h: h / h.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()

    def score(s, f, k):
        kl, ag, ce, ce0 = [], [], [], []
        with torch.no_grad():
            for i in range(0, len(Y[s]), 4096):
                P = F.log_softmax(Z[s][i:i+4096].to(dev) @ W.T, -1); Q = F.log_softmax(f(H[s][k][i:i+4096].to(dev)) @ W.T, -1); t = Y[s][i:i+4096].to(dev)
                kl.append((P.exp() * (P - Q)).sum(-1)); ag.append((P.argmax(-1) == Q.argmax(-1)).float())
                ce.append(F.nll_loss(Q, t, reduction="none")); ce0.append(F.nll_loss(P, t, reduction="none"))
        a = np.stack([torch.cat(v).cpu().double().numpy() for v in (kl, ag, ce, ce0)], 1)
        n = D[s].max() + 1; S = np.stack([np.bincount(D[s], a[:, c], n) for c in range(4)], 1); C = np.bincount(D[s], minlength=n)
        ix = np.random.default_rng(1).integers(0, n, (1000, n)); b = S[ix].sum(1) / C[ix].sum(1)[:, None]   # bootstrap par document
        MED[0] = float(np.median(a[:, 0])); return a.mean(0), np.percentile(b, [2.5, 97.5], axis=0)
    RES = []; MED = [0]
    def rep(name, k, f):
        for s in ("test", "wiki"):
            m, c = score(s, f, k)
            r = dict(m=name, k=k, s=s, kl=round(m[0], 3), kl_med=round(MED[0], 3), kl_ci=[round(v, 3) for v in c[:, 0]], top1=round(100 * m[1], 1), top1_ci=[round(100 * v, 1) for v in c[:, 1]], ce=round(m[2], 3), ce_full=round(m[3], 3))
            RES.append(r); log("RES", json.dumps(r))

    class Tr(nn.Module):       # rms(h) -> centre-reduit -> lineaire (+ MLP)
        def __init__(s, mu, sd, A, b, hid=0):
            super().__init__(); s.register_buffer("mu", mu); s.register_buffer("sd", sd); s.lin = nn.Linear(256, 256); s.lin.weight.data = A.clone(); s.lin.bias.data = b.clone()
            s.mlp = nn.Sequential(nn.Linear(256, hid), nn.SiLU(), nn.Linear(hid, 256)) if hid else None
            if hid: nn.init.zeros_(s.mlp[2].weight); nn.init.zeros_(s.mlp[2].bias)
        def forward(s, h):
            u = ((rms(h.float()) - s.mu) / s.sd).to(s.lin.weight.dtype); y = s.lin(u)
            return y + s.mlp(u) if s.mlp else y
    def ridge(k):
        U = rms(H["fit"][k]); mu, sd = U.mean(0), U.std(0) + 1e-6; U = ((U - mu) / sd).double(); T = Z["fit"].double(); b = T.mean(0)
        A = torch.linalg.solve(U.T @ U + 1e-3 * len(U) * torch.eye(256).double(), U.T @ (T - b)).T
        return Tr(mu, sd, A.float(), b.float()).to(dev)
    def train_kl(t, k, steps=10 if DRY else 3000, bs=2048):
        t = copy.deepcopy(t).to(dev); opt = torch.optim.AdamW(t.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        X, T = H["fit"][k].to(dev), Z["fit"].to(dev)
        for _ in range(steps):
            i = torch.randint(0, len(X), (bs,), device=dev)
            with torch.no_grad(): P = F.log_softmax(T[i] @ W.T, -1)
            loss = (P.exp() * (P - F.log_softmax(t(X[i]) @ W.T, -1))).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        return t.eval()

    uni = Z["fit"].mean(0).to(dev); rep("moyenne", 0 if 0 in KS else KS[0], lambda h: uni.expand(len(h), -1))
    keep = {}
    for k in KS:
        rep("sortie_anticipee", k, lambda h: norm(h))
        r = ridge(k); rep("lineaire_mse", k, r); keep[k] = {"lineaire": r}
        if MODE == "cheap":
            keep[k]["lineaire"] = train_kl(r, k); rep("lineaire_kl", k, keep[k]["lineaire"])
            m = train_kl(Tr(r.mu, r.sd, r.lin.weight.data, r.lin.bias.data, 1024), k); rep("mlp_kl", k, m); keep[k]["mlp"] = m

    def sr_module(eqs, feats, mu, sd, base):
        """Traduit les equations en un seul module torch (une expression par dimension)."""
        import re
        lines = []
        for d, e in enumerate(eqs):
            lines.append(f"o{d} = c[{d}] + s[{d}]*(" + re.sub(r"\bx(\d+)\b", lambda q: f"u[...,{feats[d][int(q[1])]}]", e).replace("^", "**") + ")*one")
        src = "def g(u, c, s, one):\n  " + "\n  ".join(lines) + "\n  return torch.stack([" + ",".join(f"o{d}" for d in range(len(eqs))) + "],-1)"
        ns = {"torch": torch, "inv": lambda v: 1 / v}
        for n in ("cos", "sin", "exp"): ns[n] = (lambda n: lambda v: getattr(torch, n)(v) if torch.is_tensor(v) else getattr(math, n)(v))(n)
        exec(src, ns)
        class SR(nn.Module):
            def __init__(s, c, sc, lo=None, hi=None): super().__init__(); s.lo = None if lo is None else lo.to(dev); s.hi = None if hi is None else hi.to(dev); s.register_buffer("mu", mu); s.register_buffer("sd", sd); s.register_buffer("c", c); s.register_buffer("sc", sc); s.base = base
            def forward(s, h):
                u = (rms(h.float()) - s.mu) / s.sd; y = ns["g"](u, s.c, s.sc, torch.ones_like(u[..., 0]))
                y = torch.nan_to_num(y, 0., 0., 0.); y = y if s.lo is None else torch.minimum(torch.maximum(y, s.lo), s.hi); y = y + s.base(h).float() if s.base is not None else y
                return y.to(h.dtype)
        return SR

    if MODE == "pysr" or E("SRK"):
        import multiprocessing as mp
        from sklearn.linear_model import orthogonal_mp_gram
        from sklearn.ensemble import ExtraTreesRegressor
        if not DRY: import subprocess; subprocess.run([sys.executable, "-c", "import pysr"], check=True)   # installe Julia une seule fois
        pool = mp.get_context("spawn").Pool(PROCS)
        NP = 300 if DRY else 5000
        for k in ([int(E("SRK"))] if E("SRK") else KS):
            r = keep[k]["lineaire"] if MODE == "pysr" else ridge(k); mu, sd = r.mu.cpu(), r.sd.cpu()
            U = ((rms(H["fit"][k]) - mu) / sd).numpy(); Uv = ((rms(H["val"][k]) - mu) / sd).numpy()
            i1 = np.random.default_rng(2).choice(len(U), NP, replace=False); iv = np.random.default_rng(3).choice(len(Uv), min(NP, len(Uv)), replace=False)
            for form in FORMS:
                t0 = time.time(); T, Tv = Z["fit"].numpy(), Z["val"].numpy()
                if form == "residual":
                    with torch.no_grad(): T = T - r(H["fit"][k].to(dev)).cpu().numpy(); Tv = Tv - r(H["val"][k].to(dev)).cpu().numpy()
                c, sc = T.mean(0), T.std(0) + 1e-6; G = U.T @ U / len(U); jobs, feats, sp = [], [], np.zeros((256, 256), np.float32)
                for d in range(NDIM):
                    y = (T[:, d] - c[d]) / sc[d]
                    if form == "direct":
                        w = orthogonal_mp_gram(G, U.T @ y / len(U), n_nonzero_coefs=16); f = np.argsort(-abs(w))[:16]
                    else:
                        f = np.argsort(-ExtraTreesRegressor(60, max_features=0.2, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(U[i1], y[i1]).feature_importances_)[:16]
                    b = np.linalg.lstsq(U[:, f], y, rcond=None)[0]; sp[d, f] = b * sc[d]; feats.append(f)
                    jobs.append((d, U[i1][:, f], y[i1], Uv[iv][:, f], (Tv[iv, d] - c[d]) / sc[d], d))
                eqs, cx = ["0.0"] * 256, [0] * 256; feats += [list(range(16))] * (256 - NDIM)
                for n, (d, e, q) in enumerate(pool.imap_unordered(fit_sr, jobs)):
                    eqs[d], cx[d] = e, q
                    if n % 64 == 0: log("SR", k, form, n, round(time.time() - t0), "s")
                ct, st = torch.tensor(c), torch.tensor(sc)
                m = sr_module(eqs, feats, mu, sd, copy.deepcopy(r).cpu() if form == "residual" else None); json.dump([eqs, [[int(q) for q in f] for f in feats], c.tolist(), sc.tolist()], open(f"eqs_{k}_{form}.json", "w"))
                rep("pysr_" + form, k, m(ct, st).to(dev).eval()); m = m(ct, st, torch.tensor(T.min(0)), torch.tensor(T.max(0))).to(dev).eval()
                rep("pysr_" + form + "_borne", k, m); keep[k]["pysr_" + form] = m
                with torch.no_grad():
                    zv = Z["test"].numpy(); pr = np.concatenate([m(x.to(dev)).cpu().numpy() for x in H["test"][k].split(4096)]); v = ((zv - zv.mean(0)) ** 2).mean(0)
                    r2 = 1 - ((pr - zv) ** 2).mean(0) / v; rl = np.concatenate([r(x.to(dev)).cpu().numpy() for x in H["test"][k].split(4096)]); r2l = 1 - ((rl - zv) ** 2).mean(0) / v
                log("R2", k, form, "pysr median", round(float(np.median(r2)), 3), "lineaire median", round(float(np.median(r2l)), 3), "dims ou pysr>lineaire", int((r2 > r2l).sum()), "complexite moy", np.mean(cx))
                log("EQ", k, form, json.dumps({d: [eqs[d], [int(q) for q in feats[d]]] for d in range(3)}))
                if form == "direct":
                    S = Tr(mu, sd, torch.tensor(sp), ct).to(dev); rep("lineaire_16var", k, S)
        pool.terminate()

    # --- latence de bout en bout : couches k..63 reellement retirees, cache KV reduit a k couches
    if MODE == "cheap" or E("LAT"):
        dt = torch.float16 if dev == "cuda" else torch.float32
        prompt = docs[NFIT + NVAL][:32 if DRY else 128][None].to(dev); N = 8 if DRY else 128
        def bench(k, nm, bs):
            m = copy.deepcopy(model).to(dt); m.model.layers = m.model.layers[:k]; m.config.num_hidden_layers = k
            if nm: m.model.norm = copy.deepcopy(nm).to(dt) if not nm.__class__.__name__ == "SR" else nm
            x = prompt.expand(bs, -1); a = dict(attention_mask=torch.ones_like(x), do_sample=False, min_new_tokens=N, max_new_tokens=N, pad_token_id=0)
            T = []
            for i in range(3 if DRY else 7):
                if dev == "cuda": torch.cuda.synchronize()
                t = time.perf_counter(); g = m.generate(x, **a)
                if dev == "cuda": torch.cuda.synchronize()
                T.append(time.perf_counter() - t)
            return np.median(T[2:]) / N * 1e3, g[0, x.shape[1]:]
        for bs in (1, 16):
            full, g0 = bench(64, None, bs); log("LAT", json.dumps(dict(k=64, m="complet", bs=bs, ms_tok=round(full, 3), acc=1.0)))
            if tok and bs == 1: log("GEN complet:", repr(tok.decode(g0[:80])))
            for k in KS:
                for name, nm in [("sortie_anticipee", None)] + list(keep[k].items()):
                    t, g = bench(k, nm, bs); log("LAT", json.dumps(dict(k=k, m=name, bs=bs, ms_tok=round(t, 3), acc=round(full / t, 2))))
                    if tok and bs == 1 and name != "sortie_anticipee": log("GEN", k, name, repr(tok.decode(g[:80])))
    log("FIN")

if __name__ == "__main__": main()
