# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch","transformers","datasets","numpy"]
# ///
"""Index spatial EXACT sur la couche de sortie d'un LLM, mesure sur processeur, un texte a la fois, choix du meilleur token.
Filtre puis raffinement, comme une jointure spatiale : 1. trouver la cellule de l'etat final z (origine locale m) ; 2. borne superieure du score de
chaque token : w.m (table) + r premiers axes + |reste de w||reste de z - m| ; 3. calcul exact des seuls tokens que la borne n'ecarte pas.
Comparaisons : produit complet, meme filtre sans origine locale, boules de tokens (principe de CSV-Decode, 2511.21702)."""
import os, json, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
DRY = os.environ.get("DRY"); MOD = [DRY] if DRY else ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "unsloth/gemma-3-270m"]; NT = [int(x) for x in os.environ.get("COEURS", "1,4").split(",")]
T0 = time.time(); log = lambda *a: print(*a, f"[{time.time()-T0:.0f}s]", flush=True); torch.set_grad_enabled(False); LEN, NC, NE, NG, NP, PL = (256, 40, 8, 48, 4, 32) if DRY else (512, 120, 20, 128, 12, 64)
RS, CS = ((8, 16, 32, 64), (0, 256)) if DRY else ((16, 32, 64, 96, 128, 192, 256), (0, 1024))
def dist2(X, M): return (X * X).sum(1)[:, None] - 2 * X @ M.T + (M * M).sum(1)
def kmoyennes(X, C, it=12):
    M = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:C]].clone()
    for _ in range(it): a = torch.cat([dist2(x, M).argmin(1) for x in X.split(4096)]); n = torch.bincount(a, minlength=C).float(); S = torch.zeros_like(M).index_add_(0, a, X); ok = n > 0; M[ok] = S[ok] / n[ok, None]
    return M
class Index:
    def __init__(s, W, Q, r, M=None, T=None):
        R = W @ Q; s.W, s.Q, s.r, s.a, s.n, s.M = W, Q.contiguous(), r, R[:, :r].contiguous(), R[:, r:].norm(dim=1), M
        if M is not None: s.T, s.m2 = T, (M * M).sum(1) / 2
    def __call__(s, z):
        if s.M is None: u = z; y = torch.mv(s.Q.T, u); p = torch.mv(s.a, y[:s.r])
        else: c = int((torch.mv(s.M, z) - s.m2).argmax()); u = z - s.M[c]; y = torch.mv(s.Q.T, u); p = torch.addmv(s.T[c], s.a, y[:s.r])
        e = float(y[s.r:].norm()) * (1 + 1e-4); i = int(p.argmax()); low = float(s.W[i] @ z); c = (torch.add(p, s.n, alpha=e) >= low - 1e-3 * (1 + abs(low) / 100)).nonzero()[:, 0]; s.c = len(c)
        return int(c[torch.mv(s.W[c], z).argmax()])
def ms(f, xs, rep=5):
    t = []
    for _ in range(rep):
        for x in xs: a = time.perf_counter(); f(x); t.append(time.perf_counter() - a)
    return 1e3 * float(np.median(t))
log("ENV", torch.__version__, "coeurs", os.cpu_count(), os.popen("grep -m1 'model name' /proc/cpuinfo").read().strip())
for nom in MOD:
    torch.set_num_threads(max(NT)); m = AutoModelForCausalLM.from_pretrained(nom, dtype=torch.float32).eval(); W = m.lm_head.weight.detach().clone(); V, d = W.shape
    if DRY: D = torch.load(os.environ["DONNEES"]); cal, ev = D["rel"][:NC * LEN].view(NC, LEN).long(), D["test"][:NE * LEN].view(NE, LEN).long()
    else:
        from datasets import load_dataset
        tok = AutoTokenizer.from_pretrained(nom); f = lambda s, n: tok("\n".join(x["text"] for x in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=s).select(range(4000 if s == "test" else 12000)) if x["text"].strip()), return_tensors="pt").input_ids[0][:n * LEN].view(n, LEN); cal, ev = f("train", NC), f("test", NE)
    base = m.model; et = lambda ids: torch.cat([base(x).last_hidden_state[:, 8:].flatten(0, 1) for x in ids.split(4)]); Zc, Zt = et(cal), et(ev); g = torch.Generator().manual_seed(0); zt = Zt[torch.randperm(len(Zt), generator=g)[:1000]]; zr = Zc[torch.randperm(len(Zc), generator=g)[:100]]
    log("MODELE", nom, "vocabulaire", V, "dim", d, "part de la sortie dans les parametres", round(V * d / sum(p.numel() for p in {id(p): p for p in m.parameters()}.values()), 3), "etats de reglage", len(Zc))
    ex = zt @ W.T; top = ex.max(1).values; val, vec = torch.linalg.eigh((W.T @ W).double()); Q = vec.flip(1).float(); e = val.flip(0); log("SPECTRE part de la norme des tokens dans les r premiers axes", {r: round(float(e[:r].sum() / e.sum()), 3) for r in RS if r < d})
    Mt = kmoyennes(W, 2000 if V > 8000 else 256, 6); a = torch.cat([dist2(w, Mt).argmin(1) for w in W.split(4096)]); rad = torch.zeros(len(Mt)).scatter_reduce(0, a, (W - Mt[a]).norm(dim=1), "amax"); nb = torch.bincount(a, minlength=len(Mt)).float(); log("BOULES", len(Mt), "tokens a verifier %", round(100 * float((((zt @ Mt.T + rad * zt.norm(dim=1, keepdim=True)) >= top[:, None]) * nb).sum(1).mean() / V), 2))
    IX = {}; Ms = {C: kmoyennes(Zc, C) if C else None for C in CS}
    for C in CS:
        T_ = (Ms[C] @ W.T).contiguous() if C else None       # table partagee : score exact de chaque token a chaque origine
        for r in RS:
            if r >= d: continue
            ix = Index(W, Q, r, Ms[C], T_); n, bon = [], []
            for j, z in enumerate(zt): i = ix(z); n.append(ix.c); bon.append(float(ex[j, i]) >= float(top[j]) - 1e-3 * (1 + abs(float(top[j])) / 100))
            IX[C, r] = ix; log("FILTRE", json.dumps(dict(modele=nom, origines=C, axes=r, verifies_pct=round(100 * np.mean(n) / V, 3), verifies_p95_pct=round(100 * np.percentile(n, 95) / V, 3), exact_pct=100 * float(np.mean(bon)))))
    for nt in NT:
        torch.set_num_threads(nt); dense = lambda z: int(torch.mv(W, z).argmax()); xs = list(zt[:150]); td = ms(dense, xs); tr = {k: ms(ix, list(zr), 2) for k, ix in IX.items()}; res = dict(modele=nom, coeurs=nt, dense_ms=round(td, 3))
        choix = {C: min((k for k in tr if k[0] == C), key=tr.get) for C in CS}
        for C, k in choix.items(): res[f"index_{C}_origines"] = dict(axes=k[1], ms=round(ms(IX[k], xs), 3))
        log("SORTIE", json.dumps(res)); best = IX[min(choix.values(), key=tr.get)]
        def genere(x, lire):
            o = base(x[None], use_cache=True); pk = o.past_key_values; t = lire(o.last_hidden_state[0, -1]); out = [t]; a = time.perf_counter()
            for _ in range(NG - 1): h = base(torch.tensor([[t]]), past_key_values=pk, use_cache=True).last_hidden_state[0, -1]; t = lire(h); out.append(t)
            return out, 1e3 * (time.perf_counter() - a) / (NG - 1)
        genere(ev[0, :PL], dense); R = {"dense": [], "index": []}; same = []
        for x in ev[:NP, :PL]: o1, t1 = genere(x, dense); o2, t2 = genere(x, best); R["dense"].append(t1); R["index"].append(t2); same.append(o1 == o2)
        log("GENERATION", json.dumps(dict(modele=nom, coeurs=nt, **{k: [round(float(np.median(v)), 2), round(min(v), 2), round(max(v), 2)] for k, v in R.items()}, textes_identiques=f"{sum(same)}/{len(same)}")))
    del m, IX
log("FIN")
