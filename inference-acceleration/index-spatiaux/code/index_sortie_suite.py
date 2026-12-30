# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch","transformers","datasets","numpy"]
# ///
# Suite du test : filtre exact (borne garantie) sur Gemma 3, et diagnostic : borne statistique (ellipse d'erreur) au lieu de la borne garantie, sur les trois modeles
import os, json, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
DRY = os.environ.get("DRY"); MOD = [DRY] if DRY else ["unsloth/gemma-3-270m", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B"]
T0 = time.time(); log = lambda *a: print(*a, f"[{time.time()-T0:.0f}s]", flush=True); torch.set_grad_enabled(False); LEN, NC, NE, NG, NP, PL = (256, 40, 8, 48, 4, 32) if DRY else (512, 120, 20, 128, 12, 64); RS = (8, 16, 32, 64) if DRY else (32, 64, 128, 256); KA = (3, 4, 5, 6)
def dist2(X, M): return (X * X).sum(1)[:, None] - 2 * X @ M.T + (M * M).sum(1)
def cel(X, M): return torch.cat([dist2(x, M).argmin(1) for x in X.split(4096)])
def kmoyennes(X, C, it=12):
    M = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:C]].clone()
    for _ in range(it): a = cel(X, M); n = torch.bincount(a, minlength=C).float(); S = torch.zeros_like(M).index_add_(0, a, X); ok = n > 0; M[ok] = S[ok] / n[ok, None]
    return M
class Index:                      # kappa None : borne garantie (Cauchy-Schwarz) ; sinon moyenne + kappa ecarts types du reste, par token
    def __init__(s, W, Q, r, M, T, R, kappa=None):
        A = W @ Q; s.W, s.Q, s.r, s.a, s.M, s.T, s.k = W, Q, r, A[:, :r].contiguous(), M, T, kappa; b = A[:, r:]; s.n = b.norm(dim=1); y = (R @ Q)[:, r:]; mu = y.mean(0); s.mu = b @ mu; s.sd = ((b @ ((y - mu).T @ (y - mu) / len(y))) * b).sum(1).clamp_min(0).sqrt(); s.m2 = (M * M).sum(1) / 2; s.up = None if kappa is None else s.mu + kappa * s.sd
    def __call__(s, z):
        c = int((torch.mv(s.M, z) - s.m2).argmax()) if len(s.M) > 1 else 0; y = torch.mv(s.Q.T, z - s.M[c]); p = torch.addmv(s.T[c], s.a, y[:s.r]); i = int(p.argmax()); low = float(s.W[i] @ z) - 1e-3
        j = (torch.add(p, s.n, alpha=float(y[s.r:].norm()) * 1.0001) >= low if s.k is None else p + s.up >= low).nonzero()[:, 0]; s.c = len(j); return int(j[torch.mv(s.W[j], z).argmax()]) if s.c else i
    def lot(s, Z, kappas):        # comptage par lots : part a verifier et part de tokens retrouves ; temoin : les N meilleurs scores de p, meme N moyen
        o = {k: [0, 0, 0] for k in kappas}
        for z in Z.split(50):
            c = cel(z, s.M); y = (z - s.M[c]) @ s.Q; p = s.T[c] + y[:, :s.r] @ s.a.T; ex = z @ s.W.T; v, t = ex.max(1); low = ex.gather(1, p.argmax(1)[:, None]) - 1e-3; rang = (p > p.gather(1, t[:, None])).sum(1)
            for k in kappas: u = p + (y[:, s.r:].norm(dim=1, keepdim=True) * s.n * 1.0001 if k is None else s.mu + k * s.sd) >= low; n = u.sum(1); o[k][0] += float(n.sum()); o[k][1] += float((u.gather(1, t[:, None])[:, 0] | (p.argmax(1) == t)).sum()); o[k][2] += float((rang < max(1, n.float().mean())).sum())
        return {k: [100 * a / len(Z) / len(s.W), 100 * b / len(Z), 100 * c / len(Z)] for k, (a, b, c) in o.items()}
def ms(f, xs, rep=3):
    t = []
    for _ in range(rep):
        for x in xs: a = time.perf_counter(); f(x); t.append(time.perf_counter() - a)
    return 1e3 * float(np.median(t))
for nom in MOD:
    torch.set_num_threads(4); m = AutoModelForCausalLM.from_pretrained(nom, dtype=torch.float32).eval(); W = m.lm_head.weight.detach().clone(); V, d = W.shape
    if DRY: D = torch.load(os.environ["DONNEES"]); cal, ev = D["rel"][:NC * LEN].view(NC, LEN).long(), D["test"][:NE * LEN].view(NE, LEN).long()
    else:
        from datasets import load_dataset
        tok = AutoTokenizer.from_pretrained(nom); f = lambda s, n: tok("\n".join(x["text"] for x in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=s).select(range(4000 if s == "test" else 12000)) if x["text"].strip()), return_tensors="pt").input_ids[0][:n * LEN].view(n, LEN); cal, ev = f("train", NC), f("test", NE)
    base = m.model; et = lambda ids: torch.cat([base(x).last_hidden_state[:, 8:].flatten(0, 1) for x in ids.split(4)]); g = torch.Generator().manual_seed(0); Zc = et(cal); Zc = Zc[torch.randperm(len(Zc), generator=g)]; Zt = et(ev); Zt = Zt[torch.randperm(len(Zt), generator=g)[:2000]]; Zv, Zc = Zc[:2000], Zc[2000:]
    Q = torch.linalg.eigh((W.T @ W).double())[1].flip(1).float().contiguous(); log("MODELE", nom, V, d, "part de la sortie", round(V * d / sum(p.numel() for p in m.parameters()), 3)); C_ = {}
    for C in (1, 256 if DRY else 1024):
        M = torch.zeros(1, d) if C == 1 else kmoyennes(Zc, C); T = (M @ W.T).contiguous(); R = Zc - M[cel(Zc, M)]
        for r in RS:
            ix = Index(W, Q, r, M, T, R); a, b = ix.lot(Zv, (None,) + KA), ix.lot(Zt, (None,) + KA)
            for k in (None,) + KA:
                log("FILTRE", json.dumps(dict(modele=nom, origines=0 if C == 1 else C, axes=r, borne="garantie" if k is None else f"{k} ecarts types", verifies_pct=round(b[k][0], 3), retrouves_pct=round(b[k][1], 2), temoin_meilleurs_scores_pct=round(b[k][2], 2))))
                if k is not None and a[k][1] >= 99.9: C_[C, r, k] = (a[k][0], M, T, R)
        for r in RS:              # sur les etats de reglage : le reglage statistique le moins couteux par r
            q = [k for k in C_ if k[:2] == (C, r)]
            for k in sorted(q, key=lambda k: C_[k][0])[1:]: del C_[k]
    for nt in (1, 4):
        torch.set_num_threads(nt); dense = lambda z: int(torch.mv(W, z).argmax()); xs = list(Zt[:100]); td = ms(dense, xs); IX = {}
        for k, (_, M, T, R) in C_.items(): ix = Index(W, Q, k[1], M, T, R, k[2]); IX[k] = (ms(ix, list(Zv[:60])), ix)
        if not IX: log("SORTIE", nom, nt, "dense", td, "aucun reglage a 99,9 %"); continue
        k = min(IX, key=lambda k: IX[k][0]); best = IX[k][1]; log("SORTIE", json.dumps(dict(modele=nom, coeurs=nt, dense_ms=round(td, 3), index_ms=round(ms(best, xs), 3), reglage=list(k))))
        def genere(x, lire):
            o = base(x[None], use_cache=True); pk = o.past_key_values; t = lire(o.last_hidden_state[0, -1]); out = [t]; a = time.perf_counter()
            for _ in range(NG - 1): h = base(torch.tensor([[t]]), past_key_values=pk, use_cache=True).last_hidden_state[0, -1]; t = lire(h); out.append(t)
            return out, 1e3 * (time.perf_counter() - a) / (NG - 1)
        genere(ev[0, :PL], dense); R_ = {"dense": [], "index": []}; same = []
        for i, x in enumerate(ev[:NP, :PL]):
            r1 = {n: genere(x, l) for n, l in ([("dense", dense), ("index", best)][:: 1 if i % 2 else -1])}; [R_[n].append(v[1]) for n, v in r1.items()]; same.append(r1["dense"][0] == r1["index"][0])
        log("GENERATION", json.dumps(dict(modele=nom, coeurs=nt, **{n: [round(float(np.median(v)), 2), round(min(v), 2), round(max(v), 2)] for n, v in R_.items()}, textes_identiques=f"{sum(same)}/{len(same)}")))
    del m, C_, IX
log("FIN")
