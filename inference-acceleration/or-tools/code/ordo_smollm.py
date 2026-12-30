# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch","transformers","datasets","numpy","huggingface_hub"]
# ///
"""Ordonnancement des couches d'un modele de type Llama : quelles couches executer en parallele, a latence donnee.
1. latence reelle d'un etage de w couches paralleles ; 2. perte (KL) mesuree pour chaque groupe et chaque paire de couches ;
3. plan optimal par programmation dynamique (ordre conserve) ; 4. comparaison aux methodes simples : fidelite sur textes de test,
vitesse reelle avec cache KV, generation libre. DRY=1 : modele aleatoire local, pour verifier le code."""
import os, json, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
DRY = os.environ.get("DRY") == "1"; T0 = time.time(); MODELE = os.environ.get("MODELE", "HuggingFaceTB/SmolLM2-135M")
log = lambda *a: print(*a, f"[{time.time()-T0:.0f}s]", flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_grad_enabled(False)
LEN = 48 if DRY else 512; NF, NV, NC, NT, NW = (12, 4, 4, 6, 4) if DRY else (600, 60, 24, 200, 100); STEPS = 5 if DRY else 2000
PL, NG, NP, REP = (8, 8, 2, 2) if DRY else (128, 128, 16, 7)
if DRY:
    model = LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=12, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)).float().eval(); tok = None
    docs = [torch.randint(2, 512, (LEN,)) for _ in range(NF + NV + NC + NT + NW)]
else:
    from datasets import load_dataset
    from huggingface_hub import HfApi
    tok = AutoTokenizer.from_pretrained(MODELE); model = AutoModelForCausalLM.from_pretrained(MODELE, dtype=torch.float32).to(dev).eval()
    ds = "HuggingFaceTB/smollm-corpus"; files = sorted(f for f in HfApi().list_repo_files(ds, repo_type="dataset") if f.startswith("cosmopedia-v2/") and f.endswith(".parquet"))
    need, seen, docs = NF + NV + NC + NT, set(), []
    for s in [files[int(i)] for i in np.linspace(0, len(files) - 1, 5)]:
        n = 0
        for r in load_dataset(ds, data_files=s, split="train", streaming=True):
            if r["prompt"] in seen: continue
            ids = tok("<|endoftext|>" + r["text"].strip(), return_tensors="pt").input_ids[0][:LEN]
            if len(ids) < LEN: continue
            seen.add(r["prompt"]); docs.append(ids); n += 1
            if n >= math.ceil(need / 5): break
    docs = [docs[i] for i in rng.permutation(len(docs))][:need]
    w = tok("\n".join(r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")), return_tensors="pt").input_ids[0]
    docs += [torch.cat([docs[0][:1], w[i * (LEN - 1):(i + 1) * (LEN - 1)]]) for i in range(NW)]
IDS = torch.stack(docs).to(dev); b = np.cumsum([0, NF, NV, NC, NT, NW]).tolist(); SP = {n: (b[i], b[i + 1]) for i, n in enumerate(("fit", "val", "cal", "test", "wiki"))}; assert len(IDS) == b[-1]
cfg = model.config; L, d, W, H_, KV = cfg.num_hidden_layers, cfg.hidden_size, model.lm_head.weight, cfg.num_attention_heads, cfg.num_key_value_heads
dh = getattr(cfg, "head_dim", None) or d // H_; eps = cfg.rms_norm_eps; norm = model.model.norm; E_ = model.model.embed_tokens
log("ENV", MODELE, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "couches", L, "dim", d, SP)
COS, SIN = [t[0].to(dev) for t in model.model.rotary_emb(torch.zeros(1, 1, d, device=dev), torch.arange(LEN + 300, device=dev)[None])]
rot = lambda x: torch.cat([-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]], -1)
class Etage:                     # G couches lancees en parallele sur le meme etat h ; renvoie h + somme de leurs apports
    def __init__(s, js):
        g = [model.model.layers[j] for j in js]; s.G = len(js); st = lambda f: torch.stack([f(l) for l in g]); t = lambda f: st(f).transpose(1, 2).contiguous(); s.c = None
        s.n1, s.n2 = st(lambda l: l.input_layernorm.weight)[:, None], st(lambda l: l.post_attention_layernorm.weight)[:, None]
        s.q, s.k, s.v, s.o = (t(lambda l, n=n: getattr(l.self_attn, n).weight) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        s.gt, s.up, s.dn = (t(lambda l, n=n: getattr(l.mlp, n).weight) for n in ("gate_proj", "up_proj", "down_proj"))
    def nrm(s, x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
    def reset(s, B, n): s.c = [torch.zeros(s.G * B, KV, n, dh, device=dev) for _ in range(2)]
    def __call__(s, h, pos=0):
        B, T, _ = h.shape; G = s.G; x0 = h.reshape(1, B * T, d).expand(G, -1, -1); y = s.nrm(x0, s.n1); sh = lambda w, n: torch.bmm(y, w).view(G * B, T, n, dh).transpose(1, 2)
        q, k, v = sh(s.q, H_), sh(s.k, KV), sh(s.v, KV); c, si = COS[pos:pos + T], SIN[pos:pos + T]; q, k = q * c + rot(q) * si, k * c + rot(k) * si
        if s.c is not None: s.c[0][:, :, pos:pos + T] = k; s.c[1][:, :, pos:pos + T] = v; k, v = s.c[0][:, :, :pos + T], s.c[1][:, :, :pos + T]
        if KV != H_: k, v = k.repeat_interleave(H_ // KV, 1), v.repeat_interleave(H_ // KV, 1)
        a = torch.bmm(F.scaled_dot_product_attention(q, k, v, is_causal=T > 1).transpose(1, 2).reshape(G, B * T, -1), s.o); y = s.nrm(x0 + a, s.n2)
        u = a + torch.bmm(F.silu(torch.bmm(y, s.gt)) * torch.bmm(y, s.up), s.dn); return h + (u[0] if G == 1 else u.sum(0)).view(B, T, d)
ONE = [Etage([j]) for j in range(L)]
def run(S, ids):
    h = E_(ids)
    for g in S: h = ONE[g[0]](h) if len(g) == 1 else h + sum(ONE[j](h) - h for j in g)
    return h
FULL = [[j] for j in range(L)]; x = IDS[:2]; e = float((norm(run(FULL, x)) - model.model(x).last_hidden_state).norm() / norm(run(FULL, x)).norm()); log("CONTROLE reimplementation, ecart relatif", e); assert e < 1e-2
g = Etage([3, 4, 5]); h = E_(x); a1, a2 = g(h), h + sum(ONE[j](h) - h for j in (3, 4, 5)); e = float((a1 - a2).norm() / a2.norm()); log("CONTROLE etage parallele", e); assert e < 1e-3

# --- 1. latence d'un etage selon sa largeur
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
def generate(gs, x, read=None):
    for g in gs: g.reset(len(x), PL + NG)
    def f(ids, pos):
        h = E_(ids)
        for g in gs: h = g(h, pos)
        h = h[:, -1]; return ((norm(h) if read is None else read(h)) @ W.T).argmax(-1)
    t = f(x, 0); out = [t]; sync(); t0 = time.perf_counter()
    for i in range(NG - 1): t = f(t[:, None], PL + i); out.append(t)
    sync(); return torch.stack(out, 1), (time.perf_counter() - t0) / (NG - 1) * 1e3
PR = IDS[SP["test"][0]:SP["test"][0] + NP, :PL]
def lat(cfgs, bs, rep=REP):      # mesures entrelacees : {nom: (etages, lecture)}
    T = {k: [] for k in cfgs}
    for i in range(rep + 1):
        for k, (g, r) in cfgs.items():
            t = generate(g, PR[:bs], r)[1]
            if i: T[k].append(t)
    return {k: (float(np.median(v)), min(v), max(v)) for k, v in T.items()}
WS = [1, 2, 3, 4, 6, 8, 12]; NS = 5; CW = {}
for bs in (1, NP):
    c = {w: ([Etage([(i * w + j) % L for j in range(w)]) for i in range(NS)], None) for w in WS}; c["dix"] = ([Etage([i]) for i in range(2 * NS)], None)
    r = {k: v[0] for k, v in lat(c, bs, 5).items()}; u = max((r["dix"] - r[1]) / NS, 1e-9); CW[bs] = {w: 1 + (r[w] - r[1]) / NS / u for w in WS}
    log("LARGEUR", json.dumps(dict(lot=bs, ms_par_couche=round(u, 4), cout_relatif={w: round(v, 3) for w, v in CW[bs].items()})))
del c
cw = [0] + [max(1., float(np.interp(w, WS, [CW[1][k] for k in WS]))) for w in range(1, max(WS) + 1)]; cw = np.maximum.accumulate(cw); cw[1] = 1.   # plan optimise pour un texte a la fois
if DRY: cw = np.array([0, 1] + [1.2] * (max(WS) - 1))
WM = max(WS); cout = lambda S: float(sum(cw[len(g)] for g in S))

# --- 2. perte de chaque groupe consecutif et de chaque paire
ca = IDS[slice(*SP["cal"])]; Hc = [E_(ca)]
for j in range(L): Hc.append(ONE[j](Hc[-1]))
zc = norm(Hc[-1]).flatten(0, 1)
def klz(z1, z2):
    s = 0.
    for a, b in zip(z1.split(2048), z2.split(2048)): p = F.log_softmax(a @ W.T, -1); s += (p.exp() * (p - F.log_softmax(b @ W.T, -1))).sum()
    return float(s) / len(z1)
def suite(h, j):
    for k in range(j, L): h = ONE[k](h)
    return klz(zc, norm(h).flatten(0, 1))
kl = lambda S: klz(zc, norm(run(S, ca)).flatten(0, 1))
GR = np.zeros((L + 1, L + 1)); PA = np.zeros((L, L)); D1 = np.zeros(L); 
for a in range(L):
    h = Hc[a]; s = Hc[a + 1] - h; D1[a] = suite(h, a + 1)
    for b in range(a + 2, min(a + WM, L) + 1): s = s + ONE[b - 1](h) - h; GR[a, b] = suite(h + s, b)
    da = Hc[a + 1] - Hc[a]
    for b in range(a + 1, min(a + WM, L)): y = Hc[b] - da; PA[a, b] = suite(Hc[b] + ONE[b](y) - y, b + 1)
log("SUPPRESSION", D1.round(3).tolist()); log("GROUPES DE 2", [round(GR[a, a + 2], 3) for a in range(L - 1)]); log("GROUPES DE 4", [round(GR[a, a + 4], 3) for a in range(L - 3)])

# --- 3. plans
Q = 20
def dp(B, G):                    # ordre conserve, toutes les couches gardees : optimum exact
    Wm = int(B * Q + 1e-6); F_ = {(0, 0): (0., [])}
    for b in range(1, L + 1):
        for a in range(max(0, b - WM), b):
            c = math.ceil(cw[b - a] * Q - 1e-9)
            for w in range(Wm - c + 1):
                if (a, w) in F_:
                    v = F_[a, w][0] + G(a, b)
                    if v < F_.get((b, w + c), (9e9,))[0]: F_[b, w + c] = (v, F_[a, w][1] + [list(range(a, b))])
    return min((F_[L, w] for w in range(Wm + 1) if (L, w) in F_), key=lambda z: z[0], default=(None, None))
def regulier(B):                 # couches seules aux deux bouts, milieu en groupes de tailles egales a 1 pres
    c = []
    for a in range(int(B)):
        for b in range(int(B) - a):
            for n in range(1, int(B) - a - b + 1):
                S = [[i] for i in range(a)] + [g.tolist() for g in np.array_split(np.arange(a, L - b), n) if len(g)] + [[i] for i in range(L - b, L)]
                if max(map(len, S)) <= WM and B - 1 < cout(S) <= B + 1e-6: c.append(S)
    return min(c, key=kl) if c else None
BUD = (6,) if DRY else (15, 10); PLANS = {("complet", L): FULL}
for B in BUD:
    p = {"premieres couches": FULL[:B], "bloc supprime": min(([[i] for i in range(L) if not a <= i < a + L - B] for a in range(B + 1)), key=kl)}; S = list(range(L))
    while len(S) > B: S = min(([y for y in S if y != z] for z in S), key=lambda q: kl([[y] for y in q]))
    p["suppression gloutonne"] = [[i] for i in S]; p["groupes reguliers"] = regulier(B)
    o1, p["plan optimise (groupes)"] = dp(B, lambda a, b: GR[a, b]); o2, p["plan optimise (paires)"] = dp(B, lambda a, b: PA[a:b, a:b].sum())
    log("PREVU", B, o1, o2)
    for k, S in p.items():
        if S: PLANS[k, B] = S; log("PLAN", json.dumps(dict(budget=B, methode=k, cout=round(cout(S), 2), etages=len(S), couches=sum(map(len, S)), kl_cal=round(kl(S), 4), plan=S)))
del Hc

# --- 4. fidelite : lecture finale lineaire puis MLP, reglee de la meme facon pour toutes les methodes
bat = lambda s, n=16: [(i, min(i + n, SP[s][1])) for i in range(*SP[s], n)]
def fin(S, s): return torch.cat([run(S, IDS[a:b])[:, :-1].half() if dev == "cuda" else run(S, IDS[a:b])[:, :-1] for a, b in bat(s)])
SC = lambda h: h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
ZT = {s: torch.cat([norm(run(FULL, IDS[a:b]))[:, :-1] for a, b in bat(s)]) for s in ("fit", "val", "test", "wiki")}
class Lecture(nn.Module):
    def __init__(s, A): super().__init__(); s.A = nn.Parameter(A[:d].clone()); s.b = nn.Parameter(A[d].clone()); s.net = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)); nn.init.zeros_(s.net[2].weight); nn.init.zeros_(s.net[2].bias)
    def forward(s, h): h = h.float(); u = h / SC(h); return u @ s.A + s.b + s.net(u)
def ajuste(S):
    X = fin(S, "fit").flatten(0, 1); Z = ZT["fit"].flatten(0, 1); A = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=dev); B = torch.zeros(d + 1, d, dtype=torch.float64, device=dev)
    for x, z in zip(X.split(65536), Z.split(65536)): x = x.float(); x = torch.cat([x / SC(x), torch.ones_like(x[:, :1])], 1); A += (x.T @ x).double(); B += (x.T @ z).double()
    A = torch.linalg.solve(A + torch.diag(1e-4 * A.diagonal() + 1e-9), B).float(); torch.manual_seed(0); r = Lecture(A).to(dev); xv, zv = fin(S, "val").flatten(0, 1), ZT["val"].flatten(0, 1); best = (klz(zv, r(xv)), 0, {k: v.clone() for k, v in r.state_dict().items()}); lin = best[2]
    with torch.enable_grad():
        o = torch.optim.AdamW(r.parameters(), 1e-3, weight_decay=.3); sc = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=STEPS)
        for k in range(STEPS):
            i = torch.randint(0, len(X), (1024,), device=dev)
            with torch.autocast(dev, torch.bfloat16): p = F.log_softmax((Z[i] @ W.detach().T).float(), -1); q = F.log_softmax((r(X[i]) @ W.detach().T).float(), -1)
            l = (p.exp() * (p - q)).sum(-1).mean(); o.zero_grad(); l.backward(); o.step(); sc.step()
            if (k + 1) % max(1, STEPS // 8) == 0:
                with torch.no_grad(): v = klz(zv, r(xv))
                if v < best[0]: best = (v, k + 1, {k_: q_.clone() for k_, q_ in r.state_dict().items()})
    rl = Lecture(A).to(dev); rl.load_state_dict(lin); r.load_state_dict(best[2]); return rl.requires_grad_(False), r.requires_grad_(False), best[:2]
ACC, READ = {}, {}; bi = np.random.default_rng(1).integers(0, 10**9, (2000, 200))
def boot(x): i = bi[:, :len(x)] % len(x); return np.percentile(x[i].mean(1), [2.5, 97.5]).round(2).tolist()
for (k, B), S in PLANS.items():
    if k == "complet": continue
    rl, rm, inf = ajuste(S); READ[k, B] = rm
    for s in ("test", "wiki"):
        X, Z = fin(S, s), ZT[s]; Y = torch.cat([IDS[a:b, 1:] for a, b in bat(s)])
        for nm, r in (("brut", lambda h: norm(h.float())), ("lineaire", rl), ("mlp", rm)):
            ok, ex, kk = [], [], []
            for x, z, y in zip(X.split(4), Z.split(4), Y.split(4)): p = F.log_softmax(z @ W.T, -1); q = F.log_softmax(r(x) @ W.T, -1); ok.append((p.argmax(-1) == q.argmax(-1)).float().mean(1)); ex.append((q.argmax(-1) == y).float().mean(1)); kk.append((p.exp() * (p - q)).sum(-1).mean(1))
            ACC[k, B, s, nm] = 100 * torch.cat(ok).cpu().numpy(); v = ACC[k, B, s, nm]
            log("RES", json.dumps(dict(budget=B, methode=k, textes=s, lecture=nm, accord=round(float(v.mean()), 2), ic=boot(v), exactitude=round(100 * float(torch.cat(ex).mean()), 2), kl=round(float(torch.cat(kk).mean()), 4), arret=inf[1])))
for B in BUD:
    for s in ("test", "wiki"):
        for nm in ("brut", "mlp"):
            for a in ("plan optimise (groupes)", "plan optimise (paires)"):
                for b in ("groupes reguliers", "premieres couches", "bloc supprime", "suppression gloutonne"):
                    if (a, B, s, nm) in ACC and (b, B, s, nm) in ACC: q = ACC[a, B, s, nm] - ACC[b, B, s, nm]; log("ECART", json.dumps(dict(budget=B, textes=s, lecture=nm, a=a, b=b, ecart=round(float(q.mean()), 2), ic=boot(q))))

# --- 5. vitesse reelle et generation libre (lecture MLP pour toutes les methodes sauf le modele complet)
CF = {f"{k}|{B}": ([Etage(g) for g in S], READ.get((k, B))) for (k, B), S in PLANS.items()}
for bs in (1, NP):
    for k, v in lat(CF, bs).items(): log("LAT", json.dumps(dict(lot=bs, methode=k, ms=round(v[0], 3), min=round(v[1], 3), max=round(v[2], 3))))
G0 = None
for k, (g, r) in CF.items():
    o = generate(g, PR, r)[0]; G0 = o if G0 is None else G0; ids = torch.cat([PR, o], 1); lp = F.log_softmax(norm(run(FULL, ids))[:, PL - 1:-1] @ W.T, -1); nl = -lp.gather(2, o[..., None])[..., 0].mean(1)
    if k.startswith("plan") and r is not None:     # controle : generation avec cache = calcul sans cache
        S = PLANS[tuple(k.split("|")[:1]) + (int(k.split("|")[1]),)]; q = (r(run(S, ids)) @ W.T)[:, PL - 1:-1].argmax(-1); log("CONTROLE cache", k, round(float((q == o).float().mean()), 4))
    rp = np.mean([1 - len({tuple(t[i:i + 4]) for i in range(len(t) - 3)}) / (len(t) - 3) for t in o.tolist()])
    log("GEN", json.dumps(dict(methode=k, perplexite=round(float(nl.mean().exp()), 3), premier_choix=round(100 * float((lp.argmax(-1) == o).float().mean()), 1), identique=round(100 * float((o == G0).float().mean()), 1), repetition=round(100 * rp, 1), texte=tok.decode(o[0][:50]) if tok else "")))
if dev == "cuda": log("memoire GPU max Go", round(torch.cuda.max_memory_allocated() / 2**30, 2))
log("FIN")
