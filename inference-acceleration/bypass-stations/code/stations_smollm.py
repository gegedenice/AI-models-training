# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch","transformers","datasets","numpy","huggingface_hub"]
# ///
import os, subprocess, sys, tempfile
CODE = r'''"""Stations (assimilation de donnees) sur un modele de type Llama (MODELE) : K premieres couches, puis m couches du milieu calculees en
parallele sur des etats predits, puis un gain lineaire (ou un MLP) vers l'etat final. DRY=1 : modele aleatoire local.
DIAG=1 : seulement la previsibilite des etats, sans lecture finale ni latence."""
import os, json, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DRY = os.environ.get("DRY") == "1"; T0 = time.time(); DIAG = os.environ.get("DIAG") == "1"; MODELE = os.environ.get("MODELE", "HuggingFaceTB/SmolLM2-135M"); PLEIAS = MODELE.startswith("PleIAs/")
log = lambda *a: print(*a, f"[{time.time()-T0:.0f}s]", flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_grad_enabled(False)
LEN = 48 if DRY else 512
NF, NV, NT = (24, 8, 10) if DRY else (800, 100, 200)
STEPS = 5 if DRY else 3000
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
if DRY:
    cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=24, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    model = LlamaForCausalLM(cfg).float().eval(); tok = None
    docs = [torch.cat([torch.tensor([1]), torch.randint(2, 512, (int(rng.integers(20, LEN)),))]) for _ in range(NF + NV + NT)]; wiki = [d.clone() for d in docs[-4:]]
else:
    from datasets import load_dataset
    from huggingface_hub import HfApi
    tok = AutoTokenizer.from_pretrained(MODELE); model = AutoModelForCausalLM.from_pretrained(MODELE, dtype=torch.float32).to(dev).eval()
    ds, dossier = ("PleIAs/SYNTH", "") if PLEIAS else ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/")     # textes du type vu a l'entrainement
    files = sorted(f for f in HfApi().list_repo_files(ds, repo_type="dataset") if f.startswith(dossier) and f.endswith(".parquet")); deb = "" if PLEIAS else "<|endoftext|>"
    need, seen, docs = NF + NV + NT, set(), []
    for s in [files[int(i)] for i in np.linspace(0, len(files) - 1, 5)]:
        n = 0
        for r in load_dataset(ds, data_files=s, split="train", streaming=True):
            if PLEIAS:
                key = r["query_seed_url"] or r["query"]
                if r["language"] != "en": continue
                t = f"<|im_start|>user\n{r['query']}<|im_end|>\n<|im_start|>assistant\n<think>\n{r['synthetic_reasoning']}\n</think>\n{r['synthetic_answer']}<|im_end|>"
            else: key = r["prompt"]; t = deb + r["text"].strip()
            if key in seen: continue
            ids = tok(t, return_tensors="pt").input_ids[0][:LEN]
            if len(ids) < 128: continue
            seen.add(key); docs.append(ids); n += 1
            if n >= math.ceil(need / 5): break
    docs = [docs[i] for i in rng.permutation(len(docs))][:need]
    w = "\n".join(r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"))
    wiki = [tok(deb + c, return_tensors="pt").input_ids[0][:LEN] for c in w.split("\n = ") if len(c) > 1500][:100]
allD = docs + wiki; N = len(allD); cfg = model.config
SP = {"fit": (0, NF), "val": (NF, NF + NV), "test": (NF + NV, NF + NV + NT), "wiki": (NF + NV + NT, N)}
IDS = torch.zeros(N, LEN, dtype=torch.long); M = torch.zeros(N, LEN, dtype=torch.bool); NXT = torch.zeros(N, LEN, dtype=torch.long)
for i, d in enumerate(allD): IDS[i, :len(d)] = d; M[i, 1:len(d) - 1] = True; NXT[i, :len(d) - 1] = d[1:]
IDS, M, NXT = IDS.to(dev), M.to(dev), NXT.to(dev); DOC = torch.arange(N, device=dev)[:, None].expand(N, LEN)
if len({int(d[0]) for d in allD}) > 1: IDS[:, 0] = int(docs[0][0])      # premier token rendu constant (wikipedia chez PleIAs)
L, d, W, H_, KV = cfg.num_hidden_layers, cfg.hidden_size, model.lm_head.weight, cfg.num_attention_heads, cfg.num_key_value_heads
K = round(L / 4); MS = (round(L / 8), round(L / 4)); dh = getattr(cfg, "head_dim", None) or d // H_; eps = cfg.rms_norm_eps; norm = model.model.norm
log("ENV", MODELE, "K", K, "MS", MS, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "couches", L, "dim", d, "ffn", cfg.intermediate_size, "tetes", H_, KV, "docs", N, "tokens valides", {s: int(M[a:b].sum()) for s, (a, b) in SP.items()})

# --- un groupe de G couches executees en parallele (G=1 : couche ordinaire) ; meme code pour toutes les methodes
rope = lambda n: [t[0].to(dev) for t in model.model.rotary_emb(torch.zeros(1, 1, d, device=dev), torch.arange(n, device=dev)[None])]
COS, SIN = rope(LEN + 300)
rot = lambda x: torch.cat([-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]], -1)
class Group:
    def __init__(s, js):
        g = [model.model.layers[j] for j in js]; st = lambda f: torch.stack([f(l) for l in g]); s.G = len(js)
        s.n1, s.n2 = st(lambda l: l.input_layernorm.weight)[:, None], st(lambda l: l.post_attention_layernorm.weight)[:, None]
        t = lambda f: st(f).transpose(1, 2).contiguous()
        s.q, s.k, s.v, s.o = (t(lambda l, n=n: getattr(l.self_attn, n).weight) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        s.gt, s.up, s.dn = (t(lambda l, n=n: getattr(l.mlp, n).weight) for n in ("gate_proj", "up_proj", "down_proj")); s.cache = None
    def nrm(s, x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
    def reset(s, B, n): s.cache = [torch.zeros(s.G * B, KV, n, dh, device=dev) for _ in range(2)]
    def __call__(s, h, pos=0, attn=True):       # h : [G,B,T,d] -> sortie de chaque couche
        G, B, T, _ = h.shape; x = h.reshape(G, B * T, d)
        if attn:
            y = s.nrm(x, s.n1); sh = lambda w, n: torch.bmm(y, w).view(G * B, T, n, dh).transpose(1, 2)
            q, k, v = sh(s.q, H_), sh(s.k, KV), sh(s.v, KV); c, si = COS[pos:pos + T], SIN[pos:pos + T]
            q, k = q * c + rot(q) * si, k * c + rot(k) * si
            if s.cache is not None:
                s.cache[0][:, :, pos:pos + T] = k; s.cache[1][:, :, pos:pos + T] = v; k, v = s.cache[0][:, :, :pos + T], s.cache[1][:, :, :pos + T]
            if KV != H_: k, v = k.repeat_interleave(H_ // KV, 1), v.repeat_interleave(H_ // KV, 1)
            x = x + torch.bmm(F.scaled_dot_product_attention(q, k, v, is_causal=T > 1).transpose(1, 2).reshape(G, B * T, -1), s.o)
        y = s.nrm(x, s.n2)
        return (x + torch.bmm(F.silu(torch.bmm(y, s.gt)) * torch.bmm(y, s.up), s.dn)).view(G, B, T, d)
ONE = [Group([j]) for j in range(L)]
def states(ids, upto=L):
    h = model.model.embed_tokens(ids)[None]; o = [h[0]]
    for g in ONE[:upto]: h = g(h); o.append(h[0])
    return o
x = IDS[:2]; ref = model.model(x, output_hidden_states=True); my = states(x); a, b = ref.last_hidden_state[M[:2]], norm(my[L])[M[:2]]
log("CONTROLE reimplementation : ecart relatif", float((a - b).norm() / a.norm()), "accord top1", float(((a @ W.T).argmax(-1) == (b @ W.T).argmax(-1)).float().mean()))
assert (a - b).norm() / a.norm() < 1e-2
SC = lambda h: h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
batches = lambda a, b, n=8: [(i, min(i + n, b)) for i in range(a, b, n)]

# --- etats vrais : on garde h_K, h_24, h_32 ... ; le reste est accumule a la volee
C = torch.stack([s[0, 0] for s in my])                                  # etat (constant) du premier token a chaque couche
MID = list(range(K, L)); PRE = [] if DIAG else [K + 1] + [K + m for m in MS]
hK = torch.zeros(N, LEN, d, device=dev); HP = {p: torch.zeros(N, LEN, d, device=dev) for p in PRE}; Z = torch.zeros(N, LEN, d, device=dev)
XX = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=dev); XH = torch.zeros(len(MID), d + 1, d, dtype=torch.float64, device=dev)
one = lambda x: torch.cat([x, torch.ones_like(x[..., :1])], -1)
for a, b in batches(0, N):
    st = states(IDS[a:b]); hK[a:b] = st[K]; Z[a:b] = norm(st[L])
    for p in PRE: HP[p][a:b] = st[p]
    if b <= NF:
        m = M[a:b]; s = SC(st[K])[m]; X = one(st[K][m] / s); XX += (X.T @ X).double()
        for i, j in enumerate(MID): XH[i] += (X.T @ (st[j][m] / s)).double()
def solve(A, B, lam=1e-4): return torch.linalg.solve(A + torch.diag(lam * A.diagonal() + 1e-9), B)
P = solve(XX, XH.permute(1, 0, 2).reshape(d + 1, -1)).view(d + 1, len(MID), d).permute(1, 0, 2).float().contiguous(); log("etats vrais et previsions : ok")
def predict(maps, h, js):        # h : [B,T,d] -> [G,B,T,d], premier token = constante exacte
    s = SC(h); y = torch.einsum("btf,gfd->gbtd", one(h / s), maps) * s
    y[:, :, 0] = C[js][:, None]; return y

MU = (XH[:, d] / XX[d, d]).float(); mz = Z[:NF][M[:NF]].mean(0); res, tot = torch.zeros(len(MID), device=dev), torch.zeros(len(MID), device=dev)
for a, b in batches(*SP["val"]):
    st = states(IDS[a:b]); m = M[a:b]; s = SC(hK[a:b])[m]; x = one(hK[a:b][m] / s)
    for i, j in enumerate(MID): v = st[j][m] / s; res[i] += ((x @ P[i] - v) ** 2).sum(); tot[i] += ((v - MU[i]) ** 2).sum()
log("PREVISIBILITE", json.dumps(dict(modele=MODELE, couches=L, K=K, r2={j: round(float(1 - res[i] / tot[i]), 4) for i, j in enumerate(MID)})))
va, vb = SP["val"]; VZ = float(((Z[va:vb][M[va:vb]] - mz) ** 2).mean()); B = 0; A = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=dev)
for a, b in batches(0, NF): m = M[a:b]; x = one(hK[a:b] / SC(hK[a:b]))[m]; A += (x.T @ x).double(); B = B + (x.T @ Z[a:b][m]).double()
A = solve(A, B).float(); e0 = float(((one(hK[va:vb] / SC(hK[va:vb]))[M[va:vb]] @ A - Z[va:vb][M[va:vb]]) ** 2).mean()); log("R2 etat final sans station", MODELE, round(1 - e0 / VZ, 4), "variance", round(VZ, 4))
if DIAG and len(MID) * d > 14000: log("FIN"); raise SystemExit

# --- choix glouton des stations a partir de la matrice de Gram de toutes les couches candidates
GA = Group(MID); D = (d + 1) + len(MID) * d; GR = {s: torch.zeros(D + d, D + d, dtype=torch.float64, device=dev) for s in ("fit", "val")}
for s in GR:
    for a, b in batches(*SP[s], n=4):
        h = hK[a:b]; y = predict(P, h, MID); u = (GA(y) - y) / SC(h); m = M[a:b]
        X = torch.cat([one(h / SC(h))[m], u[:, m].permute(1, 0, 2).reshape(int(m.sum()), -1), Z[a:b][m]], -1); GR[s] += (X.T @ X).double()
del GA; log("Gram ok", D)
ix = lambda S: torch.cat([torch.arange(d + 1)] + [torch.arange(d) + d + 1 + (j - K) * d for j in S]).to(dev); iz = torch.arange(D, D + d, device=dev)
def err(S):
    i = ix(S); B = solve(GR["fit"][i][:, i], GR["fit"][i][:, iz]); V = GR["val"]
    return float((V[iz, iz].sum() - 2 * (B * V[i][:, iz]).sum() + (B * (V[i][:, i] @ B)).sum()) / int(M[SP["val"][0]:SP["val"][1]].sum()) / d)
S = []; log("erreur val sans station", round(err([]), 4))
for _ in range(max(MS)):
    e = {j: err(S + [j]) for j in MID if j not in S}; S.append(min(e, key=e.get)); log("station", S[-1], "erreur val", round(min(e.values()), 4), "R2", round(1 - min(e.values()) / VZ, 4))
e = err(MID); log("toutes en parallele, erreur val", round(e, 4), "R2", round(1 - e / VZ, 4)); GREEDY = {m: sorted(S[:m]) for m in MS}; del GR
if DIAG: log("FIN"); raise SystemExit
if dev == "cuda": torch.cuda.empty_cache()

# --- methodes : chacune renvoie des caracteristiques [N,LEN,f] et de quoi generer
class Read:                      # lecture finale : lineaire, plus MLP si hid
    def __init__(s, X, hid, XV):     # X : caracteristiques des tokens valides du split fit
        T = Zf; n = len(X); s.mu = sum(x.float().sum(0) for x in X.split(32768)) / n; s.sd = torch.sqrt(sum(((x.float() - s.mu) ** 2).sum(0) for x in X.split(32768)) / n) + 1e-6
        A = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64, device=dev); B = torch.zeros(X.shape[1], d, dtype=torch.float64, device=dev); tb = T.mean(0)
        for x, t in zip(X.split(32768), T.split(32768)): u = (x.float() - s.mu) / s.sd; A += (u.T @ u).double(); B += (u.T @ (t - tb)).double()
        A0 = solve(A, B, 1e-3).float(); b0 = T.mean(0); Wd = W.detach(); best = None
        kls = {}
        for wd in (0.3, 1.0):       # reglage et arret choisis sur la KL de validation, de la meme facon pour toutes les methodes
            s.A, s.b, s.net = A0.clone(), b0.clone(), None
            with torch.enable_grad():
                s.A.requires_grad_(); s.b.requires_grad_(); ps = [s.A]
                if hid:
                    s.net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.SiLU(), nn.Linear(hid, d)).to(dev); nn.init.zeros_(s.net[2].weight); nn.init.zeros_(s.net[2].bias); ps += list(s.net.parameters())
                o = torch.optim.AdamW([dict(params=ps, weight_decay=wd), dict(params=[s.b], weight_decay=0.)], 1e-3); sc = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=STEPS)
                for k in range(STEPS):
                    i = torch.randint(0, n, (1024,), device=dev); x, z = X[i].float(), T[i]
                    with torch.autocast(dev, torch.bfloat16): p = F.log_softmax(z @ Wd.T, -1); q = F.log_softmax(s(x) @ Wd.T, -1)
                    l = (p.exp() * (p - q)).sum(-1).mean(); o.zero_grad(); l.backward(); o.step(); sc.step()
                    if (k + 1) % max(1, STEPS // 10) == 0:
                        with torch.no_grad():
                            v = 0.
                            for x, z in zip(XV.split(2048), ZV.split(2048)): p = F.log_softmax(z @ Wd.T, -1); v += float((p.exp() * (p - F.log_softmax(s(x.float()) @ Wd.T, -1))).sum())
                            v /= len(XV); kls[wd] = min(v, kls.get(wd, 9e9))
                            if best is None or v < best[0]: best = (v, wd, k + 1, [q.detach().clone() for q in ps + [s.b]])
        with torch.no_grad():
            for q, w in zip(ps + [s.b], best[3]): q.copy_(w)
        s.A, s.b = s.A.detach(), s.b.detach(); s.info = dict(kl_val=round(best[0], 4), wd=best[1], pas=best[2], kl_par_wd=[round(v, 4) for v in kls.values()])
        if s.net: s.net.requires_grad_(False)
    def __call__(s, x): u = (x - s.mu) / s.sd; y = u @ s.A + s.b; return y + s.net(u) if s.net else y
HID = 4 * d; OFF = [0] + M.sum(1).cumsum(0).tolist(); Zf = Z[:NF][M[:NF]]; va, vb = SP["val"]; ZV = Z[va:vb][M[va:vb]]; sl = lambda X, a, b: X[OFF[a]:OFF[b]]   # X : tokens valides seulement, ranges par document
assert OFF[NF] == len(Zf); EV = {}; READ = {}; RES = []
def evaluate(name, X, budget, depth):
    assert len(X) == OFF[-1]; Xf = sl(X, 0, NF)
    for hid in (0, HID):
        r = Read(Xf, hid, sl(X, va, vb)); READ[name, hid] = r
        for s in ("test", "wiki"):
            a, b = SP[s]; n = b - a; m = M[a:b]; x, z, y, dc = sl(X, a, b), Z[a:b][m], NXT[a:b][m], DOC[a:b][m] - a; q4 = []
            for i in range(0, len(x), 2048):
                p = F.log_softmax(z[i:i+2048] @ W.T, -1); q = F.log_softmax(r(x[i:i+2048].float()) @ W.T, -1); t = y[i:i+2048]
                q4.append(torch.stack([(p.exp() * (p - q)).sum(-1), (p.argmax(-1) == q.argmax(-1)).float() * 100, F.nll_loss(q, t, reduction="none"), F.nll_loss(p, t, reduction="none")], 1))
            q4 = torch.cat(q4).double(); S4 = torch.zeros(n, 4, dtype=torch.float64, device=dev).index_add_(0, dc, q4).cpu().numpy(); c = torch.bincount(dc, minlength=n).cpu().numpy()
            EV[name, hid, s] = (S4, c); bi = np.random.default_rng(1).integers(0, n, (1000, n)); ci = np.percentile(S4[bi, 1].sum(1) / c[bi].sum(1), [2.5, 97.5]); mu = S4.sum(0) / c.sum()
            RES.append(dict(methode=name, lecture="mlp" if hid else "lineaire", textes=s, couches=budget, etapes=depth, top1=round(mu[1], 2), bas=round(ci[0], 2), haut=round(ci[1], 2), kl=round(mu[0], 4), ce=round(mu[2], 4), ce_complet=round(mu[3], 4), **r.info))
            log("RES", json.dumps(RES[-1]))
def cat(h, us):                  # [h/s, u_j/s] en demi-precision
    s = SC(h); return torch.cat([h / s] + [u / s for u in us], -1).half()
def over(f, *t):                 # sortie preallouee, pour ne pas doubler la memoire
    o = None
    for a, b in batches(0, N):
        y = f(*[x[a:b] for x in t]); o = torch.empty(N, *y.shape[1:], dtype=y.dtype, device=dev) if o is None else o; o[a:b] = y
    return o
def valid(f, *t):                # idem, mais seulement les tokens valides [n_valides,f]
    o = None
    for a, b in batches(0, N):
        y = f(*[x[a:b] for x in t])[M[a:b]]; o = torch.empty(OFF[-1], y.shape[-1], dtype=y.dtype, device=dev) if o is None else o; o[OFF[a]:OFF[b]] = y
    return o
def ridge(X, Y):                 # carte affine normalisee [d+1,d], ajustee sur fit
    A = torch.zeros(X.shape[-1] + 1, X.shape[-1] + 1, dtype=torch.float64, device=dev); B = 0
    for a, b in batches(0, NF, 32):
        m = M[a:b]; s = SC(X[a:b][..., :d]); x = one(X[a:b] / s)[m]; A += (x.T @ x).double(); B = B + (x.T @ (Y[a:b] / s)[m]).double()
    return solve(A, B).float()
unit = lambda h: (h / SC(h)).half()
evaluate(f"prefixe_{K}", valid(unit, hK), K, K)
for p in PRE: evaluate(f"prefixe_{p}", valid(unit, HP[p]), p, p)
del HP
CHAIN = {}
def pair(a, b, s="test"):
    for hid in (0, HID):
        (A, c), (B, _) = EV[a, hid, s], EV[b, hid, s]; n = len(c); bi = np.random.default_rng(2).integers(0, n, (2000, n)); q = A[:, 1] - B[:, 1]
        log("ECART", a, "-", b, s, "mlp" if hid else "lineaire", round(q.sum() / c.sum(), 2), np.percentile(q[bi].sum(1) / c[bi].sum(1), [2.5, 97.5]).round(2).tolist())
def ecarts(m):
    for s in ("test", "wiki"):
        for o in (f"elagage_repare_{m}", f"prefixe_{K+m}", f"stations_successives_{m}") + ((f"stations_sans_contexte_{m}", f"prefixe_{K+1}") if m == MS[0] else ()): pair(f"stations_{m}", o, s)
        if m == MS[0]: pair(f"stations_2_passes_{m}", f"stations_{m}", s); pair(f"stations_2_passes_{m}", f"elagage_repare_{m}", s)
        else: pair(f"stations_2_passes_{MS[0]}", f"elagage_repare_{m}", s)
# --- latence : meme code, cache KV, decodage glouton token par token
def make(kind, m):
    if kind == "complet": gs = [Group([j]) for j in range(L)]; return gs, lambda h, pos: norm(seq(gs, h, pos))
    if kind == "prefixe": gs = [Group([j]) for j in range(K + m)]; r = READ[f"prefixe_{K+m}", HID]; return gs, lambda h, pos: r((lambda x: x / SC(x))(seq(gs, h, pos)))
    pre = [Group([j]) for j in range(K)]
    if kind == "elagage":
        S, maps = CHAIN[m]; gs = [Group([j]) for j in S]; r = READ[f"elagage_repare_{m}", HID]; cs = [C[j] for j in S]
        def f(h, pos):
            x = seq(pre, h, pos)
            for g, R, c in zip(gs, maps, cs):
                s = SC(x); y = (x / s) @ R[:d] + R[d]; y = y * s
                if pos == 0: y[:, 0] = c
                x = g(y[None], pos)[0]
            return r(x / SC(x))
        return pre + gs, f
    S = GREEDY[m]; g = Group(S); Pm = P[[j - K for j in S]]; A, c0 = Pm[:, :d].contiguous(), Pm[:, d:].contiguous(); r = READ[f"stations_{m}", HID]; cc = C[S][:, None]
    def f(h, pos):
        x = seq(pre, h, pos); s = SC(x); n = x / s; B, T, _ = x.shape; y = ((n.reshape(1, B * T, d) @ A + c0).view(m, B, T, d)) * s
        if pos == 0: y[:, :, 0] = cc
        u = (g(y, pos) - y) / s; return r(torch.cat([n, u.permute(1, 2, 0, 3).reshape(B, T, m * d)], -1))
    return pre + [g], f
def seq(gs, h, pos):
    h = h[None]
    for g in gs: h = g(h, pos)
    return h[0]
E_ = model.model.embed_tokens; sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
PL, NG = (10, 8) if DRY else (128, 128); LAT = []
def generate(gs, f, x):
    for g in gs: g.reset(x.shape[0], PL + NG)
    t = (f(E_(x), 0)[:, -1] @ W.T).argmax(-1); out = [t]; sync(); t0 = time.perf_counter()
    for i in range(NG - 1): t = (f(E_(t)[:, None], PL + i)[:, -1] @ W.T).argmax(-1); out.append(t)
    sync(); return torch.stack(out, 1), (time.perf_counter() - t0) / (NG - 1) * 1e3
pr = IDS[SP["test"][0]:SP["test"][1]]; pr = pr[M[SP["test"][0]:SP["test"][1]].sum(1) >= PL][:16, :PL]; G0 = {}
def latence(m1):
    for bs in (1, 16):
        for kind, m in [("complet", 0)] + ([("prefixe", 0), ("prefixe", 1)] if m1 == MS[0] else []) + [(k, m) for m in (m1,) for k in ("prefixe", "elagage", "stations")]:
            gs, f = make(kind, m); T = []; x = pr[:bs]
            for i in range(2 if DRY else 8): o, t = generate(gs, f, x); T.append(t)
            if kind == "complet": G0[bs] = o
            LAT.append(dict(methode=kind, m=m, lot=bs, ms_par_token=round(float(np.median(T[1:])), 3), min=round(min(T[1:]), 3), max=round(max(T[1:]), 3), identique=round(float((o == G0[bs]).float().mean()), 3)))
            log("LAT", json.dumps(LAT[-1]))
            if tok and bs == 1: log("GEN", kind, m, repr(tok.decode(o[0][:70])))
def true_states(js):
    o = {j: (torch.zeros(N, LEN, d, dtype=torch.half), torch.zeros(N, LEN, 1)) for j in js}      # memoire centrale, demi-precision normalisee
    for a, b in batches(0, N, 32):
        st = states(IDS[a:b], max(js))
        for j in js: q = SC(st[j]); o[j][0][a:b] = (st[j] / q).half().cpu(); o[j][1][a:b] = q.cpu()
    return o
up = lambda t: t[0].to(dev).float() * t[1].to(dev)
def chain(S):                    # elagage repare : une matrice par coupe, ajustee sur les etats reellement obtenus
    H = true_states(S); x, maps = hK, []
    for j in S:
        Y = up(H.pop(j)); R = ridge(x, Y); maps.append(R); f = lambda h: predict(R[None], h, [j])[0]
        y = over(f, x); x = over(lambda h: ONE[j](h[None])[0], y)
    return x, maps
for m in MS:
    cand = {"glouton": GREEDY[m], "regulier": sorted({int(round(v)) for v in np.linspace(K, L - 1, m + 2)[1:-1]}), "fin": list(range(L - m, L))}; best = None
    for nm, S in cand.items():
        x, maps = chain(S); R = ridge(x, Z * SC(x)); a, b = SP["val"]
        e = float((((one(x[a:b] / SC(x[a:b])) @ R) - Z[a:b])[M[a:b]] ** 2).mean()); log("elagage repare", m, nm, S, "erreur val", round(e, 4))
        if best is None or e < best[0]: best = (e, nm, S, x, maps)
    e, nm, S, x, maps = best; CHAIN[m] = (S, maps); log("placement retenu", nm)
    evaluate(f"elagage_repare_{m}", valid(unit, x), K + m, K + m)
    del x, best
    def succ(h):
        x, us = h, []
        for j, R in zip(S, maps): y = predict(R[None], x, [j])[0]; x = ONE[j](y[None])[0]; us.append(x - y)
        return cat(h, us)
    evaluate(f"stations_successives_{m}", valid(succ, hK), K + m, K + m)
    S = GREEDY[m]; g = Group(S); Pm = P[[j - K for j in S]]
    def stat(h, attn=True): y = predict(Pm, h, S); return cat(h, list(g(y, attn=attn) - y))
    evaluate(f"stations_{m}", valid(stat, hK), K + m, K + 1)
    if m == MS[0]:
        evaluate(f"stations_sans_contexte_{m}", valid(lambda h: stat(h, False), hK), K + m, K + 1)
        H = true_states(S); s = SC(hK); D1 = d * (m + 1) + 1; A = torch.zeros(D1, D1, dtype=torch.float64, device=dev); B = torch.zeros(m, D1, d, dtype=torch.float64, device=dev)
        for a, b in batches(0, NF, 16):
            q = M[a:b]; xx = one(stat(hK[a:b]).float())[q]; A += (xx.T @ xx).double()
            for i, j in enumerate(S): B[i] += (xx.T @ (up((H[j][0][a:b], H[j][1][a:b])) / s[a:b])[q]).double()
        Q = solve(A, B.permute(1, 0, 2).reshape(D1, -1)).view(-1, m, d).permute(1, 0, 2).float()
        def two(h): X1 = stat(h); y = torch.einsum("btf,gfd->gbtd", one(X1.float()), Q) * SC(h); y[:, :, 0] = C[S][:, None]; return torch.cat([X1] + [((v) / SC(h)).half() for v in g(y) - y], -1)
        evaluate(f"stations_2_passes_{m}", valid(two, hK), K + 2 * m, K + 2); del H
    if dev == "cuda": log("memoire GPU max Go", round(torch.cuda.max_memory_allocated() / 2**30, 2)); torch.cuda.empty_cache()
    ecarts(m); latence(m)
log("FIN")
'''
f = os.path.join(tempfile.mkdtemp(), "s.py"); open(f, "w").write(CODE)
for e in (dict(MODELE="HuggingFaceTB/SmolLM2-135M"),):     # Monad et Baguettotron (DIAG="1") : deja mesures par un premier job
    print("CODE RETOUR", e["MODELE"], subprocess.run([sys.executable, f], env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1", **e}).returncode, flush=True)
