# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch","transformers","datasets","numpy","huggingface_hub"]
# ///
import os, subprocess, sys, tempfile
CODE = r'''"""Deux horloges sur un modele de type Llama. Les K premieres et les c dernieres couches tournent a chaque token. Les couches du milieu ne tournent
qu'un token sur r, en un seul lot qui rattrape aussi les tokens sautes, donc leur memoire d'attention redevient exacte. Entre deux rattrapages, un petit
raccourci entraine remplace le milieu. Le meme cycle sert au mode avec verification (decodage speculatif), pour comparer a cout egal."""
import os, json, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DRY = os.environ.get("DRY") == "1"; T0 = time.time(); MODELE = os.environ["MODELE"]; PLEIAS = MODELE.startswith("PleIAs/")
log = lambda *a: print(*a, f"[{time.time()-T0:.0f}s]", flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0)
LEN = 64 if DRY else 512; NF, NV, NT, NW = (16, 4, 6, 4) if DRY else (1600, 60, 200, 100); STEPS = 6 if DRY else 2500; BS = 2 if DRY else 8; NTOK = 64 if DRY else 1024
RS = (2, 4, 8); PL, NG, NP = (16, 16, 2) if DRY else (128, 160, 16)
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
if DRY:
    cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=16, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    model = LlamaForCausalLM(cfg).float().eval(); tok = None; docs = [torch.randint(2, 512, (LEN,)) for _ in range(NF + NV + NT)]; wiki = [torch.randint(2, 512, (LEN,)) for _ in range(NW)]
else:
    from datasets import load_dataset
    from huggingface_hub import HfApi
    tok = AutoTokenizer.from_pretrained(MODELE); model = AutoModelForCausalLM.from_pretrained(MODELE, dtype=torch.float32).to(dev).eval()
    ds, dossier = ("PleIAs/SYNTH", "") if PLEIAS else ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/")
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
            if len(ids) < LEN: continue                       # documents d'au moins LEN tokens : pas de remplissage
            seen.add(key); docs.append(ids); n += 1
            if n >= math.ceil(need / 5): break
    docs = [docs[i] for i in rng.permutation(len(docs))][:need]
    w = "\n".join(r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")); w = tok(w, return_tensors="pt").input_ids[0]
    wiki = [torch.cat([docs[0][:1], w[i * (LEN - 1):(i + 1) * (LEN - 1)]]) for i in range(NW)]
IDS = torch.stack(docs + wiki).to(dev); assert len(IDS) == NF + NV + NT + NW
SP = {"fit": (0, NF), "val": (NF, NF + NV), "test": (NF + NV, NF + NV + NT), "wiki": (NF + NV + NT, NF + NV + NT + NW)}
cfg = model.config; model.requires_grad_(False)
L, d, W, H_, KV = cfg.num_hidden_layers, cfg.hidden_size, model.lm_head.weight, cfg.num_attention_heads, cfg.num_key_value_heads
K, Cc = round(L / 4), round(L / 8); B0 = L - Cc; dh = getattr(cfg, "head_dim", None) or d // H_; eps = cfg.rms_norm_eps; norm = model.model.norm; E_ = model.model.embed_tokens
log("ENV", MODELE, "couches", L, "dim", d, "debut", K, "milieu", B0 - K, "fin", Cc, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
COS, SIN = [t[0].to(dev) for t in model.model.rotary_emb(torch.zeros(1, 1, d, device=dev), torch.arange(LEN + 600, device=dev)[None])]
rot = lambda x: torch.cat([-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]], -1)
class Couche:
    def __init__(s, l): s.l = l; s.kv = None
    def qkv(s, h, p):
        B, T, _ = h.shape; a = s.l.self_attn; y = s.l.input_layernorm(h); f = lambda m, n: m(y).view(B, T, n, dh).transpose(1, 2)
        q, k, v = f(a.q_proj, H_), f(a.k_proj, KV), f(a.v_proj, KV); c, si = COS[p], SIN[p]; return q * c + rot(q) * si, k * c + rot(k) * si, v
    def fin(s, h, q, k, v, **kw):
        if KV != H_: k, v = k.repeat_interleave(H_ // KV, 1), v.repeat_interleave(H_ // KV, 1)
        B, T, _ = h.shape; h = h + s.l.self_attn.o_proj(F.scaled_dot_product_attention(q, k, v, **kw).transpose(1, 2).reshape(B, T, -1))
        return h + s.l.mlp(s.l.post_attention_layernorm(h))
    def full(s, h): return s.fin(h, *s.qkv(h, slice(0, h.shape[1])), is_causal=True)
    def deux(s, h, E, t0):           # h : etats approches ; E : etats exacts de la meme couche, visibles jusqu'au dernier rattrapage t0
        n = h.shape[1]; p = torch.arange(n, device=dev); q, k, v = s.qkv(h, slice(0, n)); _, ke, ve = s.qkv(E, slice(0, n))
        mask = torch.cat([p[None] <= t0[:, None], (p[None] > t0[:, None]) & (p[None] <= p[:, None])], 1); return s.fin(h, q, torch.cat([ke, k], 2), torch.cat([ve, v], 2), attn_mask=mask)
    def reset(s, n): s.kv = [torch.zeros(1, KV, n, dh, device=dev) for _ in range(2)]
    def inc(s, h, pos):              # generation : T tokens a partir de pos, memoire ecrite (ou reecrite) a ces positions
        T = h.shape[1]; q, k, v = s.qkv(h, slice(pos, pos + T)); s.kv[0][:, :, pos:pos + T] = k; s.kv[1][:, :, pos:pos + T] = v; e = pos + T
        m = None if T == 1 else (torch.arange(e, device=dev)[None] <= torch.arange(pos, e, device=dev)[:, None]); return s.fin(h, q, s.kv[0][:, :, :e], s.kv[1][:, :, :e], attn_mask=m)
CO = [Couche(l) for l in model.model.layers]
@torch.no_grad()
def states(ids):
    h = E_(ids); o = [h]
    for c in CO: h = c.full(h); o.append(h)
    return o
with torch.no_grad():
    ref = model.model(IDS[:2]).last_hidden_state; my = norm(states(IDS[:2])[-1]); e = float((ref - my).norm() / ref.norm()); log("CONTROLE reimplementation, ecart relatif", e); assert e < 1e-2
SC = lambda h: h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
class Raccourci(nn.Module):
    """sortie : lecture directe apres K+c couches (memes couches successives que les autres). saut : h_K vers l'entree des c dernieres couches.
    lent : idem, plus h_K et l'etat exact du milieu au dernier rattrapage. temoin : lent sans l'etat du milieu."""
    def __init__(s, kind):
        super().__init__(); s.kind = kind; s.nf = {"sortie": 1, "saut": 1, "temoin": 2, "lent": 3}[kind]; f = s.nf * d
        s.lag = nn.Embedding(8, f); s.lin = nn.Linear(f, d); s.net = nn.Sequential(nn.Linear(f, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)); s.g = nn.Parameter(torch.zeros(1))
        for p in (s.lag.weight, s.lin.weight, s.lin.bias, s.net[2].weight, s.net[2].bias): nn.init.zeros_(p)
    def forward(s, h, lag, ha0=None, hb0=None):
        q = SC(h); u = [h / q] + ([ha0 / SC(ha0)] if s.nf > 1 else []) + ([hb0 / SC(hb0)] if s.nf > 2 else []); u = torch.cat(u, -1) + s.lag(lag); return h * torch.exp(s.g) + q * (s.lin(u) + s.net(u))
def rapide(r_, st, t0):              # etats finaux approches de tous les tokens, en supposant que chacun est du cote rapide de l'horloge
    n = st[0].shape[1]; lag = torch.arange(n, device=dev) - t0
    if r_.kind == "sortie": return norm(r_(st[K + Cc], lag))
    h = r_(st[K], lag, st[K][:, t0], st[B0][:, t0])
    for j in range(B0, L): h = CO[j].deux(h, st[j], t0)
    return norm(h)
clock = lambda n, r, ph=0: (torch.arange(n, device=dev) - (torch.arange(n, device=dev) + ph) % r).clamp(min=0)
def kl(zp, zq): p, q = F.log_softmax((zp @ W.T).float(), -1), F.log_softmax((zq @ W.T).float(), -1); return (p.exp() * (p - q)).sum(-1), p.argmax(-1) == q.argmax(-1)
@torch.no_grad()
def mesure(r_, s, r):
    a, b = SP[s]; ok, k_ = [], []
    for i in range(a, b, 4):
        st = states(IDS[i:min(i + 4, b)]); t0 = clock(LEN, r); z, q = norm(st[L]), rapide(r_, st, t0); x, y = kl(z.flatten(0, 1), q.flatten(0, 1)); k_.append(x.view(z.shape[:2])); ok.append(y.view(z.shape[:2]))
    ok, k_ = torch.cat(ok).float(), torch.cat(k_); lag = torch.arange(LEN, device=dev) % r; sel = (lag > 0) & (torch.arange(LEN, device=dev) >= 32 % LEN // 2); D = 100 * ok[:, sel].mean(1).cpu().numpy()
    bi = np.random.default_rng(1).integers(0, len(D), (2000, len(D))); n = LEN // r; run = ok[:, :n * r].view(len(ok), n, r)[:, :, 1:].cumprod(-1).sum(-1).mean()
    return D, dict(accord=round(float(D.mean()), 2), ic=np.percentile(D[bi].mean(1), [2.5, 97.5]).round(2).tolist(), kl=round(float(k_[:, sel].mean()), 4), par_retard=[round(100 * float(ok[:, sel & (lag == j)].mean()), 1) for j in range(1, r)], suite=round(float(run), 3), accord_total=round((100 + (r - 1) * float(D.mean())) / r, 2))
RAC, DD = {}, {}
for kind in ("sortie", "saut", "temoin", "lent"):
    torch.manual_seed(0); r_ = Raccourci(kind).to(dev); o = torch.optim.AdamW([dict(params=[p for n, p in r_.named_parameters() if n in ("lin.weight", "net.0.weight", "net.2.weight")], weight_decay=0.3), dict(params=[p for n, p in r_.named_parameters() if n not in ("lin.weight", "net.0.weight", "net.2.weight")], weight_decay=0.)], 1e-3)
    sc = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=STEPS); best = (9e9, None); perm = torch.cat([torch.randperm(NF) for _ in range(STEPS * BS // NF + 1)])
    for k in range(STEPS):
        r = int(torch.randint(2, 9, (1,))); t0 = clock(LEN, r, int(torch.randint(0, r, (1,)))); cand = (torch.arange(LEN, device=dev) > t0).nonzero()[:, 0]
        with torch.autocast(dev, torch.bfloat16):
            st = states(IDS[perm[k * BS:(k + 1) * BS].to(dev)]); q = rapide(r_, st, t0); i, j = torch.randint(0, BS, (NTOK,), device=dev), cand[torch.randint(0, len(cand), (NTOK,), device=dev)]; l = kl(norm(st[L])[i, j], q[i, j])[0].mean()
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(r_.parameters(), 1.); o.step(); sc.step()
        if (k + 1) % max(1, STEPS // 5) == 0:
            v = mesure(r_, "val", 4)[1]["kl"]; log("entrainement", kind, k + 1, "kl val", v)
            if v < best[0]: best = (v, {n: p.detach().clone() for n, p in r_.state_dict().items()})
    r_.load_state_dict(best[1]); r_.requires_grad_(False); RAC[kind] = r_
    for s in ("test", "wiki"):
        for r in RS: DD[kind, s, r], e = mesure(r_, s, r); log("RES", json.dumps(dict(modele=MODELE, raccourci=kind, textes=s, r=r, **e)))
for s in ("test", "wiki"):
    for r in RS:
        for a, b in (("lent", "sortie"), ("saut", "sortie"), ("lent", "temoin"), ("lent", "saut")):
            q = DD[a, s, r] - DD[b, s, r]; bi = np.random.default_rng(2).integers(0, len(q), (2000, len(q))); log("ECART", a, "-", b, s, "r", r, round(float(q.mean()), 2), np.percentile(q[bi].mean(1), [2.5, 97.5]).round(2).tolist())

# --- generation reelle, cache KV, un texte a la fois ; tol : None = tout accepter (deux horloges), 1 = verification exacte, 0.3 = accepte si p >= 0.3 p_max
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
def passe(h, pos, js):
    for j in js: h = CO[j].inc(h, pos)
    return h
@torch.no_grad()
def genere(x, kind=None, r=1, tol=None):
    for c in CO: c.reset(PL + NG + 16)
    h = passe(E_(x[None]), 0, range(K)); hb = passe(h, 0, range(K, B0)); z = norm(passe(hb, 0, range(B0, L)))[:, -1]; t = int((z @ W.T).argmax()); out = [t]; ha0, hb0 = h[:, -1:], hb[:, -1:]; pos = PL; acc, cyc = 0, 0; sync(); a = time.perf_counter()
    if kind is None:
        while len(out) < NG: t = int((norm(passe(E_(torch.tensor([[t]], device=dev)), pos, range(L)))[:, -1] @ W.T).argmax()); out.append(t); pos += 1
        sync(); return out[:NG], (time.perf_counter() - a) / (NG - 1) * 1e3, 0.
    R = RAC[kind]; fin = range(B0, L)
    while len(out) < NG:
        T, HA = [torch.tensor([[t]], device=dev)], []
        for j in range(1, r):                        # r-1 tokens rapides
            h = passe(E_(T[-1]), pos + j - 1, range(K)); HA.append(h); lag = torch.tensor([j], device=dev)
            if kind == "sortie": y = R(passe(h, pos + j - 1, range(K, K + Cc)), lag)
            else: y = passe(R(h, lag, ha0, hb0), pos + j - 1, fin)
            T.append((norm(y)[:, -1:] @ W.T).argmax(-1))
        HA.append(passe(E_(T[-1]), pos + r - 1, range(K))); h = torch.cat(HA, 1); hb = passe(h, pos, range(K, B0)); g = norm(passe(hb, pos, fin)) @ W.T      # rattrapage en un lot
        cyc += 1; new = torch.cat(T[1:], 1)[0] if r > 1 else torch.zeros(0, dtype=torch.long, device=dev); n = r - 1
        if tol is not None:
            if tol >= 1: ok = g[0, :-1].argmax(-1) == new
            else: p = g[0, :-1].float().softmax(-1); ok = p.gather(1, new[:, None])[:, 0] >= tol * p.max(-1).values
            n = int(ok.long().cumprod(0).sum())
        nt = torch.cat([new[:n], g[0, n].argmax()[None]]).tolist(); out += nt; t = nt[-1]; acc += n; ha0, hb0 = h[:, n:n + 1], hb[:, n:n + 1]; pos += n + 1
    sync(); return out[:NG], (time.perf_counter() - a) / (len(out) - 1) * 1e3, acc / cyc
PR = IDS[SP["test"][0]:SP["test"][0] + NP, :PL]; REF = None
@torch.no_grad()
def juge(x, o):                      # le modele complet relit le texte produit : part de ses premiers choix, perplexite, repetition de 4-grammes
    ids = torch.cat([x, torch.tensor(o, device=dev)])[None]; lp = F.log_softmax((norm(states(ids)[-1])[0, PL - 1:-1] @ W.T).float(), -1); y = ids[0, PL:]; g4 = [tuple(o[i:i + 4]) for i in range(len(o) - 3)]
    return [100 * float((lp.argmax(-1) == y).float().mean()), float(-lp.gather(1, y[:, None]).mean()), 100 * (1 - len(set(g4)) / len(g4))]
genere(PR[0]); genere(PR[0], "lent", 4)
for kind, r, tol in [(None, 1, None)] + [(k, r, t) for r in RS for k in ("sortie", "lent") for t in (None, 0.3, 1)]:
    ms, ac, J, idt, ex = [], [], [], [], None
    for i in range(NP):
        o, t, a = genere(PR[i], kind, r, tol); ms.append(t); ac.append(a); J.append(juge(PR[i], o)); ex = ex or o
        if kind is None: REF = (REF or []) + [o]
        idt.append(100 * np.mean(np.array(o) == np.array(REF[i])))
    J = np.array(J); log("GENERATION", json.dumps(dict(modele=MODELE, raccourci=kind or "complet", r=r, mode="complet" if kind is None else {None: "accepte tout", 0.3: "tolerant", 1: "verifie"}[tol], ms_par_token=round(float(np.median(ms)), 3), ms_min=round(min(ms), 3), ms_max=round(max(ms), 3), acceptes_par_cycle=round(float(np.mean(ac)), 2), premier_choix=round(float(J[:, 0].mean()), 2), perplexite=round(float(np.exp(J[:, 1].mean())), 3), repetition=round(float(J[:, 2].mean()), 2), identique=round(float(np.mean(idt)), 2))))
    if tok and tol is None: log("TEXTE", kind, r, repr(tok.decode(ex[:80])))
if dev == "cuda": log("memoire GPU max Go", round(torch.cuda.max_memory_allocated() / 2**30, 2))
log("FIN")
'''
f = os.path.join(tempfile.mkdtemp(), "h.py"); open(f, "w").write(CODE)
for M in ("HuggingFaceTB/SmolLM2-135M", "PleIAs/Monad"):
    print("CODE RETOUR", M, subprocess.run([sys.executable, f], env={**os.environ, "MODELE": M, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"}).returncode, flush=True)
    if os.environ.get("DRY"): break
