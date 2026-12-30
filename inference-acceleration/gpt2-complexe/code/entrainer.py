"""Modèle et boucle repris du notebook 01-gpt2-lecarnet (profil cpu), avec option poids complexes.
Usage : python entrainer.py NOM complexe|reel N_EMBD N_LAYER N_HEAD STEPS SEED DATA OUT"""
import sys, os, math, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from complex_linear import ComplexLinear
nom, kind, n_embd, n_layer, n_head, max_steps, seed, data_dir, out = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:8]), sys.argv[8], sys.argv[9]
torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
block_size, batch_size, vocab_size = 128, 32, 8192
lr_max, warmup, eval_interval, eval_iters = 1e-3, 100, 100, 20
Lin = ComplexLinear if kind == "complexe" else nn.Linear

class Attn(nn.Module):
    def __init__(s):
        super().__init__(); s.c_attn = Lin(n_embd, 3 * n_embd); s.c_proj = Lin(n_embd, n_embd)
    def forward(s, x):
        B, T, C = x.size(); q, k, v = s.c_attn(x).split(n_embd, 2)
        q, k, v = [t.view(B, T, n_head, C // n_head).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); s.c_fc = Lin(n_embd, 4 * n_embd); s.c_proj = Lin(4 * n_embd, n_embd)
    def forward(s, x): return s.c_proj(F.gelu(s.c_fc(x)))
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.ln1 = nn.LayerNorm(n_embd); s.attn = Attn(); s.ln2 = nn.LayerNorm(n_embd); s.mlp = MLP()
    def forward(s, x):
        x = x + s.attn(s.ln1(x)); return x + s.mlp(s.ln2(x))
class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        s.wte = nn.Embedding(vocab_size, n_embd); s.wpe = nn.Embedding(block_size, n_embd)
        s.h = nn.ModuleList([Block() for _ in range(n_layer)]); s.ln_f = nn.LayerNorm(n_embd)
        s.lm_head = nn.Linear(n_embd, vocab_size, bias=False); s.wte.weight = s.lm_head.weight
        for m in s.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
        for pn, p in s.named_parameters():   # ◄ test adapté pour weight_re / weight_im
            if pn.endswith("c_proj.weight") or ".c_proj.weight_" in pn:
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))
    def forward(s, idx, tgt):
        x = s.wte(idx) + s.wpe(torch.arange(idx.size(1)))
        for b in s.h: x = b(x)
        logits = s.lm_head(s.ln_f(x))
        return F.cross_entropy(logits.view(-1, vocab_size), tgt.view(-1))

data = {sp: np.fromfile(f"{data_dir}/{sp}.bin", dtype=np.uint16) for sp in ("train", "validation")}
g = torch.Generator().manual_seed(seed)
def batch(sp, gen):
    d = data[sp]; ix = torch.randint(len(d) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(d[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x, y
@torch.no_grad()
def evaluate(m):
    m.eval(); ge = torch.Generator().manual_seed(1234)   # mêmes batchs d'éval pour tous les modèles
    r = {sp: float(np.mean([m(*batch(sp, ge)).item() for _ in range(eval_iters)])) for sp in ("train", "validation")}
    m.train(); return r

m = GPT()
n_params = sum(p.numel() for p in m.parameters())
n_blocks = sum(p.numel() for p in m.h.parameters())
dec = [p for p in m.parameters() if p.dim() >= 2]; nodec = [p for p in m.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": nodec, "weight_decay": 0.0}], lr=lr_max, betas=(0.9, 0.95))
def get_lr(s):
    if s < warmup: return lr_max * (s + 1) / warmup
    p = (s - warmup) / max(1, max_steps - warmup); return lr_max / 10 + 0.5 * (1 + math.cos(math.pi * p)) * (lr_max * 0.9)
hist, best, t0 = [], 1e9, time.time()
for step in range(max_steps + 1):
    if step % eval_interval == 0 or step == max_steps:
        r = evaluate(m); best = min(best, r["validation"]); hist.append({"step": step, **r})
        print(nom, step, f"train {r['train']:.4f} val {r['validation']:.4f} {time.time()-t0:.0f}s", flush=True)
    if step == max_steps: break
    for gr in opt.param_groups: gr["lr"] = get_lr(step)
    loss = m(*batch("train", g)); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
json.dump({"nom": nom, "type": kind, "n_embd": n_embd, "n_layer": n_layer, "seed": seed, "steps": max_steps,
           "params": n_params, "params_blocs": n_blocks, "best_val": best, "final_val": hist[-1]["validation"],
           "final_train": hist[-1]["train"], "minutes": (time.time() - t0) / 60, "hist": hist},
          open(f"{out}/{nom}_s{seed}.json", "w"), indent=1)
