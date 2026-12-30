# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "safetensors",
#     "tiktoken",
#     "huggingface_hub",
# ]
# ///
"""Lancer en local un modèle nanochat français publié sur Hugging Face, avec PyTorch.

Trois façons de parler au modèle, selon ce qu'il a appris :

    # modèle de base ou pré-entraînement continu : il CONTINUE un texte
    uv run run_nanochat.py --repo Geraldine/nanochat-fr-d6 --prompt "La Révolution française"

    # modèle de conversation (SFT) : il RÉPOND à une question
    uv run run_nanochat.py --repo Geraldine/nanochat-fr-d6-sft --chat "Comment faire une demande de passeport ?"

    # modèle SFT avec contexte (RAG) : il répond à partir des extraits qu'on lui donne
    uv run run_nanochat.py --repo Geraldine/nanochat-fr-d6-sft-rag --chat "Combien coûte un passeport ?" \
        --passage "Passeport : prix. Le passeport coûte 86 € pour un adulte…"

Le fichier contient AUSSI le code du modèle, réécrit simplement à partir de nanochat
(https://github.com/karpathy/nanochat, commit 92d63d4) pour ne garder que l'inférence :
on peut l'importer depuis Python.

    from run_nanochat import load_model
    model, tokenizer = load_model("Geraldine/nanochat-fr-d6")

Pour un dépôt privé, connectez-vous d'abord avec `hf auth login` (ou définissez HF_TOKEN).
"""
import argparse
import base64
import json
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_REPO = "Geraldine/nanochat-fr-d6"
RAG_INSTRUCTION = "Réponds à la question à partir des extraits de service-public.fr ci-dessous."


# ---------------------------------------------------------------------------
# Le tokenizer : BPE au format tiktoken (fichier texte, sans pickle)
# ---------------------------------------------------------------------------
class Tokenizer:
    def __init__(self, folder):
        import tiktoken
        with open(os.path.join(folder, "tokenizer_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        ranks = {}
        with open(os.path.join(folder, "tokenizer.tiktoken"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    token, rank = line.split()
                    ranks[base64.b64decode(token)] = int(rank)
        self.enc = tiktoken.Encoding(name="nanochat-fr", pat_str=cfg["pat_str"], mergeable_ranks=ranks,
                                     special_tokens=cfg["special_tokens"])
        self.special = cfg["special_tokens"]

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)

    def __getitem__(self, name):          # tokenizer["<|bos|>"] -> identifiant du token spécial
        return self.special[name]

    def get_vocab_size(self):
        return self.enc.n_vocab

    def chat_prompt(self, user_message):
        """Le format de conversation appris pendant le SFT (le même que tokenizer.render_for_completion)."""
        return ([self["<|bos|>"], self["<|user_start|>"]] + self.encode(user_message)
                + [self["<|user_end|>"], self["<|assistant_start|>"]])


def rag_message(question, passages):
    """Le message utilisateur du notebook decoder-finetuning/03 : consigne, extraits numérotés, question."""
    blocks = "\n\n".join(f"[{k + 1}] {p}" for k, p in enumerate(passages))
    return f"{RAG_INSTRUCTION}\n\n{blocks}\n\nQuestion : {question}"


# ---------------------------------------------------------------------------
# Le modèle (inférence seulement)
# ---------------------------------------------------------------------------
@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"


def norm(x):
    return F.rms_norm(x, (x.size(-1),))                    # RMSNorm sans paramètre appris


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2               # une couche sur deux, et toujours la dernière


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]                         # RoPE de nanochat : moitiés, et non paires voisines
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class KVCache:
    """Mémoire des clés/valeurs déjà calculées : chaque nouveau token ne demande qu'un petit calcul."""
    def __init__(self, n_layer):
        self.k = [None] * n_layer
        self.v = [None] * n_layer
        self.pos = 0                    # nombre de tokens déjà lus
        self.prev_embedding = None      # embedding du dernier token lu (pour le « smear »)

    def update(self, layer, k, v):
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=1)
            v = torch.cat([self.v[layer], v], dim=1)
        self.k[layer], self.v[layer] = k, v
        return k, v


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head, self.n_kv_head = config.n_head, config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.c_q = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = (nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
                        if has_ve(layer_idx, config.n_layer) else None)

    def forward(self, x, ve, cos, sin, window, cache, start):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        if ve is not None:                                  # « value embeddings » : un 2e embedding injecté dans v
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve.view(B, T, self.n_kv_head, self.head_dim)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q) * 1.2, norm(k) * 1.2                 # normalisation de q et k
        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)
        T_k = k.size(1)
        # masque causal avec fenêtre glissante : la requête en position p voit les clés j telles que p - window <= j <= p
        rows = torch.arange(start, start + T, device=x.device)[:, None]
        cols = torch.arange(T_k, device=x.device)[None, :]
        mask = (cols <= rows) & (rows - cols <= window)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        rep = self.n_head // self.n_kv_head
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())  # activation ReLU²


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos, sin, window, cache, start):
        x = x + self.attn(norm(x), ve, cos, sin, window, cache, start)
        return x + self.mlp(norm(x))


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        padded = -(-config.vocab_size // pad_vocab_size_to) * pad_vocab_size_to
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, padded, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.smear_gate = nn.Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        kv_dim = config.n_kv_head * (config.n_embd // config.n_head)
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded, kv_dim)
                                           for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # fenêtres d'attention : L = tout le contexte, S = un quart (arrondi à 128) ; la dernière couche voit tout
        long_w = config.sequence_len
        short_w = -(-long_w // 4 // 128) * 128
        pattern = config.window_pattern.upper()
        self.windows = [{"L": long_w, "S": short_w}[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        self.windows[-1] = long_w
        head_dim = config.n_embd // config.n_head
        inv_freq = 1.0 / (100000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(config.sequence_len * 10, dtype=torch.float32), inv_freq)
        self.register_buffer("cos", freqs.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, :, None, :], persistent=False)

    def forward(self, idx, cache=None):
        B, T = idx.size()
        start = cache.pos if cache is not None else 0
        dtype = self.lm_head.weight.dtype
        cos, sin = self.cos[:, start:start + T].to(dtype), self.sin[:, start:start + T].to(dtype)

        x = norm(self.transformer.wte(idx).to(dtype))
        # « smear » : chaque position reçoit un peu de l'embedding du token précédent
        prev = cache.prev_embedding if cache is not None else None
        shifted = torch.cat([prev if prev is not None else torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        gate = self.smear_lambda.to(dtype) * torch.sigmoid(self.smear_gate(x[..., :24]))
        if prev is None:
            gate = torch.cat([torch.zeros_like(gate[:, :1]), gate[:, 1:]], dim=1)   # le 1er token n'a pas de voisin
        if cache is not None:
            cache.prev_embedding = x[:, -1:]
        x = x + gate * shifted

        x0 = x
        backout_layer, x_backout = self.config.n_layer // 2, None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i].to(dtype) * x + self.x0_lambdas[i].to(dtype) * x0
            ve = self.value_embeds[str(i)](idx).to(dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos, sin, self.windows[i], cache, start)
            if i == backout_layer:
                x_backout = x
        x = norm(x - self.backout_lambda.to(dtype) * x_backout)
        if cache is not None:
            cache.pos += T
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        return 15 * torch.tanh(logits / 15)                # logits plafonnés à ±15 (softcap)

    @torch.no_grad()
    def generate(self, ids, max_tokens, temperature=0.6, top_k=50, stop_ids=(), seed=0):
        """Génère token par token ; s'arrête sur un des stop_ids. Renvoie la liste des nouveaux tokens."""
        device = self.lm_head.weight.device
        gen = torch.Generator(device=device).manual_seed(seed)
        cache = KVCache(self.config.n_layer)
        logits = self(torch.tensor([ids], device=device), cache)[:, -1]
        out = []
        for _ in range(max_tokens):
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            if temperature > 0:
                nxt = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=gen)
            else:
                nxt = logits.argmax(-1, keepdim=True)
            tok = nxt.item()
            if tok in stop_ids:
                break
            out.append(tok)
            if cache.pos >= self.config.sequence_len * 10:
                break
            logits = self(nxt, cache)[:, -1]
        return out


# ---------------------------------------------------------------------------
# Chargement depuis un dépôt Hugging Face (ou un dossier local)
# ---------------------------------------------------------------------------
def load_model(repo=DEFAULT_REPO, device="cpu", dtype=torch.float32):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    local = repo if os.path.isdir(repo) else snapshot_download(repo)
    with open(os.path.join(local, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = GPT(GPTConfig(**cfg["model"]))
    model.load_state_dict({k: v.float() for k, v in load_file(os.path.join(local, "model.safetensors")).items()})
    return model.to(device=device, dtype=dtype).eval(), Tokenizer(local)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="dépôt Hugging Face, ou dossier local")
    ap.add_argument("--prompt", help="début de texte à continuer (modèles de base et CPT)")
    ap.add_argument("--chat", help="question posée au modèle (modèles SFT)")
    ap.add_argument("--passage", action="append", default=[],
                    help="extrait donné comme contexte (modèle RAG) ; répéter l'option pour plusieurs extraits")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    model, tok = load_model(args.repo, device, dtype)

    if args.chat is not None:
        message = rag_message(args.chat, args.passage) if args.passage else args.chat
        ids = tok.chat_prompt(message)
        stop = (tok["<|assistant_end|>"], tok["<|bos|>"])
        shown = f"Q : {args.chat}\nR : "
    else:
        prompt = args.prompt if args.prompt is not None else "Il était une fois"
        ids = [tok["<|bos|>"]] + tok.encode(prompt)
        stop = (tok["<|bos|>"],)
        shown = prompt

    t0 = time.perf_counter()
    out = model.generate(ids, args.max_tokens, temperature=args.temperature, top_k=args.top_k,
                         stop_ids=stop, seed=args.seed)
    print(shown + tok.decode(out).strip() if args.chat is not None else shown + tok.decode(out))
    print(f"\n[{args.dtype} sur {device}, {len(out)} tokens en {time.perf_counter() - t0:.2f} s]")


if __name__ == "__main__":
    main()
