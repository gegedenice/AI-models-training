# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "safetensors",
#     "tokenizers",
#     "huggingface_hub",
# ]
# ///
"""Faire écrire le Llama miniature Service-Public, en local, avec PyTorch.

    uv run run_llama.py --prompt "Carte d'identité"
    uv run run_llama.py --prompt "Vous devez faire votre demande" --device cuda --dtype bf16

Le fichier contient AUSSI le code du modèle (celui du notebook decoder-from-scratch/02) :
on peut l'importer depuis Python.

    from run_llama import load_model
    model, tokenizer = load_model("Geraldine/llama-service-public-fr")

Pour un dépôt privé, connectez-vous d'abord avec `hf auth login` (ou définissez HF_TOKEN).
"""
import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_REPO = "Geraldine/llama-service-public-fr"


# ---------------------------------------------------------------------------
# Le modèle : copie fidèle du notebook decoder-from-scratch/02-llama-service-public.ipynb
# (sans le dropout ni la visualisation de l'attention, inutiles pour générer)
# ---------------------------------------------------------------------------
@dataclass
class LlamaConfig:
    block_size: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_kv_head: int
    n_embd: int
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_float = x.float()
        rms_inv = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * rms_inv).type_as(x) * self.weight


def precompute_rope(head_dim, max_len, theta=10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # rotation de chaque paire de coordonnées voisines (0,1), (2,3)… : c'est cet appariement
    # qui diffère de celui de la classe Llama de transformers
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.stack([rot_even, rot_odd], dim=-1).flatten(-2).type_as(x)


def swiglu_hidden_dim(n_embd, multiple_of=64):
    return multiple_of * math.ceil(int(8 * n_embd / 3) / multiple_of)


class SwiGLU(nn.Module):
    def __init__(self, n_embd, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w3 = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, n_embd, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class KVCache:
    def __init__(self):
        self.k = None
        self.v = None

    @property
    def seq_len(self):
        return 0 if self.k is None else self.k.size(2)

    def update(self, k, v):
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
        return self.k, self.v


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_head // config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.wq = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_head * self.head_dim, config.n_embd, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        T_k = k.size(2)
        mask = torch.ones(T, T_k, dtype=torch.bool, device=x.device).tril(diagonal=T_k - T)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None if T == T_k else mask, is_causal=(T == T_k))
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, -1))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.mlp = SwiGLU(config.n_embd, swiglu_hidden_dim(config.n_embd))

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache)
        return x + self.mlp(self.mlp_norm(x))


class Llama(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd, config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.tok_emb.weight = self.lm_head.weight                       # poids partagés (weight tying)
        cos, sin = precompute_rope(config.n_embd // config.n_head, config.block_size, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx, caches=None, all_logits=False):
        B, T = idx.shape
        start = caches[0].seq_len if caches is not None else 0
        assert start + T <= self.config.block_size, "contexte plus long que block_size"
        cos = self.rope_cos[start:start + T].to(self.lm_head.weight.dtype)
        sin = self.rope_sin[start:start + T].to(self.lm_head.weight.dtype)
        x = self.tok_emb(idx)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, caches[i] if caches is not None else None)
        x = self.norm(x)
        return self.lm_head(x if all_logits else x[:, [-1], :])

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eot_id=None):
        caches = None
        for _ in range(max_new_tokens):
            if caches is None or caches[0].seq_len >= self.config.block_size:
                keep = self.config.block_size if caches is None else self.config.block_size // 2
                caches = [KVCache() for _ in self.layers]
                logits = self(idx[:, -keep:], caches=caches)
            else:
                logits = self(idx[:, -1:], caches=caches)
            logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if eot_id is not None and (idx_next == eot_id).all():
                break
        return idx


# ---------------------------------------------------------------------------
# Chargement depuis un dépôt Hugging Face (ou un dossier local)
# ---------------------------------------------------------------------------
def load_model(repo=DEFAULT_REPO, device="cpu", dtype=torch.float32):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    local = repo if os.path.isdir(repo) else snapshot_download(repo)
    with open(os.path.join(local, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = Llama(LlamaConfig(**cfg["model"]))
    sd = load_file(os.path.join(local, "model.safetensors"))
    sd["tok_emb.weight"] = sd["lm_head.weight"]                        # poids partagés, stockés une seule fois
    model.load_state_dict(sd)
    tokenizer = Tokenizer.from_file(os.path.join(local, "tokenizer.json"))
    return model.to(device=device, dtype=dtype).eval(), tokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="dépôt Hugging Face, ou dossier local")
    ap.add_argument("--prompt", default="Carte d'identité")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"],
                    help="précision du calcul (bf16 : GPU récent ; fp16 : GPU plus ancien)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    model, tok = load_model(args.repo, device, dtype)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    idx = torch.tensor([tok.encode(args.prompt).ids], device=device)
    out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                         eot_id=tok.token_to_id("<|endoftext|>"))
    print(tok.decode(out[0].tolist(), skip_special_tokens=True))
    print(f"\n[{args.dtype} sur {device}, {time.perf_counter() - t0:.2f} s]")


if __name__ == "__main__":
    main()
