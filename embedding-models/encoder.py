"""Le BERT miniature du notebook encoder-from-scratch/01, rangé dans un module pour être réutilisé.

Le code est celui du notebook 01, avec une seule différence : on peut indiquer quelles positions
sont du **remplissage** (padding), pour que l'attention les ignore. Pendant le pré-entraînement,
tous les textes avaient la même longueur et ce n'était pas nécessaire ; pour classer des critiques
de longueurs différentes, on complète les plus courtes avec [PAD] et il faut que le modèle ne les lise pas.

    from encoder import load_bert_lecarnet
    model, tokenizer, info = load_bert_lecarnet("../encoder-from-scratch", profile="gpu")
    h = model.hidden(ids, pad_mask)          # (B, T, C) : un vecteur par token
"""
import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    block_size: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    dropout: float = 0.0
    bias: bool = True
    causal: bool = False          # False : BERT (chaque mot voit toute la phrase)


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.causal = config.causal

    def forward(self, x, pad_mask=None):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        attn_mask = None
        if pad_mask is not None:                       # ◄ nouveau : True = vrai token, False = [PAD] à ignorer
            attn_mask = pad_mask[:, None, None, :]     # (B, 1, 1, T) : chaque requête ne regarde que les vrais tokens
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           is_causal=self.causal and attn_mask is None,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd, config.bias)
        self.attn = SelfAttention(config)
        self.ln2 = LayerNorm(config.n_embd, config.bias)
        self.mlp = MLP(config)

    def forward(self, x, pad_mask=None):
        x = x + self.attn(self.ln1(x), pad_mask)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=LayerNorm(config.n_embd, config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight                      # weight tying
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def hidden(self, idx, pad_mask=None):
        """Les vecteurs de sortie de la dernière couche : un par token, forme (B, T, C)."""
        pos = torch.arange(0, idx.size(1), dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x, pad_mask)
        return self.transformer.ln_f(x)

    def forward(self, idx, targets=None):
        logits = self.lm_head(self.hidden(idx))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)


def mean_pool(h, pad_mask):
    """Moyenne des vecteurs des vrais tokens (on ignore les [PAD])."""
    m = pad_mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def load_bert_lecarnet(folder="../encoder-from-scratch", profile="gpu", vocab_size=8192, device="cpu"):
    """Charge le BERT et le tokenizer produits par encoder-from-scratch/01-bert-lecarnet.ipynb."""
    from tokenizers import Tokenizer
    ckpt_path = os.path.join(folder, f"ckpt_bert_lecarnet_{profile}.pt")
    tok_path = os.path.join(folder, f"tokenizer_lecarnet_bert_{vocab_size}.json")
    for p in (ckpt_path, tok_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} introuvable : exécutez d'abord encoder-from-scratch/01-bert-lecarnet.ipynb "
                                    f"(profil {profile!r}) sur cette machine.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = TransformerConfig(**ckpt["config"])
    model = Transformer(config)
    model.load_state_dict(ckpt["model"])
    tokenizer = Tokenizer.from_file(tok_path)
    info = {"step": ckpt.get("step"), "val_loss": ckpt.get("val_loss"), "config": config}
    return model.to(device), tokenizer, info
