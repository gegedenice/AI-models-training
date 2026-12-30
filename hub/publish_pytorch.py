# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "safetensors",
#     "tokenizers",
#     "tiktoken",
#     "huggingface_hub",
#     "numpy",
# ]
# ///
"""Publie sur Hugging Face un modèle « maison » du dépôt, au format PyTorch.

Ces modèles (le Llama de decoder-from-scratch/02, les modèles nanochat) n'ont pas d'équivalent
direct dans `transformers`. On publie donc :
  - les poids au format safetensors (un fichier de poids PyTorch, sans pickle) : model.safetensors ;
  - la configuration du modèle : config.json ;
  - le tokenizer ;
  - un script `uv` autonome qui contient le code du modèle et le lance (run_llama.py ou run_nanochat.py) ;
  - la fiche README.md ;
  - en option (--with-pt), le checkpoint .pt d'origine, tel que le notebook l'a écrit.

Avant d'écrire quoi que ce soit, le script vérifie que le code du script `uv` redonne exactement
les prédictions du modèle d'origine.

Llama Service-Public (depuis decoder-from-scratch/) :
    uv run ../hub/publish_pytorch.py llama --ckpt ckpt_llama_service_public_gpu.pt \
        --tokenizer tokenizer_service_public_8192.json --out hf_export/llama-service-public-fr \
        --push Geraldine/llama-service-public-fr

nanochat (depuis decoder-from-scratch/ ou decoder-finetuning/) :
    uv run ../hub/publish_pytorch.py nanochat --variant base \
        --checkpoint-dir nanochat_runs/base_checkpoints/fr_d6 --tokenizer-dir nanochat_runs/tokenizer \
        --nanochat-dir nanochat --out hf_export/nanochat-fr-d6 --push Geraldine/nanochat-fr-d6

Lancement direct depuis GitHub (URL « raw ») :
    uv run https://raw.githubusercontent.com/gegedenice/AI-models-training/main/hub/publish_pytorch.py llama ...
"""
import argparse
import base64
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import string
import sys
from pathlib import Path

import torch

HUB_DIR = Path(__file__).resolve().parent
GITHUB = "https://github.com/gegedenice/AI-models-training"
RAW = "https://raw.githubusercontent.com/gegedenice/AI-models-training/main/hub"


def log(msg):
    print(f"[publish] {msg}", flush=True)


def hub_file(relpath):
    """Fichier du dossier hub/ : lu sur le disque, ou téléchargé depuis GitHub si le script tourne seul."""
    local = HUB_DIR / relpath
    if local.exists():
        return local.read_text(encoding="utf-8")
    from urllib.request import urlopen
    with urlopen(f"{RAW}/{relpath}") as resp:
        return resp.read().decode("utf-8")


def import_run_script(out, name):
    """Copie le script uv dans le dossier publié, puis l'importe : c'est ce code-là qu'on vérifie."""
    path = out / name
    path.write_text(hub_file(name), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name[:-3]] = module
    spec.loader.exec_module(module)
    shutil.rmtree(out / "__pycache__", ignore_errors=True)      # à ne pas publier
    return module


def size_mb(path):
    path = Path(path)
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6


def save_weights(sd, out, dtype):
    from safetensors.torch import save_file
    if dtype is not None:
        sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
    save_file({k: v.contiguous() for k, v in sd.items()}, str(out / "model.safetensors"))
    log(f"poids -> model.safetensors ({size_mb(out / 'model.safetensors'):.1f} Mo)")


def write_card(out, template_name, values):
    template = string.Template(hub_file(f"cards/{template_name}"))
    (out / "README.md").write_text(template.substitute(values), encoding="utf-8")
    log("fiche -> README.md")


def push(out, repo_id, private=True):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, commit_message="Publication depuis AI-models-training")
    log(f"publié : https://huggingface.co/{repo_id} ({'privé' if private else 'public'})")


def max_abs_diff(a, b):
    return (a.float() - b.float()).abs().max().item()


# ---------------------------------------------------------------------------
# Llama (decoder-from-scratch/02)
# ---------------------------------------------------------------------------
def llama_reference_logits(sd, cfg, idx):
    """Passe avant du Llama du notebook, recalculée directement à partir des poids (référence indépendante)."""
    import torch.nn.functional as F
    T = idx.shape[1]
    C, nh, nkv = cfg["n_embd"], cfg["n_head"], cfg["n_kv_head"]
    hd, eps = C // nh, cfg.get("norm_eps", 1e-5)

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    inv = 1.0 / (cfg.get("rope_theta", 10000.0) ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(T).float(), inv)
    cos, sin = ang.cos(), ang.sin()

    def rope(x):
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)

    x = sd["lm_head.weight"][idx]
    for i in range(cfg["n_layer"]):
        p = f"layers.{i}."
        h = rms(x, sd[p + "attn_norm.weight"])
        q = (h @ sd[p + "attn.wq.weight"].T).view(1, T, nh, hd).transpose(1, 2)
        k = (h @ sd[p + "attn.wk.weight"].T).view(1, T, nkv, hd).transpose(1, 2)
        v = (h @ sd[p + "attn.wv.weight"].T).view(1, T, nkv, hd).transpose(1, 2)
        q, k = rope(q), rope(k)
        k, v = k.repeat_interleave(nh // nkv, 1), v.repeat_interleave(nh // nkv, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, T, C)
        x = x + y @ sd[p + "attn.wo.weight"].T
        h = rms(x, sd[p + "mlp_norm.weight"])
        x = x + (F.silu(h @ sd[p + "mlp.w1.weight"].T) * (h @ sd[p + "mlp.w3.weight"].T)) @ sd[p + "mlp.w2.weight"].T
    return rms(x, sd["norm.weight"]) @ sd["lm_head.weight"].T


def publish_llama(args, out):
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = {k: v.float() for k, v in ckpt["model"].items()}
    sd.pop("tok_emb.weight", None)                     # partagé avec lm_head (weight tying) : stocké une fois
    log(f"checkpoint {args.ckpt} : step {ckpt.get('step')}, perte de validation {ckpt.get('val_loss', float('nan')):.4f}")

    run = import_run_script(out, "run_llama.py")
    save_weights(sd, out, None)
    (out / "config.json").write_text(json.dumps({
        "architecture": "Llama (code maison, voir run_llama.py)", "model": cfg,
        "special_tokens": {"eos": "<|endoftext|>", "user": "<|user|>", "assistant": "<|assistant|>"},
        "step": ckpt.get("step"), "val_loss": float(ckpt.get("val_loss", float("nan"))),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy(args.tokenizer, out / "tokenizer.json")

    # vérification : le code du script uv, rechargé depuis le dossier publié, redonne les logits d'origine
    model, tok = run.load_model(str(out))
    torch.manual_seed(0)
    idx = torch.randint(0, cfg["vocab_size"], (1, min(64, cfg["block_size"])))
    with torch.no_grad():
        err = max_abs_diff(model(idx, all_logits=True), llama_reference_logits(sd, cfg, idx))
    log(f"vérification : écart maximal des logits original / publié = {err:.2e}")
    assert err < 1e-3, "le modèle publié ne reproduit pas le modèle d'origine"

    n_params = sum(p.numel() for p in model.parameters())
    if args.with_pt:
        shutil.copy(args.ckpt, out / Path(args.ckpt).name)
        log(f"checkpoint d'origine -> {Path(args.ckpt).name}")
    return "llama.md", dict(
        n_params_m=f"{n_params / 1e6:.1f}", n_layer=cfg["n_layer"], n_head=cfg["n_head"], n_kv_head=cfg["n_kv_head"],
        n_embd=cfg["n_embd"], block_size=cfg["block_size"], vocab_size=cfg["vocab_size"],
        step=ckpt.get("step", "?"), val_loss=f"{ckpt.get('val_loss', float('nan')):.3f}",
        val_ppl=f"{math.exp(ckpt.get('val_loss', float('nan'))):.1f}", check_err=f"{err:.1e}",
        pt_note=(f"- `{Path(args.ckpt).name}` : le checkpoint d'origine, tel que le notebook l'a écrit "
                 "(`torch.load(..., weights_only=False)`)." if args.with_pt else ""),
    )


# ---------------------------------------------------------------------------
# nanochat (decoder-from-scratch/03, decoder-finetuning/01 à 03)
# ---------------------------------------------------------------------------
NANOCHAT_VARIANTS = {
    "base": dict(
        title="nanochat français d6 — modèle de base",
        summary="un modèle de langage **généraliste** pré-entraîné de zéro sur du web français. Il **continue** un texte.",
        notebook="decoder-from-scratch/03-nanochat-fr.ipynb",
        datasets="- HuggingFaceFW/fineweb-2",
        data="[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), partie française (licence ODC-By)",
        usage='--prompt "La Révolution française"',
        python='ids = [tok["<|bos|>"]] + tok.encode("La Révolution française")\nprint(tok.decode(model.generate(ids, 100, stop_ids=(tok["<|bos|>"],))))',
    ),
    "cpt": dict(
        title="nanochat français d6 — pré-entraînement continu Service-Public",
        summary="le modèle de base, **spécialisé** par pré-entraînement continu sur les fiches pratiques de service-public.fr, "
                "avec rejeu de données générales pour limiter l'oubli. Il **continue** un texte, dans le style des fiches.",
        notebook="decoder-finetuning/01-nanochat-cpt-service-public.ipynb",
        datasets="- AgentPublic/service-public\n- HuggingFaceFW/fineweb-2",
        data="[Service-Public.fr](https://huggingface.co/datasets/AgentPublic/service-public) (Licence Ouverte Etalab 2.0), "
             "et [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) pour le rejeu (ODC-By)",
        usage='--prompt "Pour obtenir une carte d\'identité"',
        python='ids = [tok["<|bos|>"]] + tok.encode("Pour obtenir une carte d\'identité")\nprint(tok.decode(model.generate(ids, 100, stop_ids=(tok["<|bos|>"],))))',
    ),
    "sft": dict(
        title="nanochat français d6 — assistant Service-Public (SFT)",
        summary="un petit **assistant** : le modèle a appris par fine-tuning supervisé (SFT) à répondre à des questions "
                "sur les démarches administratives, au format conversation.",
        notebook="decoder-finetuning/02-nanochat-sft-service-public.ipynb",
        datasets="- AgentPublic/sp_questions_corpus\n- AgentPublic/service-public",
        data="[sp_questions_corpus](https://huggingface.co/datasets/AgentPublic/sp_questions_corpus) (MIT), après un "
             "pré-entraînement continu sur [Service-Public.fr](https://huggingface.co/datasets/AgentPublic/service-public) (Licence Ouverte Etalab 2.0)",
        usage='--chat "Comment faire une demande de passeport ?"',
        python='ids = tok.chat_prompt("Comment faire une demande de passeport ?")\nprint(tok.decode(model.generate(ids, 200, stop_ids=(tok["<|assistant_end|>"], tok["<|bos|>"]))))',
    ),
    "rag": dict(
        title="nanochat français d6 — assistant Service-Public avec contexte (RAG)",
        summary="un petit **assistant** qui répond **à partir d'extraits** de fiches qu'on lui fournit avec la question "
                "(génération augmentée par la recherche, RAG, entraînée avec la méthode RAFT).",
        notebook="decoder-finetuning/03-nanochat-sft-rag-service-public.ipynb",
        datasets="- AgentPublic/sp_questions_corpus\n- AgentPublic/service-public",
        data="[sp_questions_corpus](https://huggingface.co/datasets/AgentPublic/sp_questions_corpus) (MIT) et les extraits de "
             "[Service-Public.fr](https://huggingface.co/datasets/AgentPublic/service-public) (Licence Ouverte Etalab 2.0)",
        usage='--chat "Combien coûte un passeport ?" --passage "Passeport : prix. …" --passage "…"',
        python='from run_nanochat import rag_message\nmsg = rag_message("Combien coûte un passeport ?", ["Passeport : prix. …", "…"])\n'
               'ids = tok.chat_prompt(msg)\nprint(tok.decode(model.generate(ids, 300, stop_ids=(tok["<|assistant_end|>"], tok["<|bos|>"]))))',
    ),
}


def nanochat_last_checkpoint(folder):
    steps = [int(re.search(r"model_(\d+)\.pt$", p).group(1)) for p in glob.glob(os.path.join(folder, "model_*.pt"))]
    if not steps:
        raise FileNotFoundError(f"aucun model_XXXXXX.pt dans {folder}")
    step = max(steps)
    return step, os.path.join(folder, f"model_{step:06d}.pt"), os.path.join(folder, f"meta_{step:06d}.json")


def save_nanochat_tokenizer(tokenizer_dir, out):
    """Le tokenizer nanochat est un objet tiktoken sauvé en pickle : on l'écrit en texte, au format tiktoken."""
    import pickle
    with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
        enc = pickle.load(f)          # fichier produit par le notebook lui-même : on peut le lire
    ranks = enc._mergeable_ranks
    with open(out / "tokenizer.tiktoken", "w", encoding="utf-8") as f:
        for token, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
            f.write(f"{base64.b64encode(token).decode()} {rank}\n")
    (out / "tokenizer_config.json").write_text(json.dumps(
        {"type": "tiktoken", "pat_str": enc._pat_str, "special_tokens": enc._special_tokens}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    log(f"tokenizer -> tokenizer.tiktoken ({len(ranks)} tokens + {len(enc._special_tokens)} spéciaux)")
    return enc


def publish_nanochat(args, out):
    step, model_path, meta_path = nanochat_last_checkpoint(args.checkpoint_dir)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    cfg = dict(meta["model_config"])
    cfg.setdefault("window_pattern", "L")             # anciens checkpoints : contexte complet partout
    raw = torch.load(model_path, map_location="cpu", weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in raw.items()}
    sd.setdefault("resid_lambdas", torch.ones(cfg["n_layer"]))
    sd.setdefault("x0_lambdas", torch.zeros(cfg["n_layer"]))
    log(f"checkpoint {model_path} : step {step}, {cfg}")

    run = import_run_script(out, "run_nanochat.py")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "keep": None}[args.dtype]
    save_weights(sd, out, dtype)
    val_bpb = meta.get("val_bpb")
    (out / "config.json").write_text(json.dumps({
        "architecture": "nanochat GPT (code dans run_nanochat.py)", "variant": args.variant, "model": cfg,
        "step": step, "val_bpb": val_bpb, "nanochat_commit": "92d63d4",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    enc = save_nanochat_tokenizer(args.tokenizer_dir, out)

    model, tok = run.load_model(str(out))
    text = "Pour obtenir une carte d'identité, il faut se rendre en mairie avec un justificatif de domicile."
    assert tok.encode(text) == enc.encode_ordinary(text), "le tokenizer publié ne redonne pas les mêmes tokens"

    # vérification 1 : avec ou sans mémoire (KV cache), le modèle publié donne les mêmes prédictions
    ids = torch.tensor([[tok["<|bos|>"]] + tok.encode(text)])
    with torch.no_grad():
        full = model(ids)
        cache = run.KVCache(cfg["n_layer"])
        step_logits = torch.cat([model(ids[:, :5], cache)] + [model(ids[:, t:t + 1], cache) for t in range(5, ids.shape[1])], 1)
    err_cache = max_abs_diff(full, step_logits)
    log(f"vérification KV cache : écart maximal = {err_cache:.2e}")
    assert err_cache < 1e-3

    # vérification 2 (si le code nanochat est disponible) : mêmes logits que le modèle d'origine
    err = None
    if args.nanochat_dir:
        sys.path.insert(0, os.path.abspath(args.nanochat_dir))
        from nanochat.gpt import GPT, GPTConfig
        with torch.device("meta"):
            ref = GPT(GPTConfig(**cfg))
        ref.to_empty(device="cpu")
        ref.init_weights()
        ref.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True, assign=True)
        ref = ref.float().eval()
        ref.cos, ref.sin = ref.cos.float(), ref.sin.float()
        with torch.no_grad():
            err = max_abs_diff(ref(ids), full)
        log(f"vérification : écart maximal des logits nanochat / publié = {err:.2e}")
        assert err < 2e-2, "le modèle publié ne reproduit pas le modèle nanochat d'origine"
    else:
        log("vérification face au code nanochat ignorée (passez --nanochat-dir pour l'activer)")

    if args.with_pt:
        shutil.copy(model_path, out / Path(model_path).name)
        shutil.copy(meta_path, out / Path(meta_path).name)
        log(f"checkpoint d'origine -> {Path(model_path).name}")

    n_params = sum(p.numel() for p in model.parameters())
    v = NANOCHAT_VARIANTS[args.variant]
    return "nanochat.md", dict(
        title=v["title"].replace("d6", f"d{cfg['n_layer']}"), summary=v["summary"], notebook=v["notebook"], datasets=v["datasets"], data=v["data"],
        usage=v["usage"], python=v["python"], variant=args.variant,
        n_params_m=f"{n_params / 1e6:.1f}", n_layer=cfg["n_layer"], n_head=cfg["n_head"], n_kv_head=cfg["n_kv_head"],
        n_embd=cfg["n_embd"], sequence_len=cfg["sequence_len"], vocab_size=cfg["vocab_size"],
        window_pattern=cfg["window_pattern"], step=step,
        val_bpb=f"{val_bpb:.3f}" if isinstance(val_bpb, (int, float)) else "—",
        check=(f"mêmes logits que le code nanochat d'origine (écart maximal {err:.1e})" if err is not None
               else "cohérence avec et sans KV cache"),
        pt_note=(f"- `{Path(model_path).name}`, `{Path(meta_path).name}` : le checkpoint d'origine au format nanochat "
                 "(à charger avec le code de nanochat)." if args.with_pt else ""),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["llama", "nanochat"])
    ap.add_argument("--out", required=True, help="dossier de sortie (le futur dépôt Hugging Face)")
    ap.add_argument("--repo-id", help="nom du dépôt, utilisé dans la fiche (par défaut : celui de --push)")
    ap.add_argument("--push", metavar="REPO_ID", help="publier le dossier sur le Hub")
    ap.add_argument("--public", action="store_true", help="dépôt public (par défaut : privé)")
    ap.add_argument("--with-pt", action="store_true", help="ajouter aussi le checkpoint .pt d'origine")
    # llama
    ap.add_argument("--ckpt", help="[llama] checkpoint .pt du notebook")
    ap.add_argument("--tokenizer", help="[llama] fichier tokenizer .json du notebook")
    # nanochat
    ap.add_argument("--variant", choices=sorted(NANOCHAT_VARIANTS), default="base",
                    help="[nanochat] base, cpt, sft ou rag (choisit la fiche et l'exemple d'utilisation)")
    ap.add_argument("--checkpoint-dir", help="[nanochat] dossier du modèle, ex. nanochat_runs/base_checkpoints/fr_d6")
    ap.add_argument("--tokenizer-dir", help="[nanochat] dossier du tokenizer, ex. nanochat_runs/tokenizer")
    ap.add_argument("--nanochat-dir", help="[nanochat] clone de nanochat, pour vérifier face au code d'origine")
    ap.add_argument("--dtype", default="keep", choices=["keep", "fp32", "bf16"],
                    help="[nanochat] précision des poids publiés (keep : celle du checkpoint)")
    args = ap.parse_args()

    if args.kind == "llama" and not (args.ckpt and args.tokenizer):
        ap.error("llama : --ckpt et --tokenizer sont obligatoires")
    if args.kind == "nanochat" and not (args.checkpoint_dir and args.tokenizer_dir):
        ap.error("nanochat : --checkpoint-dir et --tokenizer-dir sont obligatoires")

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    repo_id = args.push or args.repo_id or f"Geraldine/{out.name}"

    card, values = publish_llama(args, out) if args.kind == "llama" else publish_nanochat(args, out)
    values.update(repo_id=repo_id, github=GITHUB)
    write_card(out, card, values)
    log(f"dossier prêt : {out} ({size_mb(out):.0f} Mo)")
    if args.push:
        push(out, args.push, private=not args.public)


if __name__ == "__main__":
    main()
