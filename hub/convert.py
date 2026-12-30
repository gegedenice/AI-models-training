# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers>=4.45",
#     "safetensors",
#     "tokenizers",
#     "huggingface_hub",
#     "numpy",
#     "onnx",
#     "onnxruntime",
#     "onnxscript",
#     "gguf",
# ]
# ///
"""Convertit un modèle entraîné dans un notebook du dépôt en dépôt Hugging Face prêt à publier.

Pour un checkpoint `ckpt_*.pt` produit par un notebook, le script :
  1. convertit les poids au format Hugging Face standard quand l'architecture le permet (GPT-2, Llama) ;
  2. vérifie que le modèle converti donne les mêmes logits que l'original ;
  3. écrit les variantes FP32 (racine), BF16 et FP16 (sous-dossiers) en safetensors ;
  4. exporte en ONNX (FP32 et INT8) pour ONNX Runtime ;
  5. exporte en GGUF (F16, Q8_0, Q4_K_M) pour llama.cpp / Ollama, si un dossier llama.cpp est fourni ;
  6. mesure chaque format (taille, perplexité sur un texte de validation, vitesse sur CPU) ;
  7. écrit la fiche README.md du modèle, et peut publier le tout sur le Hub (`--push`).

Lancement direct depuis GitHub (attention : l'URL « raw », pas celle de la page /blob/) :
    uv run https://raw.githubusercontent.com/gegedenice/AI-models-training/main/hub/convert.py gpt2 --ckpt ...

Exemple, depuis le dossier decoder-from-scratch/ :
    python ../hub/convert.py gpt2 --ckpt ckpt_gpt2_lecarnet_gpu.pt \
        --tokenizer tokenizer_lecarnet_8192.json --eval-file eval_lecarnet.txt \
        --out hf_export/gpt2-lecarnet-fr --push Geraldine/gpt2-lecarnet-fr

Les étapes optionnelles se désactivent avec --no-onnx, --no-gguf, --no-bench.
"""
import argparse
import json
import math
import os
import shutil
import string
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HUB_DIR = Path(__file__).resolve().parent
GITHUB = "https://github.com/gegedenice/AI-models-training"
RAW = "https://raw.githubusercontent.com/gegedenice/AI-models-training/main/hub"


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def log(msg):
    print(f"[convert] {msg}", flush=True)


def hub_file(relpath):
    """Contenu d'un fichier du dossier hub/ : lu sur le disque si le script tourne depuis le dépôt,
    sinon téléchargé depuis GitHub (cas de `uv run <url>/convert.py`, où le script est seul dans /tmp)."""
    local = HUB_DIR / relpath
    if local.exists():
        return local.read_text(encoding="utf-8")
    from urllib.request import urlopen
    with urlopen(f"{RAW}/{relpath}") as resp:
        return resp.read().decode("utf-8")


def size_mb(path):
    path = Path(path)
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.float() for k, v in ckpt["model"].items()}
    return ckpt, sd


def hf_tokenizer(tokenizer_file, eos="<|endoftext|>", model_max_length=None):
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file), eos_token=eos, bos_token=eos,
                                  unk_token=None, pad_token=eos)
    if model_max_length:
        tok.model_max_length = model_max_length
    return tok


# ---------------------------------------------------------------------------
# GPT-2 (decoder-from-scratch/01)
# ---------------------------------------------------------------------------
def gpt2_reference_logits(sd, cfg, idx):
    """Passe avant du GPT du notebook, écrite directement à partir des poids (sert de référence)."""
    T = idx.shape[1]
    C, nh = cfg["n_embd"], cfg["n_head"]
    x = sd["transformer.wte.weight"][idx] + sd["transformer.wpe.weight"][:T]
    for i in range(cfg["n_layer"]):
        p = f"transformer.h.{i}."
        h = F.layer_norm(x, (C,), sd[p + "ln1.weight"], sd[p + "ln1.bias"], 1e-5)
        q, k, v = F.linear(h, sd[p + "attn.c_attn.weight"], sd[p + "attn.c_attn.bias"]).split(C, dim=2)
        q, k, v = (t.view(1, T, nh, C // nh).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, T, C)
        x = x + F.linear(y, sd[p + "attn.c_proj.weight"], sd[p + "attn.c_proj.bias"])
        h = F.layer_norm(x, (C,), sd[p + "ln2.weight"], sd[p + "ln2.bias"], 1e-5)
        h = F.gelu(F.linear(h, sd[p + "mlp.c_fc.weight"], sd[p + "mlp.c_fc.bias"]))
        x = x + F.linear(h, sd[p + "mlp.c_proj.weight"], sd[p + "mlp.c_proj.bias"])
    x = F.layer_norm(x, (C,), sd["transformer.ln_f.weight"], sd["transformer.ln_f.bias"], 1e-5)
    return x @ sd["transformer.wte.weight"].T


def convert_gpt2(sd, cfg, eos_id):
    """Notre GPT est exactement l'architecture GPT-2 : on renomme les poids, et on transpose les matrices
    (Hugging Face stocke les couches linéaires de GPT-2 dans des modules Conv1D, de forme (entrée, sortie))."""
    from transformers import GPT2Config, GPT2LMHeadModel
    hf_cfg = GPT2Config(
        vocab_size=cfg["vocab_size"], n_positions=cfg["block_size"], n_embd=cfg["n_embd"],
        n_layer=cfg["n_layer"], n_head=cfg["n_head"],
        activation_function="gelu",          # nn.GELU() exacte (et non l'approximation tanh de GPT-2)
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, layer_norm_epsilon=1e-5,
        bos_token_id=eos_id, eos_token_id=eos_id, tie_word_embeddings=True,
    )
    hf_cfg.n_ctx = cfg["block_size"]         # ancien nom de n_positions, encore lu par llama.cpp
    model = GPT2LMHeadModel(hf_cfg)
    new = {"transformer.wte.weight": sd["transformer.wte.weight"],
           "transformer.wpe.weight": sd["transformer.wpe.weight"],
           "transformer.ln_f.weight": sd["transformer.ln_f.weight"],
           "transformer.ln_f.bias": sd["transformer.ln_f.bias"]}
    for i in range(cfg["n_layer"]):
        p = f"transformer.h.{i}."
        for ours, theirs in [("ln1", "ln_1"), ("ln2", "ln_2")]:
            new[p + theirs + ".weight"] = sd[p + ours + ".weight"]
            new[p + theirs + ".bias"] = sd[p + ours + ".bias"]
        for name in ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]:
            new[p + name + ".weight"] = sd[p + name + ".weight"].T.contiguous()   # Linear -> Conv1D
            new[p + name + ".bias"] = sd[p + name + ".bias"]
    missing, unexpected = model.load_state_dict(new, strict=False)
    missing = [m for m in missing if not m.endswith("attn.bias") and m != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    model.tie_weights()
    return model.eval()


# ---------------------------------------------------------------------------
# Étapes communes
# ---------------------------------------------------------------------------
def check_same_logits(ref_fn, hf_model, vocab_size, block_size):
    torch.manual_seed(0)
    idx = torch.randint(0, vocab_size, (1, min(64, block_size)))
    with torch.no_grad():
        ref = ref_fn(idx)
        out = hf_model(idx).logits
    err = (ref - out).abs().max().item()
    log(f"vérification : écart maximal des logits original / converti = {err:.2e}")
    assert err < 1e-3, "la conversion ne reproduit pas le modèle d'origine"
    return err


def save_safetensors_variants(model, tokenizer, out):
    variants = {}
    for name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        target = out if name == "fp32" else out / name
        m = model.to(dtype)
        m.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
        variants[name] = target
        log(f"{name:5} -> {target.relative_to(out.parent)}")
    model.to(torch.float32)
    return variants


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits


def export_onnx(model, out, vocab_size):
    """Export ONNX simple : entrée input_ids, sortie logits (pas de cache, suffisant pour de petits modèles)."""
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    path = onnx_dir / "model.onnx"
    dummy = torch.randint(0, vocab_size, (1, 16))
    wrapper = _LogitsOnly(model.float().eval())
    try:
        torch.onnx.export(wrapper, (dummy,), str(path), input_names=["input_ids"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "logits": {0: "batch", 1: "sequence"}},
                          opset_version=17, dynamo=False)
    except (TypeError, RuntimeError, ImportError):
        batch, seq = torch.export.Dim("batch"), torch.export.Dim("sequence", min=2)
        torch.onnx.export(wrapper, (dummy,), str(path), input_names=["input_ids"], output_names=["logits"],
                          dynamic_shapes={"input_ids": {0: batch, 1: seq}}, dynamo=True, external_data=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q_path = onnx_dir / "model_int8.onnx"
    quantize_dynamic(str(path), str(q_path), weight_type=QuantType.QInt8)
    log(f"onnx  -> {path.name} ({size_mb(path):.1f} Mo), {q_path.name} ({size_mb(q_path):.1f} Mo)")
    return {"onnx-fp32": path, "onnx-int8": q_path}


GGUF_PATCH = """
import sys
sys.path.insert(0, {llama_cpp!r} + "/gguf-py")          # la bibliothèque gguf livrée avec ce llama.cpp
sys.path.insert(0, {llama_cpp!r})
import convert_hf_to_gguf as c
try:
    from conversion.base import TextModel                # versions récentes de llama.cpp
except ImportError:
    TextModel = c.TextModel                              # versions plus anciennes
# Notre tokenizer BPE a été entraîné dans ce dépôt : llama.cpp ne reconnaît pas son empreinte.
# Son pré-découpage (ByteLevel) est celui de GPT-2, on le déclare donc comme tel.
TextModel.get_vocab_base_pre = lambda self, tokenizer: "gpt-2"
sys.argv = ["convert_hf_to_gguf.py"] + {args!r}
c.main()
"""


def export_gguf(hf_dir, out, llama_cpp):
    llama_cpp = Path(llama_cpp).resolve()
    script = llama_cpp / "convert_hf_to_gguf.py"
    if not script.exists():
        log(f"GGUF ignoré : {script} introuvable")
        return {}
    gguf_dir = out / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for outtype in ["f16", "q8_0"]:
        target = gguf_dir / f"model-{outtype}.gguf"
        code = GGUF_PATCH.format(llama_cpp=str(llama_cpp), args=[str(hf_dir), "--outtype", outtype, "--outfile", str(target)])
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if r.returncode != 0:
            log(f"GGUF {outtype} : échec\n{r.stderr[-1500:]}")
            return files
        files[f"gguf-{outtype}"] = target
    quantize = next((p for p in [llama_cpp / "build/bin/llama-quantize", llama_cpp / "llama-quantize"] if p.exists()), None)
    if quantize is not None:
        target = gguf_dir / "model-q4_k_m.gguf"
        r = subprocess.run([str(quantize), str(files["gguf-f16"]), str(target), "Q4_K_M"], capture_output=True, text=True)
        if r.returncode == 0:
            files["gguf-q4_k_m"] = target
        else:
            log(f"GGUF Q4_K_M : échec\n{r.stderr[-800:]}")
    else:
        log("GGUF Q4_K_M ignoré : llama-quantize n'est pas compilé (cmake --build build --target llama-quantize)")
    log("gguf  -> " + ", ".join(f"{p.name} ({size_mb(p):.1f} Mo)" for p in files.values()))
    return files


# ---------------------------------------------------------------------------
# Mesures
# ---------------------------------------------------------------------------
def eval_chunks(tokenizer, eval_file, block_size, max_tokens=20_000):
    text = Path(eval_file).read_text(encoding="utf-8")
    ids = tokenizer.backend_tokenizer.encode(text).ids[:max_tokens]      # sans avertissement de longueur
    n = (len(ids) - 1) // block_size
    return [ids[i * block_size: (i + 1) * block_size + 1] for i in range(n)]


def perplexity(logits_fn, chunks):
    nll, count = 0.0, 0
    for c in chunks:
        x = np.array([c[:-1]], dtype=np.int64)
        logits = torch.as_tensor(np.asarray(logits_fn(x), dtype=np.float32))[0]
        nll += F.cross_entropy(logits, torch.as_tensor(c[1:]), reduction="sum").item()
        count += len(c) - 1
    return math.exp(nll / count)


def speed(logits_fn, block_size, repeat=10):
    x = np.random.randint(0, 100, (1, block_size)).astype(np.int64)
    logits_fn(x)
    t0 = time.perf_counter()
    for _ in range(repeat):
        logits_fn(x)
    return repeat * block_size / (time.perf_counter() - t0)


def benchmark(variants, onnx_files, gguf_files, tokenizer, eval_file, block_size, model_cls, llama_cpp):
    rows = []
    chunks = eval_chunks(tokenizer, eval_file, block_size) if eval_file else []
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    for name, folder in variants.items():
        weights = folder / "model.safetensors"
        try:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]
            m = model_cls.from_pretrained(folder, dtype=dtype).eval()

            def fn(x, m=m):
                with torch.no_grad():
                    return m(torch.as_tensor(x)).logits.float().numpy()
            rows.append(dict(format=name, fichier=f"{folder.name if name != 'fp32' else '.'}/model.safetensors",
                             taille_mo=size_mb(weights), perplexite=perplexity(fn, chunks) if chunks else None,
                             tokens_s=speed(fn, block_size)))
        except Exception as e:  # par exemple FP16 non pris en charge sur ce CPU
            rows.append(dict(format=name, fichier=f"{name}/model.safetensors", taille_mo=size_mb(weights),
                             perplexite=None, tokens_s=None, note=f"non mesuré sur CPU ({type(e).__name__})"))
    if onnx_files:
        import onnxruntime as ort
        for name, path in onnx_files.items():
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

            def fn(x, sess=sess):
                return sess.run(["logits"], {"input_ids": x})[0]
            rows.append(dict(format=name, fichier=f"onnx/{path.name}", taille_mo=size_mb(path),
                             perplexite=perplexity(fn, chunks) if chunks else None, tokens_s=speed(fn, block_size)))
    perp_bin = next((p for p in [Path(llama_cpp or "") / "build/bin/llama-perplexity"] if llama_cpp and p.exists()), None)
    for name, path in gguf_files.items():
        row = dict(format=name, fichier=f"gguf/{path.name}", taille_mo=size_mb(path), perplexite=None, tokens_s=None)
        if perp_bin is not None and eval_file:
            r = subprocess.run([str(perp_bin), "-m", str(path), "-f", str(eval_file), "-c", str(block_size),
                                "-b", str(block_size), "--chunks", str(max(1, len(chunks))), "-t", str(max(1, os.cpu_count() // 2))],
                               capture_output=True, text=True)
            txt = r.stdout + r.stderr
            for line in txt.splitlines():
                if "Final estimate: PPL" in line:
                    row["perplexite"] = float(line.split("PPL =")[1].split()[0])
            row["note"] = "llama-perplexity"
        rows.append(row)
    return rows


def bench_table(rows):
    lines = ["| Format | Fichier | Taille | Perplexité | Vitesse CPU (tokens/s) |", "|---|---|---|---|---|"]
    for r in rows:
        ppl = f"{r['perplexite']:.2f}" if r.get("perplexite") else "—"
        spd = f"{r['tokens_s']:,.0f}".replace(",", " ") if r.get("tokens_s") else "—"
        note = f" ({r['note']})" if r.get("note") else ""
        lines.append(f"| {r['format']} | `{r['fichier']}` | {r['taille_mo']:.1f} Mo | {ppl}{note} | {spd} |")
    if any(r["format"].startswith("gguf") for r in rows):
        lines.append("\nPour les fichiers GGUF, la perplexité est mesurée par l'outil `llama-perplexity` de llama.cpp, "
                     "et la vitesse n'est pas mesurée ici (utiliser `llama-bench`).")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fiche du modèle
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
KINDS = {
    "gpt2": dict(card="gpt2.md", run_script="run_gpt2.py"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=sorted(KINDS), help="famille du modèle")
    ap.add_argument("--ckpt", required=True, help="checkpoint .pt produit par le notebook")
    ap.add_argument("--tokenizer", required=True, help="fichier tokenizer .json du notebook")
    ap.add_argument("--out", required=True, help="dossier de sortie (le futur dépôt Hugging Face)")
    ap.add_argument("--eval-file", help="texte de validation pour mesurer la perplexité de chaque format")
    ap.add_argument("--repo-id", default=None, help="nom du dépôt, utilisé dans la fiche (ex. Geraldine/gpt2-lecarnet-fr)")
    ap.add_argument("--push", metavar="REPO_ID", help="publier le dossier sur le Hub après conversion")
    ap.add_argument("--public", action="store_true", help="dépôt public (par défaut : privé)")
    ap.add_argument("--llama-cpp", help="dossier d'un clone de llama.cpp, pour l'export GGUF")
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--no-gguf", action="store_true")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    repo_id = args.push or args.repo_id or f"Geraldine/{out.name}"

    ckpt, sd = load_checkpoint(args.ckpt)
    cfg = ckpt["config"]
    log(f"checkpoint {args.ckpt} : step {ckpt.get('step')}, perte de validation {ckpt.get('val_loss', float('nan')):.4f}")

    if args.kind == "gpt2":
        from transformers import GPT2LMHeadModel as model_cls
        tokenizer = hf_tokenizer(args.tokenizer, model_max_length=cfg["block_size"])
        eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        model = convert_gpt2(sd, cfg, eos_id)
        err = check_same_logits(lambda idx: gpt2_reference_logits(sd, cfg, idx), model, cfg["vocab_size"], cfg["block_size"])
        n_params = sum(p.numel() for p in model.parameters())
        model.generation_config.eos_token_id = eos_id
        model.generation_config.pad_token_id = eos_id

    variants = save_safetensors_variants(model, tokenizer, out)
    onnx_files = {} if args.no_onnx else export_onnx(model, out, cfg["vocab_size"])
    gguf_files = {} if (args.no_gguf or not args.llama_cpp) else export_gguf(out, out, args.llama_cpp)
    if not args.llama_cpp and not args.no_gguf:
        log("GGUF ignoré : passez --llama-cpp <dossier llama.cpp> pour l'activer")

    rows = [] if args.no_bench else benchmark(variants, onnx_files, gguf_files, tokenizer, args.eval_file,
                                              cfg["block_size"], model_cls, args.llama_cpp)
    if rows:
        (out / "formats.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(bench_table(rows))

    run_script = KINDS[args.kind]["run_script"]
    (out / run_script).write_text(hub_file(run_script), encoding="utf-8")
    values = dict(
        repo_id=repo_id, github=GITHUB, n_params_m=f"{n_params / 1e6:.1f}",
        n_layer=cfg["n_layer"], n_head=cfg["n_head"], n_embd=cfg["n_embd"], block_size=cfg["block_size"],
        vocab_size=cfg["vocab_size"], step=ckpt.get("step", "?"), val_loss=f"{ckpt.get('val_loss', float('nan')):.3f}",
        val_ppl=f"{math.exp(ckpt.get('val_loss', float('nan'))):.1f}", check_err=f"{err:.1e}",
        formats_table=bench_table(rows) if rows else "(mesures non effectuées)",
        gguf_note="" if gguf_files else "\n> Les fichiers GGUF n'ont pas été produits pour ce dépôt.\n",
    )
    write_card(out, KINDS[args.kind]["card"], values)
    log(f"dossier prêt : {out} ({size_mb(out):.0f} Mo)")

    if args.push:
        push(out, args.push, private=not args.public)


if __name__ == "__main__":
    main()
