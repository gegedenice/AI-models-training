# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers>=4.45",
#     "huggingface_hub",
#     "numpy",
#     "onnxruntime",
# ]
# ///
"""Faire écrire une histoire au GPT-2 LeCarnet, en local, dans le format de son choix.

    uv run run_gpt2.py --prompt "Il était une fois"
    uv run run_gpt2.py --format bf16 --device cuda
    uv run run_gpt2.py --format onnx-int8 --prompt "Le dragon"

Le script télécharge le modèle depuis le Hub la première fois (pour un dépôt privé, connectez-vous
d'abord avec `hf auth login` ou définissez HF_TOKEN). Formats disponibles :
    fp32, bf16, fp16         safetensors, exécutés avec PyTorch (bf16 : GPU récent ; fp16 : GPU)
    onnx, onnx-int8          ONNX Runtime sur CPU
Les fichiers GGUF du dépôt s'utilisent avec llama.cpp ou Ollama (voir la fiche du modèle).
"""
import argparse
import time

import numpy as np

DEFAULT_REPO = "Geraldine/gpt2-lecarnet-fr"


def sample(logits, temperature, top_k, rng):
    logits = logits.astype(np.float64) / max(temperature, 1e-6)
    if top_k:
        cut = np.sort(logits)[-top_k]
        logits[logits < cut] = -np.inf
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="dépôt Hugging Face, ou dossier local")
    ap.add_argument("--format", default="fp32", choices=["fp32", "bf16", "fp16", "onnx", "onnx-int8"])
    ap.add_argument("--prompt", default="Il était une fois")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="auto", help="auto, cpu ou cuda (formats safetensors)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import os
    local = args.repo if os.path.isdir(args.repo) else snapshot_download(args.repo)
    tok = AutoTokenizer.from_pretrained(local)
    eos = tok.eos_token_id
    ids = tok(args.prompt)["input_ids"]
    t0 = time.perf_counter()

    if args.format.startswith("onnx"):
        import onnxruntime as ort
        path = os.path.join(local, "onnx", "model.onnx" if args.format == "onnx" else "model_int8.onnx")
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        max_len = tok.model_max_length
        rng = np.random.default_rng(args.seed)
        for _ in range(args.max_new_tokens):
            x = np.array([ids[-max_len:]], dtype=np.int64)
            nxt = sample(sess.run(["logits"], {"input_ids": x})[0][0, -1], args.temperature, args.top_k, rng)
            ids.append(nxt)
            if nxt == eos:
                break
        text, device = tok.decode(ids, skip_special_tokens=True), "cpu (ONNX Runtime)"
    else:
        import torch
        from transformers import AutoModelForCausalLM
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.format]
        sub = None if args.format == "fp32" else args.format
        model = AutoModelForCausalLM.from_pretrained(local, subfolder=sub or "", dtype=dtype).to(device).eval()
        torch.manual_seed(args.seed)
        out = model.generate(torch.tensor([ids], device=device), max_new_tokens=args.max_new_tokens, do_sample=True,
                             temperature=args.temperature, top_k=args.top_k, eos_token_id=eos, pad_token_id=eos)
        text = tok.decode(out[0], skip_special_tokens=True)

    elapsed = time.perf_counter() - t0
    print(text)
    print(f"\n[{args.format} sur {device}, {elapsed:.2f} s]")


if __name__ == "__main__":
    main()
