"""Latence de génération (comme generate() du notebook : pas de cache KV, contexte recalculé), batch 1, CPU 4 threads.
Poids aléatoires : seul le temps compte."""
import sys, os, time, runpy, torch, json
torch.set_num_threads(4)
here = os.path.dirname(os.path.abspath(__file__))
src = open(f"{here}/entrainer.py").read().split("data = {")[0]
res = []
for nom, kind, d, L, gauss in [("ref", "reel", 256, 4, False), ("cplx dense", "complexe", 256, 4, False),
                               ("cplx gauss", "complexe", 256, 4, True), ("d200", "reel", 200, 4, False), ("L2", "reel", 256, 2, False)]:
    sys.argv = ["e", nom, kind, str(d), str(L), "4", "1", "0", "-", "-"]
    ns = {"__file__": f"{here}/entrainer.py"}; exec(src, ns)
    torch.manual_seed(0); m = ns["GPT"]().eval()
    for mod in m.modules():
        if hasattr(mod, "gauss"): mod.gauss = gauss
    def fwd(idx):
        x = m.wte(idx) + m.wpe(torch.arange(idx.size(1)))
        for b in m.h: x = b(x)
        return m.lm_head(m.ln_f(x[:, -1:]))
    with torch.no_grad():
        for T in (16, 128):
            idx = torch.randint(0, 8192, (1, T))
            for _ in range(20): fwd(idx)
            ts = []
            for rep in range(5):
                t = time.perf_counter()
                for _ in range(100): fwd(idx)
                ts.append((time.perf_counter() - t) / 100 * 1e3)
            ts.sort(); res.append({"modele": nom, "contexte": T, "ms_par_token_mediane": round(ts[2], 3)})
            print(res[-1], flush=True)
json.dump(res, open(sys.argv[0] if False else "/tmp/exp/latence.json", "w"), indent=1)
