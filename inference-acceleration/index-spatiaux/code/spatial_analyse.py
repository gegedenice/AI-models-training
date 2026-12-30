"""Analogies spatiales pour la sortie anticipee d'un LLM.
Etat apres k couches = un point ; tokens = parcelles (cellules d'argmax W.z) ; couches restantes = erreur de position.
A. dire QUAND s'arreter : distance au bord de la parcelle, ellipse d'erreur, voisins connus, contre confiance usuelle ;
B. dire OU l'on arrive : regression locale par cellule / krigeage, contre lecture lineaire et MLP ;
C. index exact sur la matrice de sortie (filtre par boite puis calcul exact)."""
import json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
T0 = time.time(); log = lambda *a: print(*a, f"[{time.time()-T0:.0f}s]", flush=True)

class Lecture(nn.Module):
    def __init__(s, A, m=4):
        super().__init__(); d = A.shape[1]; s.A = nn.Parameter(A[:d].clone()); s.b = nn.Parameter(A[d].clone())
        s.net = nn.Sequential(nn.Linear(d, m*d), nn.SiLU(), nn.Linear(m*d, d)); nn.init.zeros_(s.net[2].weight); nn.init.zeros_(s.net[2].bias)
    def forward(s, u): return u @ s.A + s.b + s.net(u)

def moindres_carres(X, Y, lam=1e-3):
    X1 = torch.cat([X, torch.ones_like(X[:, :1])], 1); G = (X1.T @ X1).double(); G += torch.diag(lam * G.diagonal() + 1e-9)
    return torch.linalg.solve(G, (X1.T @ Y).double()).float()

def klz(z, q, W):
    s = 0.
    for a, b in zip(z.split(2048), q.split(2048)): p = F.log_softmax(a @ W.T, -1); s += float((p.exp() * (p - F.log_softmax(b @ W.T, -1))).sum())
    return s / len(z)

def ajuste_mlp(X, Z, xv, zv, W, steps, bs=1024, m=4):
    torch.manual_seed(0); A = moindres_carres(X, Z); r = Lecture(A, m).to(X.device); best = (klz(zv, r(xv), W), 0, {k: v.clone() for k, v in r.state_dict().items()})
    o = torch.optim.AdamW(r.parameters(), 1e-3, weight_decay=.1); sc = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=steps)
    for t in range(steps):
        i = torch.randint(0, len(X), (bs,), device=X.device)
        with torch.enable_grad():
            p = F.log_softmax(Z[i] @ W.T, -1); q = F.log_softmax(r(X[i]) @ W.T, -1); l = (p.exp() * (p - q)).sum(-1).mean(); o.zero_grad(); l.backward(); o.step(); sc.step()
        if (t + 1) % max(1, steps // 6) == 0:
            v = klz(zv, r(xv), W)
            if v < best[0]: best = (v, t + 1, {k: v_.clone() for k, v_ in r.state_dict().items()})
    r.load_state_dict(best[2]); return A, r.requires_grad_(False), best[:2]

def kmoyennes(X, C, it=12, n=60000, seed=0):
    g = torch.Generator().manual_seed(seed); S = X[torch.randperm(len(X), generator=g)[:n].to(X.device)]; M = S[:C].clone()
    for _ in range(it):
        a = cellule(S, M); c = torch.bincount(a, minlength=C).float(); N = torch.zeros_like(M).index_add_(0, a, S); ok = c > 0; M[ok] = N[ok] / c[ok, None]
    return M
def cellule(X, M): return torch.cat([torch.cdist(x, M).argmin(1) for x in X.split(8192)])
def voisins(Q, S, K):
    D, I = [], []; s2 = S.pow(2).sum(1)
    for q in Q.split(2048): d, i = (s2 - 2 * q @ S.T).topk(K, 1, largest=False); D.append((d + q.pow(2).sum(1, keepdim=True)).clamp_min(0)); I.append(i)
    return torch.cat(D), torch.cat(I)

def traits(q, W, Sig):               # q : etat final estime. Confiances usuelles et confiances geometriques
    R = {k: [] for k in ("top", "maxp", "marge", "entropie", "distance", "ellipse")}
    for x in q.split(2048):
        z = x @ W.T; p = F.log_softmax(z, -1); v, i = z.topk(10, -1); dw = W[i[:, :1]] - W[i[:, 1:]]; m = v[:, :1] - v[:, 1:]
        R["top"].append(i[:, 0]); R["maxp"].append(p.gather(1, i[:, :1])[:, 0]); R["marge"].append(m[:, 0]); R["entropie"].append((p.exp() * p).sum(-1))
        R["distance"].append((m / dw.norm(dim=-1)).amin(1)); R["ellipse"].append((m / (dw @ Sig * dw).sum(-1).clamp_min(1e-9).sqrt()).amin(1))
    return {k: torch.cat(v) for k, v in R.items()}

def couverture(score, ok, cible):    # part maximale de tokens acceptes avec accord moyen >= cible ; renvoie (couverture, seuil)
    o = np.argsort(-score, kind="stable"); c = np.cumsum(ok[o]) / np.arange(1, len(o) + 1); j = np.nonzero(c >= cible)[0]
    return (0., np.inf) if len(j) == 0 else ((j[-1] + 1) / len(o), score[o[j[-1]]])

def confnet(X, y, xv, yv, steps):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0) + 1e-6; n = nn.Sequential(nn.Linear(X.shape[1], 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, 1)).to(X.device); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.1); best = (9e9, None)
    f = lambda x: torch.cat([n((b - mu) / sd)[:, 0] for b in x.split(16384)])
    for t in range(steps):
        i = torch.randint(0, len(X), (1024,), device=X.device)
        with torch.enable_grad(): l = F.binary_cross_entropy_with_logits(n((X[i] - mu) / sd)[:, 0], y[i]); o.zero_grad(); l.backward(); o.step()
        if (t + 1) % max(1, steps // 12) == 0:
            n.eval(); v = F.binary_cross_entropy_with_logits(f(xv), yv).item(); n.train()
            if v < best[0]: best = (v, {k: q.clone() for k, q in n.state_dict().items()})
    n.load_state_dict(best[1]); n.eval(); n.requires_grad_(False); return f

def analyse(k, U, Z, W, nwin, steps=1200, CIBLES=(.95, .98, .99), K=32):
    """U[s], Z[s] : etats normalises apres k couches et etats finaux (apres norme), par jeu s, fenetres a la suite."""
    out = []; tt = {s: torch.cat([(z @ W.T).argmax(-1) for z in Z[s].split(4096)]) for s in Z}
    A, r, inf = ajuste_mlp(U["fit"], Z["fit"], U["val"], Z["val"], W, steps); q = {s: torch.cat([r(x) for x in U[s].split(16384)]) for s in U}; lin = lambda s: U[s] @ A[:-1] + A[-1]
    acc = lambda qq, s="test": 100 * (torch.cat([(x @ W.T).argmax(-1) for x in qq.split(4096)]) == tt[s]).float().mean().item()
    # B. lecture locale : un ajustement par cellule (regression geographiquement ponderee), puis krigeage simple des residus
    lect = {"lineaire": acc(lin("test")), "mlp": acc(q["test"])}
    for nom, m, n_ in (("mlp, 4 fois plus d'entrainement", 4, 4), ("mlp 4 fois plus large, 4 fois plus d'entrainement", 16, 4)):   # temoins : l'avantage local vient-il d'un MLP trop peu regle ?
        g = ajuste_mlp(U["fit"], Z["fit"], U["val"], Z["val"], W, n_ * steps, m=m)[1]; lect[nom] = acc(torch.cat([g(x) for x in U["test"].split(16384)]))
    for nom, base in (("lineaire", {s: lin(s) for s in ("fit", "val", "test")}), ("mlp", q)):
        for C in (64, 256, 1024):
            M = kmoyennes(U["fit"], C); a = cellule(U["fit"], M); av, at = cellule(U["val"], M), cellule(U["test"], M); best = None; E = Z["fit"] - base["fit"]
            for lam in (.03, .3, 3.):
                qv, qt = base["val"].clone(), base["test"].clone()
                for c in range(C):
                    i = a == c
                    if i.sum() < 32: continue
                    X = U["fit"][i] - M[c]; X1 = torch.cat([X, torch.ones_like(X[:, :1])], 1); G = X1.T @ X1; G = G + lam * (X.pow(2).sum() / X.shape[1]) * torch.eye(len(G), device=G.device); B = torch.linalg.solve(G, X1.T @ E[i])
                    for ass, uu, qq in ((av, U["val"], qv), (at, U["test"], qt)):
                        j = ass == c; y = uu[j] - M[c]; qq[j] += y @ B[:-1] + B[-1]
                v = klz(Z["val"], qv, W)
                if best is None or v < best[0]: best = (v, lam, acc(qt))
            lect[f"{nom} + local {C} cellules"] = best[2]
    # memoire "reliability" coupee en deux : A = points connus, B = melange des criteres
    h = (nwin["rel"] // 2) * (len(U["rel"]) // nwin["rel"]); ok = {s: (torch.cat([(x @ W.T).argmax(-1) for x in q[s].split(4096)]) == tt[s]).float() for s in ("val", "rel", "thr", "test")}
    eA = Z["rel"][:h] - q["rel"][:h]; eA = eA - eA.mean(0); Sig = eA.T @ eA / h; base = {}; full = {}
    SU, Sq = U["rel"][:h], q["rel"][:h]; nE = eA.pow(2).mean(1); y = {"A": ok["rel"][:h], "B": ok["rel"][h:], "val": ok["val"], "thr": ok["thr"], "test": ok["test"]}
    part = lambda D, s: D["rel"][:h] if s == "A" else D["rel"][h:] if s == "B" else D[s]; F_ = {}
    for s in ("A", "val", "B", "thr", "test"):
        t = traits(part(q, s), W, Sig)
        if s in ("B", "thr", "test"):
            D, I = voisins(part(q, s), Sq, K); same = (F_["A"]["top"][I] == t["top"][:, None]).float(); w = torch.exp(-D / D.median(1, keepdim=True).values.clamp_min(1e-6)); t["voisins"] = (w * y["A"][I] * same).sum(1) / w.sum(1); loc = (w * nE[I]).sum(1) / w.sum(1); t["ellipse locale"] = t["ellipse"] / loc.sqrt(); t["dist_vois"] = D[:, 0].sqrt()
            dZ = Z["rel"][:h] - Sq; krig = torch.cat([a + .5 * (b[..., None] * dZ[i]).sum(1) / b.sum(1)[:, None] for a, b, i in zip(part(q, s).split(4096), w.split(4096), I.split(4096))]) if s == "test" else None
            if krig is not None: lect["mlp + krigeage des residus"] = acc(krig)
        F_[s] = t
    us = ("maxp", "marge", "entropie"); X = lambda s: torch.cat([part(U, s), torch.stack([F_[s][c] for c in us], 1)], 1); f = confnet(X("A"), y["A"], X("val"), y["val"], steps)
    for s in ("B", "thr", "test"): F_[s]["petit reseau"] = f(X(s))
    tab = lambda s, cs: np.stack([np.sign(v := F_[s][c].cpu().numpy()) * np.log1p(np.abs(v)) if c in ("marge", "distance", "ellipse", "ellipse locale", "dist_vois") else F_[s][c].cpu().numpy() for c in cs], 1)
    us2 = us + ("petit reseau",); sp = ("distance", "ellipse", "ellipse locale", "voisins", "dist_vois"); S = {s: {c: F_[s][c].cpu().numpy().astype(float) for c in us2 + sp[:4]} for s in ("thr", "test")}
    for nom, cs in (("melange usuel", us2), ("melange usuel + spatial", us2 + sp)):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(tab("B", cs), y["B"].cpu().numpy())
        for s in S: S[s][nom] = m.decision_function(tab(s, cs))
    yt, yh = y["test"].cpu().numpy(), y["thr"].cpu().numpy(); L_ = len(yt) // nwin["test"]; rg = np.random.default_rng(0); bi = [rg.integers(0, nwin["test"], nwin["test"]) for _ in range(300)]; ix = np.arange(len(yt)).reshape(nwin["test"], L_); B_ = {}
    for c in S["test"]:
        for ci in CIBLES:
            _, th = couverture(S["thr"][c], yh, ci); g = S["test"][c] >= th; out.append(dict(k=k, critere=c, cible=ci, couverture=round(100 * float(g.mean()), 2), accord_obtenu=round(100 * float(yt[g].mean()), 2) if g.any() else None, couverture_a_cible=round(100 * float(couverture(S["test"][c], yt, ci)[0]), 2)))
        B_[c] = np.array([100 * couverture(S["test"][c][ix[b].ravel()], yt[ix[b].ravel()], .98)[0] for b in bi])
    ref = max(us2 + ("melange usuel",), key=lambda c: B_[c].mean()); cmp = {c: dict(ref=ref, ecart=round(float((B_[c] - B_[ref]).mean()), 2), ic=np.percentile(B_[c] - B_[ref], [2.5, 97.5]).round(2).tolist()) for c in sp[:4] + ("melange usuel + spatial",)}
    return lect, out, cmp, inf

def index_sortie(Z, W, Cs=(64, 256, 1024), rs=(16, 32, 64, 128)):
    """Part du vocabulaire a calculer exactement pour garantir le meilleur token (filtre par borne, puis raffinement)."""
    res = {}; z = Z[:2000]; best = (z @ W.T).max(1).values; V = len(W)
    for C in Cs:
        if C * 4 > V: continue
        M = kmoyennes(W, C, n=V); a = cellule(W, M); R = torch.zeros(C, device=W.device).scatter_reduce(0, a, (W - M[a]).norm(dim=1), "amax"); n = torch.bincount(a, minlength=C).float(); b = z @ M.T + R * z.norm(dim=1, keepdim=True); res[f"boules, {C} cellules"] = round(100 * float(((b >= best[:, None]) * n).sum(1).mean() / V), 1)
    P = torch.linalg.eigh(W.T @ W)[1].flip(1); Pz = torch.linalg.eigh(z.T @ z)[1].flip(1)
    for nom, Q in (("axes des tokens", P), ("axes des etats", Pz)):
        for r in rs:
            if r >= W.shape[1]: continue
            w1, z1 = W @ Q[:, :r], z @ Q[:, :r]; b = z1 @ w1.T + (z @ Q[:, r:]).norm(dim=1, keepdim=True) * (W @ Q[:, r:]).norm(dim=1); res[f"boite {r} dimensions, {nom}"] = round(100 * float((b >= best[:, None] - 1e-4).float().mean()), 1)
    return res
