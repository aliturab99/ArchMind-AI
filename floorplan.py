import argparse, json, math, os, pickle, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

ROOMS = ["living", "kitchen", "bedroom", "bathroom", "balcony", "storage", "stair", "garden", "parking", "pool"]
PAD, BOS, BND, CNT, GEN, EOS = range(6)
T0 = 6                       # first room-type token
C0 = T0 + len(ROOMS)         # first coordinate token
BINS = 256
VOCAB = C0 + BINS
MAXLEN = 512

def parts(g):
    if g is None or g.is_empty: return []
    
    gs = getattr(g, "geoms", [g])
    return [p for q in gs for p in (parts(q) if hasattr(q, "geoms") else [q]) if p.geom_type == "Polygon" and p.area > 1]

def ring(poly, tol):
    return list(poly.simplify(tol).exterior.coords)[:-1]

# ---------- data preparation ----------
def encode(plan):
    rooms = [(i, p) for i, n in enumerate(ROOMS) for p in parts(plan.get(n))]
    
    if not rooms: return None
    
    w = float(plan.get("wall_depth") or 4.0)
    # outline = closed union of rooms, so interior walls do not leak the answer
    shell = unary_union([p.buffer(w, join_style=2) for _, p in rooms]).buffer(-w, join_style=2)
    
    if not parts(shell): return None
    
    shell = max(parts(shell), key=lambda p: p.area)
    x0, y0, x1, y1 = unary_union([p for _, p in rooms] + [shell]).bounds
    s = (BINS - 1) / max(x1 - x0, y1 - y0)
    
    def q(pts): return [(int(round((x - x0) * s)), int(round((y - y0) * s))) for x, y in pts]
    
    door = plan.get("front_door")
    d = door.centroid if door is not None and not door.is_empty else shell.exterior.interpolate(0)
    
    rooms.sort(key=lambda r: (r[0], r[1].centroid.y, r[1].centroid.x))
    
    return {"id": plan["id"], "door": q([(d.x, d.y)])[0], "outline": q(ring(shell, 2 / s)), "rooms": [(t, q(ring(p, 2 / s))) for t, p in rooms]}

def to_tokens(e):
    flat = lambda pts: [C0 + min(max(v, 0), BINS - 1) for p in pts for v in p]
    cond = [BOS] + flat([e["door"]]) + [BND] + flat(e["outline"]) + [CNT] + [T0 + t for t, _ in e["rooms"]] + [GEN]
    body = []

    for t, pts in e["rooms"]:
        body += [T0 + t] + flat(pts)

    return cond, body + [EOS]

def augment(e):
    k, flip = random.randrange(4), random.random() < 0.5

    def f(p):
        x, y = p
        
        if flip:
            x = BINS - 1 - x
        
        for _ in range(k): x, y = BINS - 1 - y, x

        return (x, y)

    pts = [f(p) for p in e["outline"]] + [f(e["door"])] + [f(p) for _, r in e["rooms"] for p in r]
    mx, my = min(p[0] for p in pts), min(p[1] for p in pts)

    g = lambda p: (f(p)[0] - mx, f(p)[1] - my)

    rooms = [(t, [g(p) for p in r]) for t, r in e["rooms"]]
    rooms.sort(key=lambda r: (r[0], np.mean([p[1] for p in r[1]]), np.mean([p[0] for p in r[1]])))

    return {"id": e["id"], "door": g(e["door"]), "outline": [g(p) for p in e["outline"]], "rooms": rooms}

def prep(a):
    with open(a.pkl, "rb") as f: data = pickle.load(f)

    split = json.load(open(a.split))
    enc = {}

    for p in data:
        e = encode(p)
        if e and sum(map(len, to_tokens(e))) <= MAXLEN: enc[e["id"]] = e

    out = {k: [enc[i] for i in split[k] if i in enc] for k in ["train", "val", "test"]}

    with open(a.data, "wb") as f: pickle.dump(out, f)

    print({k: len(v) for k, v in out.items()})

# ---------- model ----------
class Block(nn.Module):
    def __init__(s, d, h, drop):

        super().__init__(); s.h, s.drop = h, drop

        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(s, x):
        B, L, D = x.shape
        q, k, v = (t.view(B, L, s.h, D // s.h).transpose(1, 2) for t in s.qkv(s.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.drop if s.training else 0.0)
        x = x + s.proj(y.transpose(1, 2).reshape(B, L, D))
        return x + s.mlp(s.n2(x))

class LayoutGPT(nn.Module):

    def __init__(s, d=384, n=8, h=6, drop=0.1):
        super().__init__()
        s.tok, s.pos = nn.Embedding(VOCAB, d), nn.Embedding(MAXLEN, d)
        s.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(n)])
        s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, VOCAB, bias=False)
        for m in s.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
        s.head.weight = s.tok.weight

    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.size(1), device=x.device))
        for b in s.blocks: h = b(h)
        return s.head(s.norm(h))

def batch(items, aug, dev):
    seqs = [to_tokens(augment(e) if aug else e) for e in items]

    L = max(len(c) + len(b) for c, b in seqs)

    x = torch.full((len(seqs), L), PAD); y = torch.full((len(seqs), L), -100)

    for i, (c, b) in enumerate(seqs):
        s = c + b
        x[i, :len(s)] = torch.tensor(s)
        y[i, len(c):len(s)] = torch.tensor(b)        # loss only on generated rooms

    return x[:, :-1].to(dev), y[:, 1:].to(dev)

# ---------- training ----------
def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = pickle.load(open(a.data, "rb")); os.makedirs(a.out, exist_ok=True)
    m = LayoutGPT().to(dev); print(f"{sum(p.numel() for p in m.parameters())/1e6:.1f}M params on {dev}")
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    amp = dev == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, last = 0, 1e9, f"{a.out}/last.pt"

    if os.path.exists(last):
        ck = torch.load(last, map_location=dev)
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["step"], ck["best"]; print("resumed at step", start)

    def loss_of(items, aug):
        x, y = batch(items, aug, dev)

        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            return F.cross_entropy(m(x).reshape(-1, VOCAB), y.reshape(-1))

    t = time.time()

    for step in range(start, a.steps):
        warm = min(1, (step + 1) / 1000)

        for g in opt.param_groups:
            g["lr"] = a.lr * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        loss = loss_of(random.sample(d["train"], a.bs), True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)

        nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update()

        if step % 100 == 0: print(f"step {step} loss {loss.item():.3f} ({time.time()-t:.0f}s)", flush=True)

        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            m.eval()

            with torch.no_grad():
                v = float(np.mean([loss_of(d["val"][i:i+a.bs], False).item() for i in range(0, min(len(d["val"]), 640), a.bs)]))

            m.train()
            better = v < best; best = min(best, v)
            ck = {"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step + 1, "best": best}
            torch.save(ck, last)

            if better: torch.save({"model": ck["model"]}, f"{a.out}/best.pt")

            print(f"val {v:.3f} (best {best:.3f})")

# ---------- generation ----------
@torch.no_grad()
def generate(m, e, types, n, temp, dev):
    """Grammar-constrained sampling: room types/counts are forced, the model chooses the shapes."""
    cond, _ = to_tokens({**e, "rooms": [(t, []) for t in types]})
    results = []
    for _ in range(n):
        seq, rooms, ok = list(cond), [], True

        for i, t in enumerate(types):
            seq.append(T0 + t); pts = []
            following = T0 + types[i + 1] if i + 1 < len(types) else EOS

            while len(seq) < MAXLEN - 1:
                logits = m(torch.tensor([seq], device=dev))[0, -1].float() / temp
                mask = torch.full_like(logits, float("-inf"))
                mask[C0:] = 0

                if len(pts) % 2 == 0 and len(pts) >= 8: mask[following] = 0

                if len(pts) >= 60: mask[C0:] = float("-inf"); mask[following] = 0

                p = F.softmax(logits + mask, -1)
                top = torch.topk(p, 20)
                tok = top.indices[torch.multinomial(top.values, 1)].item()

                if tok < C0: break
                seq.append(tok); pts.append(tok - C0)

            if len(pts) < 8: ok = False; break
            rooms.append((t, list(zip(pts[0::2], pts[1::2]))))

        if ok: results.append(rooms)

    return results

def score(rooms, outline):
    shell = Polygon(outline).buffer(0)
    polys = [Polygon(r).buffer(0) for _, r in rooms]
    u = unary_union(polys)
    cov = u.intersection(shell).area / shell.area
    out = u.difference(shell).area / shell.area
    overlap = (sum(p.area for p in polys) - u.area) / shell.area

    return {"coverage": cov, "overlap": overlap, "outside": out, "score": cov - overlap - out}

def draw(e, rooms, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7)); cmap = plt.get_cmap("Set3")

    for t, r in rooms:
        ax.fill(*zip(*r), color=cmap(t), edgecolor="black", lw=2, alpha=0.85)
        c = Polygon(r).buffer(0).representative_point()
        ax.text(c.x, c.y, ROOMS[t], ha="center", fontsize=8)

    ax.plot(*zip(*(e["outline"] + e["outline"][:1])), "k", lw=3)
    ax.plot(*e["door"], "rs", ms=10); ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)

def sample(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    e = pickle.load(open(a.data, "rb"))["test"][a.index]
    m = LayoutGPT().to(dev).eval()
    m.load_state_dict(torch.load(f"{a.out}/best.pt", map_location=dev)["model"])

    if a.rooms:
        c = {k: int(v) for k, v in (x.split("=") for x in a.rooms.split(","))}
        types = [i for i, n in enumerate(ROOMS) for _ in range(c.get(n, 0))]

    else:
        types = [t for t, _ in e["rooms"]]

    cands = generate(m, e, types, a.n, a.temp, dev)

    if not cands: raise SystemExit("No valid sample. Train longer or raise --n.")

    best = max(cands, key=lambda r: score(r, e["outline"])["score"])
    print(score(best, e["outline"]))

    draw(e, best, f"{a.out}/generated.png"); draw(e, e["rooms"], f"{a.out}/real.png")

    json.dump([{"type": ROOMS[t], "polygon": r} for t, r in best], open(f"{a.out}/generated.json", "w"))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["prep", "train", "sample"])

    p.add_argument("--pkl", default="ResPlan.pkl"); p.add_argument("--split", default="split.json")
    p.add_argument("--data", default="plans.pkl"); p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=40000); p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4); p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--index", type=int, default=0); p.add_argument("--rooms", default="")
    p.add_argument("--n", type=int, default=8); p.add_argument("--temp", type=float, default=0.8)

    a = p.parse_args(); {"prep": prep, "train": train, "sample": sample}[a.cmd](a)
