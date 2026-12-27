import argparse, json, torch, torch.nn.functional as F, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from shapely.ops import unary_union
import floorplan as fp

p = argparse.ArgumentParser()
p.add_argument("file"); p.add_argument("--redo", default=""); p.add_argument("--add", default="")
p.add_argument("--remove", default=""); p.add_argument("--type", default="")
p.add_argument("--model", default="/floorplan/best.pt"); p.add_argument("--out", default="edited")
p.add_argument("--n", type=int, default=64)
a = p.parse_args()

d = json.load(open(a.file)); s = d["scale"]; outline = d["outline"]
num = lambda x: {int(v) for v in x.split(",") if v}

redo, remove = num(a.redo), num(a.remove)

bad = [i for i in redo | remove if not 1 <= i <= len(d["rooms"])]

if bad: p.error(f"no room number {bad}")

for item in filter(None, a.type.split(",")):
    i, name = item.split("="); d["rooms"][int(i) - 1][0] = fp.ROOMS.index(name)

# (type, polygon or None if it has to be generated)
plan = [(t, None if i in redo else r) for i, (t, r) in enumerate(d["rooms"], 1) if i not in remove]
plan += [(fp.ROOMS.index(n), None) for n in a.add.split(",") if n]

shell = Polygon(outline).buffer(0)

fixed = unary_union([Polygon(r).buffer(0) for _, r in plan if r])

@torch.no_grad()
def sample_room(m, seq, dev):
    pts = []

    while len(pts) < 60 and len(seq) < fp.MAXLEN:
        logits = m(torch.tensor([seq], device=dev))[0, -1].float() / 0.8
        mask = torch.full_like(logits, float("-inf")); mask[fp.C0:] = 0

        if len(pts) % 2 == 0 and len(pts) >= 8: mask[fp.T0:fp.C0] = 0; mask[fp.EOS] = 0

        top = torch.topk(F.softmax(logits + mask, -1), 20)
        tok = top.indices[torch.multinomial(top.values, 1)].item()

        if tok < fp.C0: break

        seq.append(tok); pts.append(tok - fp.C0)

    return list(zip(pts[0::2], pts[1::2]))

if any(r is None for _, r in plan):
    plan.sort(key=lambda x: x[0])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = fp.LayoutGPT().to(dev).eval()
    m.load_state_dict(torch.load(a.model, map_location=dev)["model"])
    e = {"door": d["door"], "outline": outline, "rooms": [(t, []) for t, _ in plan]}

    cond = fp.to_tokens(e)[0]
    best = None

    for _ in range(a.n):
        seq, rooms, used, gain = list(cond), [], fixed, 0.0
        for t, r in plan:
            seq.append(fp.T0 + t)
 
            if r is None:
                raw = sample_room(m, seq, dev)
 
                if len(raw) < 3: break
 
                free = Polygon(raw).buffer(0).intersection(shell).difference(used)   # never touch kept rooms
                pieces = fp.parts(free)
 
                if not pieces: break
 
                new = max(pieces, key=lambda g: g.area)
 
                if new.area / s**2 < 1.5 or new.interiors: break
 
                gain += new.area - 0.5 * (Polygon(raw).buffer(0).area - new.area)
                used = used.union(new); r = list(new.exterior.coords)[:-1]
 
            else:
                seq += [fp.C0 + min(max(round(v), 0), 255) for c in r for v in c]
 
            rooms.append((t, r))
 
        if len(rooms) == len(plan) and (best is None or gain > best[0]): best = (gain, rooms)
 
    if not best: raise SystemExit("No room for that change. Add a neighbouring room to --redo.") 
    d["rooms"] = best[1]

else:
    d["rooms"] = plan

fig, ax = plt.subplots(figsize=(8, 8)); cmap = plt.get_cmap("Set3")

for i, (t, r) in enumerate(d["rooms"], 1):
    poly = Polygon(r).buffer(0); ax.fill(*zip(*r), color=cmap(t), edgecolor="black", lw=2)
    c = poly.representative_point()
    ax.text(c.x, c.y, f"{i}. {fp.ROOMS[t]}\n{poly.area / s**2:.1f} m²", ha="center", va="center", fontsize=8)

ax.plot(*zip(*(outline + outline[:1])), "k", lw=3); ax.plot(*d["door"], "rs", ms=10)
ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
fig.savefig(a.out + ".png", dpi=150, bbox_inches="tight")

json.dump(d, open(a.out + ".json", "w"))

print("saved", a.out + ".png")