# """Floor plans from your own requirements. Keep next to floorplan.py.
# python design.py --width 10 --depth 12 --door bottom:0.5 --rooms bedroom=2,bathroom=2,kitchen=1,living=1
# """
# import argparse, torch, matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from shapely.geometry import Polygon
# import floorplan as fp

# p = argparse.ArgumentParser()
# p.add_argument("--width", type=float, help="metres")
# p.add_argument("--depth", type=float, help="metres")
# p.add_argument("--outline", help='for other shapes, corners in metres: "0,0 10,0 10,8 6,8 6,12 0,12"')
# p.add_argument("--door", default="bottom:0.5", help="side:position, e.g. left:0.3")
# p.add_argument("--rooms", required=True)
# p.add_argument("--model", default="/floorplan/best.pt")
# p.add_argument("--n", type=int, default=32)
# p.add_argument("--keep", type=int, default=4)
# p.add_argument("--temp", type=float, default=0.8)
# a = p.parse_args()

# if a.outline:
#     pts = [tuple(map(float, c.split(","))) for c in a.outline.split()]
# elif a.width and a.depth:
#     pts = [(0, 0), (a.width, 0), (a.width, a.depth), (0, a.depth)]
# else:
#     p.error("give --width and --depth, or --outline")

# x0, y0 = min(x for x, _ in pts), min(y for _, y in pts)
# W, H = max(x for x, _ in pts) - x0, max(y for _, y in pts) - y0
# s = 255 / max(W, H)                      # same 0..255 grid as training
# q = lambda x, y: (round((x - x0) * s), round((y - y0) * s))
# side, t = a.door.split(":"); t = float(t)
# door = {"top": (x0 + t * W, y0), "bottom": (x0 + t * W, y0 + H),
#         "left": (x0, y0 + t * H), "right": (x0 + W, y0 + t * H)}[side]
# e = {"id": 0, "door": q(*door), "outline": [q(*c) for c in pts], "rooms": []}

# want = {k.strip(): int(v) for k, v in (x.split("=") for x in a.rooms.split(","))}
# unknown = set(want) - set(fp.ROOMS)
# if unknown: p.error(f"unknown room types {unknown}; choose from {fp.ROOMS}")
# types = [i for i, n in enumerate(fp.ROOMS) for _ in range(want.get(n, 0))]

# dev = "cuda" if torch.cuda.is_available() else "cpu"
# m = fp.LayoutGPT().to(dev).eval()
# m.load_state_dict(torch.load(a.model, map_location=dev)["model"])
# cands = fp.generate(m, e, types, a.n, a.temp, dev)
# # drop layouts where any requested room is collapsed or under 1 m²
# cands = [r for r in cands if all(Polygon(pts_).buffer(0).area / s**2 >= 1.0 for _, pts_ in r)]
# cands.sort(key=lambda r: fp.score(r, e["outline"])["score"], reverse=True)
# if not cands: raise SystemExit("No valid layout. Try again or change the room list.")

# cmap = plt.get_cmap("Set3")
# for k, rooms in enumerate(cands[:a.keep], 1):
#     fig, ax = plt.subplots(figsize=(8, 8))
#     for t_, r in rooms:
#         ax.fill(*zip(*r), color=cmap(t_), edgecolor="black", lw=2, alpha=0.85)
#         poly = Polygon(r).buffer(0)
#         c = poly.representative_point()
#         ax.text(c.x, c.y, f"{fp.ROOMS[t_]}\n{poly.area / s**2:.1f} m²", ha="center", va="center", fontsize=8)
#     ax.plot(*zip(*(e["outline"] + e["outline"][:1])), "k", lw=3)
#     ax.plot(*e["door"], "rs", ms=10)
#     sc = fp.score(rooms, e["outline"])
#     ax.set_title(f"{W:g} x {H:g} m | coverage {sc['coverage']:.0%}, overlap {sc['overlap']:.0%}")
#     ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
#     fig.savefig(f"design_{k}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
#     print(f"design_{k}.png", {n: round(float(v), 3) for n, v in sc.items()})

import os
import argparse, json, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
import floorplan as fp

p = argparse.ArgumentParser()
p.add_argument("--width", type=float, help="metres")
p.add_argument("--depth", type=float, help="metres")
p.add_argument("--outline", help='for other shapes, corners in metres: "0,0 10,0 10,8 6,8 6,12 0,12"')
p.add_argument("--door", default="bottom:0.5", help="side:position, e.g. left:0.3")
p.add_argument("--rooms", required=True)
p.add_argument("--model", default="/floorplan/best.pt")
p.add_argument("--n", type=int, default=32)
p.add_argument("--keep", type=int, default=4)
p.add_argument("--temp", type=float, default=0.8)
a = p.parse_args()

if a.outline:
    pts = [tuple(map(float, c.split(","))) for c in a.outline.split()]
elif a.width and a.depth:
    pts = [(0, 0), (a.width, 0), (a.width, a.depth), (0, a.depth)]
else:
    p.error("give --width and --depth, or --outline")

x0, y0 = min(x for x, _ in pts), min(y for _, y in pts)

W, H = max(x for x, _ in pts) - x0, max(y for _, y in pts) - y0

s = 255 / max(W, H)                      # same 0..255 grid as training

q = lambda x, y: (round((x - x0) * s), round((y - y0) * s))

side, t = a.door.split(":"); t = float(t)

door = {"top": (x0 + t * W, y0), "bottom": (x0 + t * W, y0 + H), "left": (x0, y0 + t * H), "right": (x0 + W, y0 + t * H)}[side]

e = {"id": 0, "door": q(*door), "outline": [q(*c) for c in pts], "rooms": []}

want = {k.strip(): int(v) for k, v in (x.split("=") for x in a.rooms.split(","))}
unknown = set(want) - set(fp.ROOMS)

if unknown: p.error(f"unknown room types {unknown}; choose from {fp.ROOMS}")

types = [i for i, n in enumerate(fp.ROOMS) for _ in range(want.get(n, 0))]

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = fp.LayoutGPT().to(dev).eval()

m.load_state_dict(torch.load(a.model, map_location=dev)["model"])

cands = fp.generate(m, e, types, a.n, a.temp, dev)
# drop layouts where any requested room is collapsed or under 1 m²
cands = [r for r in cands if all(Polygon(pts_).buffer(0).area / s**2 >= 1.0 for _, pts_ in r)]
cands.sort(key=lambda r: fp.score(r, e["outline"])["score"], reverse=True)

if not cands: raise SystemExit("No valid layout. Try again or change the room list.")

cmap = plt.get_cmap("Set3")

for k, rooms in enumerate(cands[:a.keep], 1):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    for num, (t_, r) in enumerate(rooms, 1):
        ax.fill(*zip(*r), color=cmap(t_), edgecolor="black", lw=2, alpha=0.85)
        poly = Polygon(r).buffer(0)
        c = poly.representative_point()
        ax.text(c.x, c.y, f"{num}. {fp.ROOMS[t_]}\n{poly.area / s**2:.1f} m²", ha="center", va="center", fontsize=8)
    
    ax.plot(*zip(*(e["outline"] + e["outline"][:1])), "k", lw=3)
    ax.plot(*e["door"], "rs", ms=10)
    sc = fp.score(rooms, e["outline"])
    ax.set_title(f"{W:g} x {H:g} m | coverage {sc['coverage']:.0%}, overlap {sc['overlap']:.0%}")
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")

    os.makedirs("outputs", exist_ok=True)
    
    with open(f"outputs/design_{k}.json", "w") as f:
        json.dump({"outline": e["outline"], "door": e["door"], "scale": s, "rooms": rooms}, f)
    
    fig.savefig(f"outputs/design_{k}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    
    print(f"outputs/design_{k}.png", {n: round(float(v), 3) for n, v in sc.items()})