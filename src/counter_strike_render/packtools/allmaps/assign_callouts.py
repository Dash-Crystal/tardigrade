"""Assign each replay to a map: callouts vs each map's .nav place strings, plus
overview-square fill. Writes assign.json."""
import json, re, glob, os
from collections import Counter

nav = {m: ({"strings": d["names"], "size": 99999} if d.get("names") else None) for m, d in json.load(open("ent_places.json")).items()}
fits = {r["id"]: r for r in json.load(open("map_fits.json"))}
f2 = {r["id"]: r for r in json.load(open("map_fits2.json"))}

cal = {}
for p in glob.glob("overviews/*.txt"):
    t = open(p, errors="replace").read()
    g = lambda k: float(re.search(rf'"{k}"\s+"?(-?[\d.]+)', t).group(1))
    cal[os.path.basename(p)[:-4]] = (g("pos_x"), g("scale"), g("pos_y"))

def fill(bbox, m):
    if m not in cal:
        return None
    px, sc, py = cal[m]
    x0, x1, y0, y1 = px, px + 1024 * sc, py - 1024 * sc, py
    bx0, bx1, by0, by1 = bbox
    slack = min(bx0 - x0, x1 - bx1, by0 - y0, y1 - by1)
    return round(slack), round(((bx1 - bx0) * (by1 - by0)) / ((x1 - x0) * (y1 - y0)), 3)

maps = [m for m, d in nav.items() if d and d["size"] > 10000]
out = []
for rid in sorted(f2):
    locs = [l for l in f2[rid]["locs"] if l]
    sc = []
    for m in maps:
        s = set(nav[m]["strings"])
        hit = sum(l in s for l in locs)
        sc.append((hit / max(1, len(locs)), hit, m))
    sc.sort(reverse=True)
    best, second = sc[0], sc[1]
    bbox = fits[rid]["bbox"]
    out.append({"id": rid, "ticks": f2[rid]["ticks"], "n_locs": len(locs),
                "best": best[2], "best_frac": round(best[0], 3), "best_hits": best[1],
                "second": second[2], "second_frac": round(second[0], 3),
                "fill_best": fill(bbox, best[2]), "bbox": bbox})
json.dump(out, open("assign.json", "w"), indent=1)
c = Counter(r["best"] for r in out)
print(c.most_common())
weak = [r for r in out if r["best_frac"] < 0.95 or r["best_frac"] - r["second_frac"] < 0.2
        or not r["fill_best"] or r["fill_best"][0] < -200]
print("weak:", len(weak))
for r in weak:
    print(r["id"], r["best"], r["best_frac"], r["second"], r["second_frac"], r["fill_best"], r["n_locs"])
