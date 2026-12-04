"""Callouts players actually stand in (location_index events), per replay,
scored against every map's env_cs_place names."""
import collections, json, sys, zstandard
sys.path.insert(0, "src")
from tardigrade_v21 import TardigradeV21Recording as R

places = json.load(open(sys.argv[1]))
places = places.get("maps", places)
ids = [int(x) for x in sys.argv[2].split(",")]
out = {}
for rid in ids:
    rec = R(zstandard.ZstdDecompressor().decompress(
        open(f"data/{rid}.tard.zst", "rb").read(), max_output_size=1 << 30))
    cat = rec.locations
    cnt = collections.Counter()
    for pi in range(len(rec.players)):
        p = rec.player(pi)
        ticks, vals = p._events["location_index"]
        for v in vals:
            if 0 <= v < len(cat) and cat[v]:
                cnt[cat[v]] += 1
    used = sorted(cnt)
    scores = []
    for m, pl in places.items():
        if not isinstance(pl, list) or not pl:
            continue
        s = set(pl)
        hit = sum(1 for l in used if l in s)
        w = sum(c for l, c in cnt.items() if l in s) / max(1, sum(cnt.values()))
        scores.append((round(w, 3), hit, m))
    scores.sort(reverse=True)
    out[rid] = {"used": dict(cnt.most_common()), "catalog": list(cat), "top": scores[:4]}
    print(rid, f"used {len(used)}/{len(cat)}", scores[:3], cnt.most_common(8))
json.dump(out, open(sys.argv[3], "w"), indent=1)
