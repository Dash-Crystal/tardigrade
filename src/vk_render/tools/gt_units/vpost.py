"""vpost.py PACKTOOLS MAP_VPK VPOST_PATH: dump every key of a compiled .vpost_c (KV3 DATA block)."""
import json
import struct
import sys

sys.path.insert(0, sys.argv[1])
import vpk as V  # noqa: E402
import kv3v5  # noqa: E402

pak = V.VPK(sys.argv[2])
want = sys.argv[3].lower()
keys = [k for k in pak.entries if want in k.lower()]
print("matches:", keys)
raw = pak.read(keys[0])
p = 8 + struct.unpack_from("<I", raw, 8)[0]
blocks = {}
for _ in range(struct.unpack_from("<I", raw, 12)[0]):
    nm = raw[p:p + 4].decode(errors="replace")
    o, s = struct.unpack_from("<II", raw, p + 4)
    blocks[nm] = (p + 4 + o, s)
    p += 12
print("blocks:", {k: v[1] for k, v in blocks.items()})
o, s = blocks["DATA"]
doc = None
for fn in ("parse", "loads", "read", "decode"):
    if hasattr(kv3v5, fn):
        try:
            doc = getattr(kv3v5, fn)(raw[o:o + s])
            break
        except Exception as e:  # report and try the next entry point
            print(f"kv3v5.{fn} failed: {e!r}")
if doc is None:
    print("kv3v5 entry points:", [n for n in dir(kv3v5) if not n.startswith("_")])
else:
    print(json.dumps(doc, indent=1, default=lambda x: f"<{type(x).__name__} len {len(x) if hasattr(x, '__len__') else ''}>")[:8000])
