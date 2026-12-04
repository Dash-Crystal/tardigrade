"""Engine colour-texture average (vtex DATA 'reflectivity', linear) vs our page mean."""
import re, struct, json, sys
W = sys.argv[1]
b = open(W + '/vtex_heads.bin', 'rb').read()
heads = {}
for m in re.finditer(rb'@@@(\S+) (\d+)\n', b):
    heads[m.group(1).decode()] = b[m.end():m.end() + 8192]


def refl(d):
    fs, hv, ver, boff, bcnt = struct.unpack_from('<IHHII', d, 0)
    p = 8 + boff
    blocks = {}
    for _ in range(bcnt):
        t = d[p:p + 4].decode('latin1')
        o, s = struct.unpack_from('<II', d, p + 4)
        blocks[t] = (p + 4 + o, s)
        p += 12
    o, s = blocks['DATA']
    flags = struct.unpack_from('<H', d, o + 2)[0]
    r = struct.unpack_from('<4f', d, o + 4)
    w, h, dep, fmt, nm = struct.unpack_from('<HHHBB', d, o + 20)
    return r, fmt, flags


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


want = json.load(open(W + '/vmat_tex.json'))
means = {r['path'] + '_c': r for r in json.load(open(W + '/mat_means.json'))}
rows = []
for k, (col, _) in want.items():
    if col not in heads:
        continue
    r, fmt, flags = refl(heads[col])
    mm = means[k]['lin_mean']
    rows.append((means[k]['nfaces'], k.split('/')[-1][:40], fmt, hex(flags),
                 [round(x, 3) for x in r[:3]], [round(x, 3) for x in mm],
                 round(lum(mm) / max(lum(r), 1e-6), 3)))
for x in sorted(rows, reverse=True):
    print(x)
