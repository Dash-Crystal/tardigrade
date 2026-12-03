"""In-process check of the Vulkan playermodel pass on a real torch render.

Runs the torch renderer exactly as gpu_render.py does (same argv, stages
exec'd in ORDER into one namespace), and wraps `playermodel_pass`: torch runs
first, then passes_players.playermodels runs on the SAME inputs (world frame,
world zfc, mvp, eye) with the SAME CPU-side choices (pm_script is shared, so
the stateful scripter advances once per frame), and the two uint8 frames are
compared. The torch frame is returned, so the run's output is unchanged.

    VKR_DEVICE=1 CUDA_VISIBLE_DEVICES=1 PYTHONPATH=build/python \\
      python src/vk_render/tools/pm_check.py --pm-check-out OUT.npz \\
        [--pm-check-ref aov/inferno_p0_gow_prod] -- <gpu_render.py argv...>

Writes OUT.npz (per frame: vk frame, torch frame, world frame) and prints
per-frame parity (player-pixel PSNR, % px |d|>4, coverage agreement) plus
per-batch GPU ms of the Vulkan pass. With --pm-check-ref, also compares the
Vulkan frames against that production dump's `pre_blur_u8`.
"""
import argparse
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VK = os.path.dirname(HERE)
SRC = os.path.dirname(VK)
sys.path.append(VK)          # passes_players / parity (build/python vkr wins)
sys.path.append(os.path.join(VK, "tests"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm-check-out", required=True)
    ap.add_argument("--pm-check-ref", default=None)
    ap.add_argument("--pm-check-weapons", action="store_true",
                    help="also report per-entity weapon pixel counts (torch vs vulkan) and parity on the weapon-pixel mask (a second vulkan pass with the weapon draws removed)")
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    import vkr
    import passes_players as pp
    from test_val_players import player_metrics

    gr = os.path.join(SRC, "counter_strike_render", "gpu_render.py")
    stages = os.path.join(SRC, "counter_strike_render", "stages")
    sys.argv = [gr] + rest
    # as `python gpu_render.py`: the script dir first, then src/ (gpu_render.py:17)
    sys.path.insert(0, os.path.dirname(gr))
    if SRC not in sys.path:
        sys.path.insert(1, SRC)
    ns = {"__name__": "__main__", "__file__": gr, "__builtins__": __builtins__,
          "_os": os, "_sys": sys, "_HERE": os.path.dirname(gr),
          "_STAGES": stages, "_SRC": SRC}
    order = [l.strip() for l in open(os.path.join(stages, "ORDER")) if l.strip()]
    ctx = vkr.Context(int(os.environ.get("VKR_DEVICE", "0")))
    print(f"PMCHECK vkr device {ctx.device_name} uuid {ctx.device_uuid}",
          flush=True)
    rec = {"vk": [], "torch": [], "world": [], "f0": [], "ms": [], "wall": [],
           "nowpn": [], "wpn_equal": [], "wpn_tokens": []}

    def install():
        torch = ns["torch"]
        tu = str(torch.cuda.get_device_properties(0).uuid).replace("-", "")
        assert tu.endswith(ctx.device_uuid.replace("-", "")), \
            f"vkr device {ctx.device_uuid} != CUDA device {tu}"
        pp.register({}, ns, share_script=True)
        orig = ns["playermodel_pass"]

        def _wpn_tokens(lines):
            """[(frame_line_idx, weapon, px)] from PLAYERMODELS lines."""
            out = []
            for k, ln in enumerate(l for l in lines if "PLAYERMODELS f" in l):
                for m in re.finditer(r"wpn=([A-Za-z0-9_-]+) (\d+)px", ln):
                    out.append((k, m.group(1), int(m.group(2))))
            return out

        def playermodel_pass(mvp, eye, world_rgb, world_zfc):
            fp0 = ns["frame_print"]
            tlines = []

            def _tee(*x, **k):
                tlines.append(" ".join(str(s) for s in x))
                return fp0(*x, **k)
            ns["frame_print"] = _tee
            try:
                ref = orig(mvp, eye, world_rgb, world_zfc)
            finally:
                ns["frame_print"] = fp0
            st = {"ctx": ctx, "mvp": mvp, "eye": eye, "tsec": None,
                  "post_encode_u8": world_rgb, "zfc": world_zfc, "aov": {}}
            fp, vr = ns["frame_print"], ns["_vm_frame_report"]
            vlines = []
            ns["frame_print"] = lambda *x, **k: vlines.append(
                " ".join(str(s) for s in x))
            ns["_vm_frame_report"] = lambda *x, **k: None
            try:
                torch.cuda.synchronize()
                ctx.timings(reset=True)
                t0 = time.perf_counter()
                pp.playermodels(st)
                got = st["pre_blur_u8"].numpy()
                wall = time.perf_counter() - t0
                ms = sum(sum(v) for v in ctx.timings(reset=True).values())
                nowpn = None
                n_first = len(vlines)     # the real pass's report lines only
                if a.pm_check_weapons and not ns["WARMING_UP"][0]:
                    # Weapon mask: the same pass with the weapon draws
                    # removed. Pixels that change are where a weapon won the
                    # depth test (the shared scripter memo keeps the CPU
                    # choices identical on the second call).
                    cpu0 = pp._cpu_side

                    def _no_weapons(*x, **k):
                        draws, *rest = cpu0(*x, **k)
                        return ([d for d in draws if d[0] != "weapon"],
                                *rest)
                    pp._cpu_side = _no_weapons
                    try:
                        st2 = dict(st, aov={})
                        pp.playermodels(st2)
                        nowpn = st2["pre_blur_u8"].numpy()
                    finally:
                        pp._cpu_side = cpu0
                    ctx.timings(reset=True)
            finally:
                ns["frame_print"], ns["_vm_frame_report"] = fp, vr
            if not ns["WARMING_UP"][0]:
                B = got.shape[0]
                r = ref.cpu().numpy()
                w = world_rgb.cpu().numpy()
                b0 = int(ns["VS_FRAME0"][0])
                for i in range(B):
                    m = player_metrics(r[i], got[i], w[i])
                    print(f"PMCHECK f{b0 + i:06d} vk-vs-torch {m}", flush=True)
                if a.pm_check_weapons:
                    tw, vw = _wpn_tokens(tlines), _wpn_tokens(vlines[:n_first])
                    print(f"PMCHECK batch f{b0:06d} weapon px per entity "
                          f"torch={[(n, p) for _k, n, p in tw]} "
                          f"vk={[(n, p) for _k, n, p in vw]} "
                          f"equal={tw == vw}", flush=True)
                    rec["wpn_equal"].append(tw == vw)
                    rec["wpn_tokens"].append((tw, vw))
                if nowpn is not None:
                    rec["nowpn"].append(nowpn)
                    for i in range(B):
                        wm = (got[i] != nowpn[i]).any(-1)
                        d = np.abs(r[i].astype(np.int16)
                                   - got[i].astype(np.int16)).max(-1)
                        n = int(wm.sum())
                        print(f"PMCHECK f{b0 + i:06d} weapon-mask px {n} "
                              f"max|d| {int(d[wm].max()) if n else 0} "
                              f"exact {float((d[wm] == 0).mean()) if n else 1.0:.5f} "
                              f">4 {float((d[wm] > 4).mean()) if n else 0.0:.5f}",
                              flush=True)
                rec["vk"].append(got)
                rec["torch"].append(r)
                rec["world"].append(w)
                rec["f0"].append(b0)
                rec["ms"].append(ms / B)
                rec["wall"].append(wall / B)
                print(f"PMCHECK batch f{b0:06d} vulkan pass GPU {ms / B:.3f} "
                      f"ms/frame, wall {1000 * wall / B:.1f} ms/frame "
                      f"(incl. CPU side + uploads + readback)", flush=True)
            return ref

        ns["playermodel_pass"] = playermodel_pass

    for st in order:
        p = os.path.join(stages, st)
        if st.startswith("90_") and not rec.get("_inst"):
            install()
            rec["_inst"] = True
        try:
            exec(compile(open(p).read(), p, "exec"), ns)
        except SystemExit as e:          # the renderer's own exit at the end
            if e.code not in (None, 0):
                raise
            break

    vk = np.concatenate(rec["vk"])
    tr = np.concatenate(rec["torch"])
    wd = np.concatenate(rec["world"])
    extra = ({"nowpn": np.concatenate(rec["nowpn"])} if rec["nowpn"] else {})
    if rec["wpn_equal"]:
        print(f"PMCHECK weapon px per entity equal in "
              f"{sum(rec['wpn_equal'])}/{len(rec['wpn_equal'])} batches")
    if rec["nowpn"]:
        nw = extra["nowpn"]
        wm = (vk != nw).any(-1)
        d = np.abs(tr.astype(np.int16) - vk.astype(np.int16)).max(-1)
        n = int(wm.sum())
        print(f"PMCHECK all frames weapon-mask px {n} max|d| "
              f"{int(d[wm].max()) if n else 0} exact "
              f"{float((d[wm] == 0).mean()) if n else 1.0:.5f} >4 "
              f"{float((d[wm] > 4).mean()) if n else 0.0:.5f}")
    np.savez(a.pm_check_out, vk=vk, torch=tr, world=wd, **extra,
             f0=np.array(rec["f0"]), ms=np.array(rec["ms"]),
             wall=np.array(rec["wall"]))
    print(f"PMCHECK all frames vk-vs-torch: {player_metrics(tr, vk, wd)}")
    print(f"PMCHECK GPU ms/frame mean {np.mean(rec['ms']):.3f}, wall "
          f"{1000 * np.mean(rec['wall']):.1f} ms/frame")
    if a.pm_check_ref:
        refs, worlds = [], []
        for c in sorted(f for f in os.listdir(a.pm_check_ref)
                        if f.startswith("chunk")):
            z = np.load(os.path.join(a.pm_check_ref, c))
            refs.append(z["pre_blur_u8"])
            worlds.append(z["post_encode_u8"])
        ref, wref = np.concatenate(refs), np.concatenate(worlds)
        n = min(len(ref), len(vk))
        print(f"PMCHECK world frame == prod post_encode_u8: "
              f"{np.array_equal(wd[:n], wref[:n])}")
        for i in range(n):
            print(f"PMCHECK prod f{i:06d} {player_metrics(ref[i], vk[i], wref[i])}")
        print(f"PMCHECK prod all {n} frames: "
              f"{player_metrics(ref[:n], vk[:n], wref[:n])}")
        print(f"PMCHECK prod torch-rerun vs prod (torch nondeterminism): "
              f"{player_metrics(ref[:n], tr[:n], wref[:n])}")


if __name__ == "__main__":
    main()
