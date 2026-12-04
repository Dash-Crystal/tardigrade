#!/usr/bin/env python3
"""Render a replay's full session set with vkr_render across hosts and GPUs.

    vk_render_match.py --config hosts.json [--views ego,gow,sm64,ac]
                       [--out-dir DIR] [--reuse-bundles] [--retries 2] [--report R.json]

Phases (each timed; the report records every one):
  export      on the EXPORT host: gpu_render.py <production argv> --session
              inputs/session_<view>.json --export-bundle bundles/<prefix>_<view>
              (one bundle per view covers all its agents). Skipped with
              --reuse-bundles when the bundle's manifest exists.
  runtime     every render host gets the vkr_render runtime pack (binary, spv/,
              water shader source) unless it already has the same bytes.
  distribute  each bundle is copied from the export host DIRECTLY to every other
              render host that will read it (host-to-host over the configured
              peer address -- the fast link -- not via the controller), with
              a cipher chosen for throughput. Bytes and seconds are reported.
  plan        unit = one (view, agent); cost = its frame count from the bundle
              manifest. Longest-processing-time-first onto the least-loaded GPU
              slot across all hosts; a GPU's units of one view become ONE
              vkr_render process (--agents a,b,..) so the static upload is paid
              once per view per GPU.
  render      every GPU slot runs its processes back to back; slots run in
              parallel. Per-agent outputs are checked like cs_render_service
              does: present, non-empty, fresh, and with the bundle's frame
              count (ffprobe); a failing agent is retried alone up to
              --retries times, then the run REFUSES (exit 1) -- no partial set.
  collect     outputs on remote hosts are copied to the export host's out dir
              (production layout: <out-dir>/<view>/<agent id>.mp4).

Config (JSON):
{
  "export_host": "ws2",
  "hosts": {
    "ws2": {"ssh": "user@ws-2.tailnet.dashcrystal.com", "root": "~/tardigrade-render",
            "repo": "wt-sched", "python": ".venv/bin/python", "gpus": [0, 1],
            "peer": {"ws1": "user@10.77.12.1"}},
    "ws1": {"ssh": "user@ws-1.tailnet.dashcrystal.com", "root": "~/tardigrade-render-vk",
            "gpus": [0, 1], "peer": {"ws2": "user@10.77.12.2"}}
  },
  "bundle_prefix": "match",
  "export_argv": ["--content-root", "content", "--map", "de_inferno", ...],
  "cipher": "aes128-gcm@openssh.com"
}
`root` is the working dir on that host; render hosts get <root>/<runtime_dir>
(default vkr-sched: vkr_render, spv/, shaders/) and <root>/bundles/<name>. The export host also needs `repo` (a
checkout) and `python`. Remote commands run through `ssh <host.ssh>`; host-to-
host copies run ON the source host as `ssh <peer>`, so the controller (this
script) can run anywhere that reaches every host.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

VIEWS = ("ego", "gow", "sm64", "ac")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Host:
    def __init__(self, name, cfg):
        self.name = name
        self.ssh = cfg["ssh"]
        self.root = cfg["root"]
        self.repo = cfg.get("repo")
        self.python = cfg.get("python", "python3")
        self.gpus = list(cfg.get("gpus", [0]))
        self.peer = cfg.get("peer", {})
        self.env = cfg.get("env", {})
        self.rt = cfg.get("runtime_dir", "vkr-sched")

    def run(self, cmd, check=True, capture=True, timeout=None):
        full = f"cd {self.root} && {cmd}"
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", self.ssh, full],
                           capture_output=capture, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"[{self.name}] rc={r.returncode}: {cmd}\n"
                               f"{(r.stderr or '')[-2000:]}")
        return r


def q(s):
    return shlex.quote(str(s))


# ---------------------------------------------------------------- export ----
def export(H, view, cfg, bundle, out_dir, reuse):
    # NOTHING IS DELETED (standing rule): an existing bundle is reused with
    # --reuse-bundles, otherwise the run refuses rather than overwrite it
    r = H.run(f"test -e bundles/{bundle} && echo yes", check=False)
    if r.stdout.strip() == "yes":
        if reuse:
            log(f"export {view}: reusing bundles/{bundle}")
            return 0.0
        raise RuntimeError(f"bundles/{bundle} exists on {H.name}: pass --reuse-bundles or a new "
                           f"bundle_prefix (this script never deletes data)")
    argv = list(cfg["export_argv"]) + [
        "--session", f"inputs/session_{view}.json",
        "--session-out", f"{out_dir}/{view}",
        "--camera-json", f"inputs/p0_{view}.camera.json",
        "--tick-begin", "0", "--tick-end", "1",
        "--out", f"{out_dir}/{view}/_unused.mp4",
        "--export-bundle", f"bundles/{bundle}"]
    gpu = cfg.get("export_gpu", H.gpus[0])
    cmd = (f"mkdir -p bundles && "
           f"CUDA_VISIBLE_DEVICES={gpu} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
           f"{H.python} {H.repo}/src/counter_strike_render/gpu_render.py "
           + " ".join(q(a) for a in argv) + f" > bundles/{bundle}.export.log 2>&1")
    t0 = time.time()
    H.run(cmd)
    return time.time() - t0


# --------------------------------------------------------------- runtime ----
def ensure_runtime(src, dst, cipher):
    """Copy <root>/vkr from src (built: <repo>/build) to dst over the peer link."""
    # runtime packs are only ever ADDED (standing rule: never delete): a host
    # whose pack differs from the source refuses instead of being overwritten
    rt = src.rt
    if dst is src:
        r = src.run(f"test -e {rt} && echo yes", check=False)
        if r.stdout.strip() == "yes":
            return 0.0, 0
        src.run(f"mkdir -p {rt}/shaders && cp {src.repo}/build/bin/vkr_render {rt}/ && "
                f"cp -r {src.repo}/build/python/vkr/spv {rt}/spv && "
                f"cp -f {src.repo}/src/vk_render/shaders/water_fancy_shade.comp {rt}/shaders/ && "
                # the manifest names the export host's static ffmpeg; ship that
                # exact binary so every host encodes byte-identically
                f"cp -f $({src.python} -c 'import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())') {rt}/ffmpeg")
        return 0.0, 0
    peer = src.peer[dst.name]
    sums = []
    for h in (src, dst):
        r = h.run(f"cd {h.rt} 2>/dev/null && find . -type f | sort | xargs md5sum | md5sum || true", check=False)
        sums.append(r.stdout.strip())
    if sums[0] and sums[0] == sums[1]:
        return 0.0, 0
    if sums[1]:
        raise RuntimeError(f"{dst.name}:{dst.root}/{dst.rt} exists and differs from {src.name}'s pack; "
                           f"set a new runtime_dir (this script never deletes data)")
    t0 = time.time()
    src.run(f"tar -C {rt} -cf - . | ssh -o BatchMode=yes -c {cipher} {peer} "
            f"{q(f'mkdir -p {dst.root}/{dst.rt} && tar -C {dst.root}/{dst.rt} -xf -')}")
    return time.time() - t0, 0


# ------------------------------------------------------------ distribute ----
def distribute(src, dst, bundle, cipher):
    """Copy bundles/<bundle> src -> dst over src.peer[dst]; returns (s, bytes)."""
    r = src.run(f"du -sb bundles/{bundle} | cut -f1")
    nbytes = int(r.stdout.split()[0])
    rr = dst.run(f"du -sb bundles/{bundle} 2>/dev/null | cut -f1; "
                 f"md5sum bundles/{bundle}/manifest.json 2>/dev/null | cut -d' ' -f1", check=False)
    ss = src.run(f"md5sum bundles/{bundle}/manifest.json | cut -d' ' -f1")
    have = rr.stdout.split()
    if len(have) == 2 and int(have[0]) == nbytes and have[1] == ss.stdout.strip():
        return 0.0, 0
    if have:
        raise RuntimeError(f"{dst.name}:bundles/{bundle} exists but differs from {src.name}'s; "
                           f"use a new bundle_prefix (this script never deletes data)")
    peer = src.peer[dst.name]
    t0 = time.time()
    src.run(f"tar -C bundles -cf - {bundle} | ssh -o BatchMode=yes -c {cipher} {peer} "
            f"{q(f'mkdir -p {dst.root}/bundles && tar -C {dst.root}/bundles -xf -')}")
    return time.time() - t0, nbytes


# ----------------------------------------------------------------- plan -----
def bundle_units(H, bundle, view):
    """[(view, agent_index, agent_id, frames)] from the manifest's outputs."""
    r = H.run(f"cat bundles/{bundle}/manifest.json")
    m = json.loads(r.stdout)
    out = m.get("outputs", {})
    units = []
    for a in out.get("agents", []):
        aid = a.get("id") or a["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        n = int(a.get("n") or (a["rows"][1] - a["rows"][0] if "rows" in a else 0))
        units.append((view, int(a.get("agent", a.get("index", len(units)))), aid, n))
    if not units:
        raise RuntimeError(f"bundle {bundle}: manifest has no session agents")
    return units


def plan(units, slots):
    load = {s: 0 for s in slots}
    assign = {s: [] for s in slots}
    for u in sorted(units, key=lambda u: -u[3]):
        s = min(slots, key=lambda k: (load[k], k))
        assign[s].append(u)
        load[s] += u[3]
    return assign, load


# --------------------------------------------------------------- render -----
def check_outputs(H, paths_frames, t_start):
    """{path: reason or None} -- present, non-empty, fresh, right frame count."""
    script = ("import json,os,subprocess,sys\n"
              "d=json.loads(sys.argv[1]);t=float(sys.argv[2]);out={}\n"
              "for p,n in d.items():\n"
              "  p2=os.path.expanduser(p)\n"
              "  if not os.path.exists(p2): out[p]='missing'; continue\n"
              "  st=os.stat(p2)\n"
              "  if st.st_size==0: out[p]='empty'; continue\n"
              "  if st.st_mtime<t-1: out[p]='stale'; continue\n"
              "  r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_packets',"
              "'-show_entries','stream=nb_read_packets','-of','csv=p=0',p2],capture_output=True,text=True)\n"
              "  try: k=int(r.stdout.strip().split(',')[0])\n"
              "  except Exception: out[p]='unreadable'; continue\n"
              "  out[p]=None if k==n else f'frames {k} != {n}'\n"
              "print(json.dumps(out))\n")
    r = H.run(f"python3 -c {q(script)} {q(json.dumps(paths_frames))} {t_start}")
    return json.loads(r.stdout)


def render_slot(H, gpu, view_units, bundles, out_root, retries, results, lock):
    """Run this GPU's processes (one per view) back to back."""
    for view, units in view_units.items():
        ids = [u[2] for u in units]
        pending = list(ids)
        for attempt in range(retries + 1):
            t0 = time.time()
            env = " ".join(f"{k}={q(v)}" for k, v in H.env.items())
            cmd = (f"mkdir -p {out_root}/{view} && {env} VKR_SPV_DIR={H.rt}/spv VKR_SHADER_SRC={H.rt}/shaders VKR_FFMPEG=$PWD/{H.rt}/ffmpeg "
                   f"{H.rt}/vkr_render bundles/{bundles[view]} --device {gpu} --agents {','.join(pending)} "
                   f"--out-dir {out_root}/{view} --stats-json {out_root}/{view}/stats_{H.name}_g{gpu}_{attempt}.json "
                   f"> {out_root}/{view}/log_{H.name}_g{gpu}_{attempt}.txt 2>&1")
            r = H.run(cmd, check=False)
            dt = time.time() - t0
            frames = {f"{H.root}/{out_root}/{view}/{u[2]}.mp4": u[3] for u in units if u[2] in pending}
            bad = check_outputs(H, frames, t0)
            failed = [p.rsplit("/", 1)[-1][:-4] for p, why in bad.items() if why]
            with lock:
                results.append({"host": H.name, "gpu": gpu, "view": view, "agents": pending,
                                "attempt": attempt, "rc": r.returncode, "seconds": dt,
                                "frames": sum(frames.values()),
                                "failed": {p.rsplit("/", 1)[-1]: w for p, w in bad.items() if w}})
            log(f"[{H.name} g{gpu}] {view} {len(pending)} agents, {sum(frames.values())} frames, "
                f"{dt:.1f}s rc={r.returncode} failed={failed}")
            if not failed:
                break
            pending = failed
        else:
            raise RuntimeError(f"[{H.name} g{gpu}] {view}: agents {pending} failed after "
                               f"{retries + 1} attempts -- REFUSING a partial set")


# ----------------------------------------------------------------- main -----
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--views", default=",".join(VIEWS))
    ap.add_argument("--out-dir", default="vkmatch_out", help="relative to each host's root")
    ap.add_argument("--hosts", default=None, help="subset of config hosts to render on")
    ap.add_argument("--gpus", default=None, help="override per host, e.g. ws2:0,1;ws1:1")
    ap.add_argument("--reuse-bundles", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--no-collect", action="store_true")
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    hosts = {n: Host(n, c) for n, c in cfg["hosts"].items()}
    if a.gpus:
        for part in a.gpus.split(";"):
            n, g = part.split(":")
            hosts[n].gpus = [int(x) for x in g.split(",") if x != ""]
    render_hosts = [hosts[n] for n in (a.hosts.split(",") if a.hosts else hosts)]
    render_hosts = [h for h in render_hosts if h.gpus]
    X = hosts[cfg["export_host"]]
    cipher = cfg.get("cipher", "aes128-gcm@openssh.com")
    views = [v for v in a.views.split(",") if v]
    prefix = cfg.get("bundle_prefix", "match")
    bundles = {v: f"{prefix}_{v}" for v in views}
    rep = {"views": views, "hosts": {h.name: h.gpus for h in render_hosts}, "phases": {}}
    T0 = time.time()

    t = time.time()
    rep["phases"]["export_s"] = {v: export(X, v, cfg, bundles[v], a.out_dir + "_torchsink",
                                           a.reuse_bundles) for v in views}
    rep["phases"]["export_total_s"] = time.time() - t

    t = time.time()
    ensure_runtime(X, X, cipher)
    rep["phases"]["runtime_s"] = {h.name: ensure_runtime(X, h, cipher)[0] for h in render_hosts}
    rep["phases"]["runtime_total_s"] = time.time() - t

    t = time.time()
    dist = {}
    for h in render_hosts:
        if h is X:
            continue
        for v in views:
            s, nb = distribute(X, h, bundles[v], cipher)
            dist[f"{h.name}/{v}"] = {"seconds": s, "bytes": nb,
                                     "GBps": (nb / s / 1e9) if s > 0 else None}
            log(f"distribute {v} -> {h.name}: {nb / 1e9:.2f} GB in {s:.1f}s")
    rep["phases"]["distribute"] = dist
    rep["phases"]["distribute_total_s"] = time.time() - t

    units = []
    for v in views:
        units += bundle_units(X, bundles[v], v)
    slots = [(h.name, g) for h in render_hosts for g in h.gpus]
    assign, load = plan(units, slots)
    rep["plan"] = {f"{h}:{g}": {"frames": load[(h, g)],
                                "units": [f"{u[0]}/{u[2]}" for u in assign[(h, g)]]}
                   for (h, g) in slots}
    log("plan:", {f"{h}:{g}": load[(h, g)] for (h, g) in slots})

    t = time.time()
    results, lock = [], threading.Lock()
    with ThreadPoolExecutor(len(slots)) as ex:
        futs = []
        for (hn, g) in slots:
            vu = {}
            for u in assign[(hn, g)]:
                vu.setdefault(u[0], []).append(u)
            if vu:
                futs.append(ex.submit(render_slot, hosts[hn], g, vu, bundles, a.out_dir,
                                      a.retries, results, lock))
        errs = []
        for f in futs:
            try:
                f.result()
            except Exception as e:      # noqa: BLE001 -- collected, then refused
                errs.append(str(e))
    rep["phases"]["render_s"] = time.time() - t
    rep["render"] = results
    if errs:
        rep["refused"] = errs
        if a.report:
            json.dump(rep, open(a.report, "w"), indent=1)
        log("REFUSED:", errs)
        return 1

    t = time.time()
    if not a.no_collect:
        for h in render_hosts:
            if h is X:
                continue
            peer = h.peer[X.name]
            h.run(f"tar -C {a.out_dir} -cf - $(cd {a.out_dir} && ls -d {' '.join(views)} 2>/dev/null) "
                  f"| ssh -o BatchMode=yes -c {cipher} {peer} "
                  f"{q(f'mkdir -p {X.root}/{a.out_dir} && cd {X.root}/{a.out_dir} && tar -xf -')}")
    rep["phases"]["collect_s"] = time.time() - t
    rep["total_s"] = time.time() - T0
    total_frames = sum(u[3] for u in units)
    rep["frames"] = total_frames
    rep["fps_render_phase"] = total_frames / rep["phases"]["render_s"]
    rep["fps_end_to_end"] = total_frames / rep["total_s"]
    log(f"done: {total_frames} frames; render {rep['phases']['render_s']:.1f}s "
        f"({rep['fps_render_phase']:.0f} fps), total {rep['total_s']:.1f}s")
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
