# --- 82: scene-bundle export for the native driver (--export-bundle DIR) ---
#
# src/vk_render/CONTRACT.md "Native driver": Python keeps setup and every
# per-frame DECISION, C++ (vkr_render) does every per-frame GPU step. This
# stage runs after setup (all of 00..81) AND 90_selftests (ORDER puts it
# just before 90_selftestsb, so every global torch's own warm-up sees --
# e.g. AOPROXY_SET, which cs2filt_reachability_selftest caches from its
# synthetic scene -- exists here too) when --export-bundle is given, walks
# the SAME call schedule 90_selftestsb would (warm-up call first, then the
# batch schedule incl. session agents and --lod-per-frame inner chunks), and
# calls the SAME decision functions in the same order as render_window and
# playermodel_pass: cluster_visibility / occlusion_refine / LOD bucketize per
# inner chunk, pm_entities_for_frame -> pm_script (stateful, frame order) ->
# pm_slot_geom (pose cache) -> placement, pm_weapon_geom, row_flash_alpha,
# the session HUD. It records what they decide instead of rendering, writes
# the bundle (src/vk_render/export_bundle.py) and exits 0.
#
# INERT WITHOUT THE FLAG: everything below is inside `if args.export_bundle`,
# so a run without it defines nothing and executes nothing here.

if args.export_bundle:
    from vk_render import export_bundle as _xb   # noqa: E402

    _XB = {
        "frames": [],        # per rendered frame dicts (schedule order)
        "row2f": {},         # absolute row -> frame index
        "calls": [],         # [begin, n, chunk0, nchunks, draw0, ndraws]
        "chunks": [],        # [call, row0, row1, roff, rcnt, empty, nvis, nfaces]
        "chunk_t": [],       # vertex/uv-stage time per chunk (float64)
        "ranges": [],        # per chunk (R,2) int64 [face_begin, count]
        "chunk_eye": [],     # per chunk torch eye[c0:c1].mean(0) (float32)
        "draws": [],         # [call, kind, bundle, nslots]
        "inst_i": [],        # [frame, draw, slot, pose, ent_j, team]
        "inst_f": [],        # [cos, sin, x, y, z]
        "bundles": [],       # [{kind, name, src, poses: [(p,n,t)], hash: {}}]
        "bundle_ix": {},     # (kind, name) -> index
        "pose_memo": {},     # id(tensor) -> (tensor, pose id)
        # GPU-skinning mode (default; --export-pose-stacks restores the CPU
        # pose stacks): one row per unique (clip, t) the walk poses at
        "anims": [],         # [(clip index, t float32 (nt,3), q float32 (nt,4))]
        "anim_ix": {},       # (clip path, t) -> anim index
        "clips": [],         # [(clip dict, block)]
        "clip_ix": {},       # clip path -> clip index
        "simp": None,        # PM_POSE_CACHE simulation: key -> t it was posed at
        "simw": None,        # PM_WPN_POSE simulation: (clip, t) -> t posed at
        "hud_px": [],        # per frame (N,2) int32 (y, x)
        "check": {"calls": 0, "draws": 0, "max_abs": 0.0, "mismatch": 0},
        "record": False,
        "call": -1,
    }
    _XB_TEAM = {"ct": 0, "t": 1}

    def _xb_level_tables():
        """The per-level face tables of render_window's LOD gather,
        concatenated over levels (level lv's faces start at LOD_FACE0[lv]).
        Face ids stay GLOBAL vertex ids (render_window remaps them through
        torch.unique per chunk; that compaction does not change any
        rasterized value, see manifest world.notes)."""
        face0 = [0]
        for lf in level_faces:
            face0.append(face0[-1] + int(lf.shape[0]))
        tabs = {}
        for nm, lst in (("LOD_FACES", level_faces), ("LOD_MAT", level_mat),
                        ("LOD_NORM", level_norm), ("LOD_MODE", level_mode),
                        ("LOD_CUT", level_cut), ("LOD_MAT2", level_mat2),
                        ("LOD_HAS2", level_has2), ("LOD_SEC", level_sec),
                        ("LOD_PARAMS", level_params),
                        ("LOD_MATID", level_matid)):
            tabs[nm] = torch.cat([t.detach().cpu() for t in lst])
        return face0, tabs

    _XB_FACE0, _ = None, None

    def _xb_vis_ranges(idx, lvl):
        """[face_begin, count] runs (global into LOD_FACES) reproducing
        render_window's concatenation order: levels ascending, clusters
        ascending within a level (80_render_window.py:44-66). Zero-count
        clusters dropped, touching runs merged."""
        parts_b, parts_n = [], []
        for lv in range(n_levels):
            sel = idx[lvl == lv]
            if not len(sel):
                continue
            parts_b.append((level_begin[lv][sel] + _XB_FACE0[lv]).cpu())
            parts_n.append(level_counts[lv][sel].cpu())
        if not parts_b:
            return np.zeros((0, 2), np.int64), 0
        b = torch.cat(parts_b).numpy().astype(np.int64)
        n = torch.cat(parts_n).numpy().astype(np.int64)
        keep = n > 0
        b, n = b[keep], n[keep]
        if not len(b):
            return np.zeros((0, 2), np.int64), 0
        brk = np.ones(len(b), bool)
        brk[1:] = b[1:] != (b[:-1] + n[:-1])
        starts = np.nonzero(brk)[0]
        rb = b[starts]
        ends = np.append(starts[1:], len(b))
        rn = np.array([n[s:e].sum() for s, e in zip(starts, ends)],
                      np.int64) if len(starts) < 4096 else \
            np.add.reduceat(n, starts)
        return np.stack([rb, rn], 1), int(n.sum())

    def _xb_bundle(kind, name, base):
        key = (kind, name)
        bi = _XB["bundle_ix"].get(key)
        if bi is None:
            bi = len(_XB["bundles"])
            _XB["bundle_ix"][key] = bi
            _XB["bundles"].append({"kind": kind, "name": name, "poses": [],
                                   "hash": {}})
            _xb_pose(bi, base)              # pose 0 = the base source
        return bi

    def _xb_pose(bi, trip):
        """Pose id of a (pos, nrm, tan) triple, deduplicated by content.
        The id() memo holds WEAK references and checks identity on a hit,
        so a reused id() can never alias a different array -- it used to
        keep every triple alive, and pm_weapon_geom makes fresh CUDA tensors
        per call, so a full-length session grew the GPU until OOM. Content
        hashing (below) decides the pose id either way."""
        k = tuple(id(t) for t in trip)
        hit = _XB["pose_memo"].get(k)
        if hit is not None:
            refs, pid_hit = hit
            if all(r() is t for r, t in zip(refs, trip)):
                return pid_hit
            del _XB["pose_memo"][k]
        arrs = [np.ascontiguousarray(
            t.detach().float().cpu().numpy() if torch.is_tensor(t)
            else np.asarray(t, np.float32)) for t in trip]
        h = hashlib.sha1(b"".join(a.tobytes() for a in arrs)).hexdigest()
        B_ = _XB["bundles"][bi]
        pid = B_["hash"].get(h)
        if pid is None:
            pid = len(B_["poses"])
            B_["poses"].append(arrs)
            B_["hash"][h] = pid
        try:
            refs = tuple(weakref.ref(t) for t in trip)
        except TypeError:                 # not weak-referenceable: no memo
            return pid
        if len(_XB["pose_memo"]) > 4096:  # drop entries whose arrays died
            for kk in [kk for kk, (rr, _p) in _XB["pose_memo"].items()
                       if any(r() is None for r in rr)]:
                del _XB["pose_memo"][kk]
        _XB["pose_memo"][k] = (refs, pid)
        return pid

    def _xb_clip(clip, blk):
        ci = _XB["clip_ix"].get(clip["clip"])
        if ci is None:
            ci = len(_XB["clips"])
            _XB["clip_ix"][clip["clip"]] = ci
            _XB["clips"].append((clip, blk))
        return ci

    def _xb_anim(clip, blk, t):
        """Anim id of (clip, t): the clip's local bones SAMPLED BY TORCH
        (anim_script.sample_block, as pm_pose_arrays samples them). The
        sampling stays here because torch's CPU acos/sin are MKL VML kernels
        nothing else reproduces bit-exactly; compose, palette and the vertex
        blend are vkr_render's (native/anim_core.hpp, shaders/pm_skin.comp)."""
        k = (clip["clip"], float(t))
        ai = _XB["anim_ix"].get(k)
        if ai is None:
            ci = _xb_clip(clip, blk)
            tt, qq, _s = _anim.sample_block(blk, float(t), clip["duration"],
                                            clip["frames"])
            ai = len(_XB["anims"])
            _XB["anim_ix"][k] = ai
            _XB["anims"].append((ci, np.ascontiguousarray(
                np.asarray(tt, np.float32)), np.ascontiguousarray(
                np.asarray(qq, np.float32))))
        return ai

    def _xb_sim_init():
        """The pose and socket caches as torch left them (the warm-up render
        fills both before the walk), keyed exactly as pm_pose_arrays keys
        them, valued by the t each entry was really posed at."""
        if _XB["simp"] is None:
            _XB["simp"] = {k: PM_POSE_T[k] for k in PM_POSE_CACHE}
            _XB["simw"] = dict(PM_WPN_T)

    def _xb_sim_pose(name, b, clip, t):
        """pm_pose_arrays' cache behaviour WITHOUT the skinning: the (t,
        block) whose pose torch would return for this call, or (None, None)
        where it returns None (bind). A hit returns the pose of the FIRST t
        that filled the key (round(t, 4)); a miss poses at t, fills the
        socket cache once per (clip, t) key, and clears the pose cache when
        it holds more than 512 entries -- all as 71_muzzle_flash.py does."""
        _xb_sim_init()
        key = (name, clip["clip"], round(float(t), 4))
        simp = _XB["simp"]
        blk = _skin.block_for(clip, PM_CLIPS[0].skeleton)
        if key in simp:
            return simp[key], blk
        if b.get("skin") is None or blk is None:
            return None, None
        wk = (clip["clip"], round(float(t), 4))
        if wk not in _XB["simw"]:
            _XB["simw"][wk] = float(t)
        if len(simp) > 512:
            simp.clear()
        simp[key] = float(t)
        return float(t), blk

    def _xb_weapon_anim(wb, e):
        """pm_weapon_geom's decision for one slot: the anim id of the socket
        pose its weapon is hung on (+1), or 0 where it is not placed."""
        if e is None or e.get("_clip") is None:
            return 0
        clip = e["_clip"]
        wk = (clip["clip"], round(float(e["_t"]), 4))
        tw = _XB["simw"].get(wk)
        if tw is None:
            return 0
        blk = _skin.block_for(clip, PM_CLIPS[0].skeleton)
        socks = ([wb["_sockets"][k][1] for k in ("L", "R")]
                 if wb.get("_sockets") is not None else ["wpn"])
        if blk is None or any(_anim.bone_track(blk, sn) is None
                              for sn in socks):
            return 0
        return _xb_anim(clip, blk, tw) + 1

    def _xb_record_ids(kind_i, bi, nslots, sel, pids, b0, B):
        call = _XB["call"]
        d = len(_XB["draws"])
        _XB["draws"].append([call, kind_i, bi, nslots])
        for i in range(B):
            f = _XB["row2f"][b0 + i]
            for k, (j, e) in enumerate(sel[i]):
                th = math.radians(float(e["yaw"]))
                _XB["inst_i"].append([f, d, k, pids[i][k], j,
                                      _XB_TEAM.get(str(e.get("team")), -1)])
                _XB["inst_f"].append([np.float32(math.cos(th)),
                                      np.float32(math.sin(th)),
                                      np.float32(float(e["x"])),
                                      np.float32(float(e["y"])),
                                      np.float32(float(e["z"]))])
        return d

    def _xb_record_draw(kind_i, bi, nslots, sel, geo_pos, geo_nrm, geo_tan,
                        b0, B):
        call = _XB["call"]
        d = len(_XB["draws"])
        _XB["draws"].append([call, kind_i, bi, nslots])
        for i in range(B):
            f = _XB["row2f"][b0 + i]
            for k, (j, e) in enumerate(sel[i]):
                if geo_pos is not None and geo_pos[i] is not None \
                        and geo_pos[i][k] is not None:
                    pid = _xb_pose(bi, (geo_pos[i][k], geo_nrm[i][k],
                                        geo_tan[i][k]))
                else:
                    pid = 0
                th = math.radians(float(e["yaw"]))
                _XB["inst_i"].append([f, d, k, pid, j,
                                      _XB_TEAM.get(str(e.get("team")), -1)])
                _XB["inst_f"].append([np.float32(math.cos(th)),
                                      np.float32(math.sin(th)),
                                      np.float32(float(e["x"])),
                                      np.float32(float(e["y"])),
                                      np.float32(float(e["z"]))])
        return d

    def _xb_check_draw(d, B, b0, ref):
        """Bit-exact check: the placed (pos, nrm, tan) rebuilt from the
        records (pose + instance, torch's float32 op order) == torch's own
        pm_place_batch / pm_rotate_dirs_batch / pm_place output."""
        call, kind_i, bi, nslots = _XB["draws"][d]
        poses = _XB["bundles"][bi]["poses"]
        S32 = np.float32(S)
        for w, what in enumerate(("pos", "nrm", "tan")):
            want = ref[w].detach().float().cpu().numpy().reshape(B, nslots, -1, 3)
            nv = want.shape[2]
            got = np.zeros_like(want)
            # draw d's instances are the TAIL of the lists (_xb_record_draw
            # appends them right before this check): walk back from the end
            # instead of rescanning every instance of the match per draw,
            # which was quadratic over a full-length session.
            k = len(_XB["inst_i"])
            while k > 0 and _XB["inst_i"][k - 1][1] == d:
                k -= 1
            for ii, ff in zip(_XB["inst_i"][k:], _XB["inst_f"][k:]):
                i = ii[0] - _XB["row2f"][b0]
                src = poses[ii[3]][w]
                c, s, x, y, z = ff
                a0, a1, a2 = src[:, 0], src[:, 1], src[:, 2]
                r0 = a2 * s + a0 * c
                r2 = a2 * c - a0 * s
                if what == "pos":
                    got[i, ii[2], :, 0] = (r0 + y) * S32
                    got[i, ii[2], :, 1] = (a1 + z) * S32
                    got[i, ii[2], :, 2] = (r2 + x) * S32
                else:
                    got[i, ii[2], :, 0] = r0
                    got[i, ii[2], :, 1] = a1
                    got[i, ii[2], :, 2] = r2
            diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
            mx = float(diff.max()) if diff.size else 0.0
            _XB["check"]["max_abs"] = max(_XB["check"]["max_abs"], mx)
            if not np.array_equal(got.view(np.uint32) & 0x7FFFFFFF,
                                  want.view(np.uint32) & 0x7FFFFFFF) \
                    and mx > 0:
                _XB["check"]["mismatch"] += 1
                print(f"EXPORT player check MISMATCH draw {d} {what}: "
                      f"max|d| {mx:.3g}", flush=True)
        _XB["check"]["draws"] += 1

    def _xb_players(B, b0):
        """playermodel_pass's CPU side (75_playermodel.py:17-150, :232-246)
        with the same calls in the same order; records instead of drawing."""
        if not args.playermodels:
            return
        _pm_load()
        per_frame, ticks = [], []
        for i in range(B):
            ents, tick, _why = pm_entities_for_frame(b0 + i)
            per_frame.append(ents)
            ticks.append(tick)
        if not any(per_frame):
            return
        for i in range(B):
            pm_script(per_frame[i], ticks[i])
        rec = _XB["record"]
        if not args.export_pose_stacks:
            _xb_players_anim(B, b0, per_frame, rec)
            return
        used = sorted({e.get("_bundle") for f in per_frame for e in f
                       if e.get("_bundle")})
        for team in used:
            sel = [[(j, e) for j, e in enumerate(f)
                    if e.get("_bundle") == team] for f in per_frame]
            nslots = max(len(s) for s in sel)
            if nslots == 0:
                continue
            b = PM_BUNDLES[team]
            ents_of = [[e for _j, e in s] for s in sel]
            geo = [pm_slot_geom(team, b, ents_of[i], nslots)
                   for i in range(B)]
            nv = int(b["pos"].shape[0])
            if int(b["tri"].shape[0]) * nslots == 0 or nslots * nv == 0:
                continue
            if not rec:
                continue
            p_src, n_src, t_src = (b["pos"].to(device), b["nrm"].to(device),
                                   b["tan"].to(device))
            bi = _xb_bundle("team", team, (b["pos"], b["nrm"], b["tan"]))
            d = _xb_record_draw(0, bi, nslots, sel,
                                [g[0] for g in geo], [g[1] for g in geo],
                                [g[2] for g in geo], b0, B)
            ref = (pm_place_batch(p_src, ents_of, B, nslots,
                                  per_slot_all=[g[0] for g in geo]),
                   pm_rotate_dirs_batch(n_src, ents_of, B, nslots,
                                        per_slot_all=[g[1] for g in geo]),
                   pm_rotate_dirs_batch(t_src, ents_of, B, nslots,
                                        per_slot_all=[g[2] for g in geo]))
            _xb_check_draw(d, B, b0, ref)
        for wname in sorted({e.get("_weapon") for f in per_frame for e in f
                             if e.get("_weapon")}):
            wsel = [[(j, e) for j, e in enumerate(f)
                     if e.get("_weapon") == wname] for f in per_frame]
            wslots = max(len(s) for s in wsel)
            if not wslots:
                continue
            wb = PM_WBUNDLES[wname]
            wnv = wb["loc"].shape[0]
            if int(wb["tri"].shape[0]) * wslots == 0:
                continue
            wents = [[e for _j, e in s] for s in wsel]
            wgeo = [pm_weapon_geom(wname, wb, wents[i], wslots)
                    for i in range(B)]
            if not any(g[0] for g in wgeo):
                continue
            if not rec:
                continue
            wzero = torch.zeros((wnv, 3), device=device, dtype=torch.float32)
            bi = _xb_bundle("weapon", wname, (wzero, wzero, wzero))
            d = _xb_record_draw(1, bi, wslots, wsel,
                                [g[0] for g in wgeo], [g[1] for g in wgeo],
                                [g[2] for g in wgeo], b0, B)
            ref = (torch.stack([pm_place(wzero, wents[i], wslots,
                                         per_slot=wgeo[i][0])
                                for i in range(B)]),
                   torch.stack([pm_rotate_dirs(wzero, wents[i], wslots,
                                               per_slot=wgeo[i][1])
                                for i in range(B)]),
                   torch.stack([pm_rotate_dirs(wzero, wents[i], wslots,
                                               per_slot=wgeo[i][2])
                                for i in range(B)]))
            _xb_check_draw(d, B, b0, ref)

    def _xb_players_anim(B, b0, per_frame, rec):
        """_xb_players with the poses recorded as anim ids instead of skinned:
        the same draws, slots and order as playermodel_pass, and the same
        cache behaviour as pm_slot_geom / pm_weapon_geom (simulated)."""
        if HV_FRAMES:
            raise SystemExit("REFUSED: --export-bundle with --hv-capture: "
                             "hypervisor bone poses are not exported for GPU "
                             "skinning; use --export-pose-stacks")
        used = sorted({e.get("_bundle") for f in per_frame for e in f
                       if e.get("_bundle")})
        for team in used:
            sel = [[(j, e) for j, e in enumerate(f)
                    if e.get("_bundle") == team] for f in per_frame]
            nslots = max(len(s_) for s_ in sel)
            if nslots == 0:
                continue
            b = PM_BUNDLES[team]
            ents_of = [[e for _j, e in s_] for s_ in sel]
            # pm_slot_geom(team, b, ents_of[i], nslots), frame by frame
            pids = []
            for i in range(B):
                row = []
                for k in range(nslots):
                    e = ents_of[i][k] if k < len(ents_of[i]) else None
                    pid = 0
                    if PM_CLIPS[0] is not None and e is not None \
                            and e.get("_clip") is not None:
                        t_eff, blk = _xb_sim_pose(team, b, e["_clip"], e["_t"])
                        if t_eff is not None:
                            pid = _xb_anim(e["_clip"], blk, t_eff) + 1
                    row.append(pid)
                pids.append(row)
            nv = int(b["pos"].shape[0])
            if int(b["tri"].shape[0]) * nslots == 0 or nslots * nv == 0:
                continue
            if not rec:
                continue
            bi = _xb_bundle("team", team, (b["pos"], b["nrm"], b["tan"]))
            _xb_record_ids(0, bi, nslots, sel, pids, b0, B)
        for wname in sorted({e.get("_weapon") for f in per_frame for e in f
                             if e.get("_weapon")}):
            wsel = [[(j, e) for j, e in enumerate(f)
                     if e.get("_weapon") == wname] for f in per_frame]
            wslots = max(len(s_) for s_ in wsel)
            if not wslots:
                continue
            wb = PM_WBUNDLES[wname]
            wnv = wb["loc"].shape[0]
            if int(wb["tri"].shape[0]) * wslots == 0:
                continue
            wents = [[e for _j, e in s_] for s_ in wsel]
            _xb_sim_init()
            pids = [[_xb_weapon_anim(wb, wents[i][k] if k < len(wents[i])
                                     else None) for k in range(wslots)]
                    for i in range(B)]
            if not any(p for row in pids for p in row):
                continue
            if not rec:
                continue
            wzero = torch.zeros((wnv, 3), device=device, dtype=torch.float32)
            bi = _xb_bundle("weapon", wname, (wzero, wzero, wzero))
            _xb_record_ids(1, bi, wslots, wsel, pids, b0, B)

    def _xb_window(mvp, eye, fwd, tsec):
        """render_window's decision skeleton (80_render_window.py:15-102,
        :3311-3360, 40_post_chain.py:880-884)."""
        rec = _XB["record"]
        B = int(mvp.shape[0])
        b0 = int(VS_FRAME0[0])
        call = _XB["call"]
        per_frame_visible = cluster_visibility(mvp)
        _ck = 1 if args.lod_per_frame else CHUNK
        chunk0 = len(_XB["chunks"])
        any_real = False
        if rec:
            mvp_c, eye_c, fwd_c = (mvp.detach().float().cpu().numpy(),
                                   eye.detach().float().cpu().numpy(),
                                   fwd.detach().float().cpu().numpy())
            ts_c = (tsec.detach().float().cpu().numpy() if tsec is not None
                    else np.zeros(B, np.float32))
        for c0 in range(0, B, _ck):
            c1 = min(c0 + _ck, B)
            vis = per_frame_visible[c0:c1]
            if args.occlusion:
                vis = occlusion_refine(mvp[c0:c1], vis)
            visible = vis.any(dim=0)
            idx = visible.nonzero().squeeze(1)
            if args.no_lod:
                lvl = torch.zeros(len(idx), dtype=torch.long, device=device)
            else:
                dist = (centers[idx] - eye[c0:c1].mean(dim=0)).norm(dim=1)
                lvl = torch.bucketize(dist, lod_dist[1:], right=True)
            empty = not any(bool((lvl == lv).any()) for lv in range(n_levels))
            any_real = any_real or not empty
            if not rec:
                continue
            rng, nfaces = _xb_vis_ranges(idx, lvl)
            # the chunk's LOD eye exactly as torch computes it (80:54) --
            # camera data the GPU decision (cull_lod.comp) takes as input
            _XB["chunk_eye"].append(
                eye[c0:c1].mean(dim=0).detach().float().cpu().numpy())
            roff = sum(len(r) for r in _XB["ranges"])
            if args.export_vis_ranges:
                _XB["ranges"].append(rng)
            else:                   # decided on the GPU (manifest "cull")
                roff, rng = 0, rng[:0]
            ci = len(_XB["chunks"])
            _XB["chunks"].append([call, b0 + c0, b0 + c1, roff, len(rng),
                                  int(empty), int(len(idx)), nfaces])
            _XB["chunk_t"].append(float((VS_FRAME0[0] + c0) * VS_DT))
            # the sky camera torch uses for these frames: the CHUNK's own
            # mvp (render_window sets SKY_MVP = mvp[c0:c1] per chunk since
            # FIXES.md #2), inverted with the chunk's batch shape on the
            # render device -- 45_sky.py:30.
            sky_m = mvp[c0:c1]
            sky_inv = torch.linalg.inv(sky_m.float()).cpu().numpy()
            sky_m = sky_m.detach().float().cpu().numpy()
            for k in range(c1 - c0):
                r = b0 + c0 + k
                _XB["row2f"][r] = len(_XB["frames"])
                _XB["frames"].append(dict(
                    row=r, call=call, chunk=ci, empty=int(empty),
                    mvp=mvp_c[c0 + k], eye=eye_c[c0 + k], fwd=fwd_c[c0 + k],
                    tsec=ts_c[c0 + k], sky_mvp=sky_m[k], sky_inv=sky_inv[k],
                    tick=int(rows[r].get("tick", -1)) if 0 <= r < len(rows)
                    else -1,
                    agent=int(ROW_AGENT[r]), fidx=int(ROW_FIDX[r]),
                    pad=int(bool(ROW_PAD[r]))))
        if rec:
            _XB["calls"].append([b0, B, chunk0, len(_XB["chunks"]) - chunk0,
                                 len(_XB["draws"]), 0])
        # playermodel_pass runs only when some inner chunk drew world
        # geometry (80_render_window.py:3336-3352) -- and only then does
        # pm_script advance.
        if any_real:
            _xb_players(B, b0)
        if rec:
            _XB["calls"][-1][5] = len(_XB["draws"]) - _XB["calls"][-1][4]
            for i in range(B):
                r = b0 + i
                fr = _XB["frames"][_XB["row2f"][r]]
                fr["flash"] = (float(row_flash_alpha(rows[r]))
                               if 0 <= r < len(rows) else 0.0)
            _XB["check"]["calls"] += 1

    def _xb_hud(sw, sh):
        """Per-frame HUD pixels exactly as hud_apply draws them in the
        session sink (89_hud.py): the same segment builder and the same
        _hud_draw_segments on a blank frame, read back as the set of
        painted pixels. Frames the sink does not HUD get none."""
        col = np.zeros((len(_XB["frames"]), 3), np.uint8)
        px = []
        for fi, fr in enumerate(_XB["frames"]):
            if SESSION is None or not args.session_out or fr["pad"]:
                px.append(np.zeros((0, 2), np.int32))
                continue
            ai, f0 = fr["agent"], fr["fidx"]
            doc = _hud_doc(ai)
            if doc is None:
                px.append(np.zeros((0, 2), np.int32))
                continue
            blank = torch.zeros((1, sh, sw, 3), dtype=torch.uint8)
            if doc.get("scheme") == "ac":
                segs, color = _hud_ac_rows(doc, f0, 1, sw, sh), HUD_AMBER
            else:
                segs, _ab = _hud_cs2_rows(doc.get("rows", []), f0, 1, sw, sh)
                color = HUD_GREEN
            painted = _hud_draw_segments(blank, segs,
                                         torch.full((3,), 255,
                                                    dtype=torch.uint8))
            yx = painted[0].any(-1).nonzero().numpy().astype(np.int32)
            px.append(yx)
            col[fi] = color.numpy()
        return px, col

    def _xb_schedule():
        """90_selftestsb.py:787-800, verbatim."""
        if SESSION is not None and args.unclamped_session_batches:
            return [(b, min(args.batch, len(rows) - b))
                    for b in range(0, len(rows), args.batch)]
        if SESSION is not None:
            return [(a0 + o, min(args.batch, n - o))
                    for (a0, n) in AGENT_SPAN
                    for o in range(0, n, args.batch)]
        return [(b, min(args.batch, len(rows) - b))
                for b in range(0, len(rows), args.batch)]

    def _xb_outputs():
        """The sinks 90_selftestsb would open, with the exact ffmpeg argv."""
        if SESSION is not None and not args.benchmark and not args.session_out:
            raise SystemExit(
                "REFUSING: --session renders many agents and --out names ONE "
                "mp4 (90_selftestsb.py:291); pass --session-out DIR.")
        out = {"png": None}
        if args.png_dir:
            out["png"] = {"dir": args.png_dir, "every": int(args.png_every),
                          "name": ("{dir}/a{agent:02d}/f{fidx:05d}.png"
                                   if SESSION is not None
                                   else "{dir}/f{frame:05d}.png")}
        bench = bool(args.benchmark) or SESSION is not None
        sw, sh = (globals().get("FSR_OUT_PRE") or (args.width, args.height))
        if SESSION is not None and args.session_out:
            import imageio_ffmpeg as _iff
            agl = SESSION["agents"] if isinstance(SESSION, dict) else SESSION
            ags = []
            for ai, a in enumerate(agl):
                fr = [i for i in range(len(rows))
                      if ROW_AGENT[i] == ai and not ROW_PAD[i]]
                path = f"{args.session_out}/{str(a.get('id', ai))}.mp4"
                ags.append({
                    "index": ai, "id": str(a.get("id", ai)), "path": path,
                    "n": len(fr), "rows": [fr[0], fr[-1] + 1] if fr else [0, 0],
                    "hud_json": a.get("hud_json"),
                    "argv": [_iff.get_ffmpeg_exe(), "-v", "error", "-y",
                             "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{sw}x{sh}", "-r", str(args.fps),
                             "-i", "-", *_encoder_argv([]),
                             "-pix_fmt", "yuv420p", path]})
            out.update(kind="session", agents=ags, size=[sw, sh])
        elif not bench:
            try:
                import imageio_ffmpeg as _iff
                ffbin = _iff.get_ffmpeg_exe()
            except ImportError:
                ffbin = "ffmpeg"
            out.update(kind="single", path=args.out, size=[args.width,
                                                           args.height],
                       rows=[0, len(rows)],
                       argv=[ffbin, "-hide_banner", "-loglevel", "error",
                             "-y", "-f", "rawvideo", "-pixel_format",
                             "rgb24", "-video_size",
                             f"{args.width}x{args.height}",
                             "-framerate", str(min(args.fps, 60)), "-i", "-",
                             *_encoder_argv(["-c:v", "libx264", "-preset",
                                             "fast", "-crf", "18"]),
                             "-pix_fmt", "yuv420p", args.out])
        else:
            out.update(kind="none", size=[sw, sh])
        return out, sw, sh

    # Names the pass modules read that are DECISIONS (replaced by per-frame
    # records), per-run report state (not rendering inputs), or exported
    # through a dedicated section rather than as a raw namespace value.
    _XB_DECISIONS = {
        "pm_entities_for_frame": "sched/pm_inst_* (entities placed per frame)",
        "pm_script": "sched/pm_inst_* pose ids (clip + phase chosen, frame order)",
        "pm_slot_geom": "static/pm.*.pose_* + sched/pm_inst_i[:,3]",
        "pm_place_batch": "sched/pm_inst_f (cos, sin, x, y, z) + players.S",
        "pm_rotate_dirs_batch": "sched/pm_inst_f (cos, sin)",
        "pm_place": "sched/pm_inst_f (weapons)",
        "pm_rotate_dirs": "sched/pm_inst_f (weapons)",
        "pm_weapon_geom": "static/pm.weapon.*.pose_*",
        "pm_pages": "static/pm.team.*.page*",
        "pm_weapon_pages": "static/pm.weapon.*.page*",
        "_pm_load": "players section",
        "PM_BUNDLES": "players.bundles",
        "PM_WBUNDLES": "players.bundles (kind weapon)",
        "row_flash_alpha": "frames/flash",
        "rows": "frames/* (per-row records)",
        "VS_FRAME0": "frames/row, sched/calls[:,0]",
        "frame_print": "report only",
        "_vm_frame_report": "report only (viewmodel ABSENT line)",
        "PM_EVENT_COUNT": "report only", "ANIM_DRIVEN": "report only",
        "PM_ANIM_MOVED": "report only", "PM_CLIPS_NOTE": "report only",
        "PM_WEAPON_NOTE": "report only", "PM_WEAPON_PX": "report only",
        "_weather_needs_famside": "report only (prints the weather gap)",
        "args": "manifest args", "torch": "python module", "device": "CUDA device",
        "SKY_MVP": "frames/sky_mvp + frames/sky_inv",
        "args_json": "manifest args (dump-only fallback key)",
        "SF_COMBO_json": "globals SF_COMBO (dump-only fallback key)",
        "gt_dfg_lut": "globals GT_DFG_LUT (dump-only fallback key)",
        "EXT2_NAMES": "globals EXT2 dict keys (dump-only fallback key)",
        "EXT2_COLS": "globals EXT2 dict values (dump-only fallback key)",
    }

    def _xb_globals(W, reads):
        """Every namespace key some pass module reads (+ world geometry),
        serialized; derived values (callables the passes invoke) evaluated
        with the renderer's own function."""
        G = globals()
        state = _xb.STATE_KEYS | _xb.aov_names()
        names = set()
        for r in reads.values():
            names.update(r["ns"])
            names.update(k for k in r.get("literals", ()) if k in G)
        out, derived = {}, {}
        for n in sorted(names):
            if n in _XB_DECISIONS:
                continue
            if n not in G:
                if n in state:
                    continue             # a pass-state / AOV name
                out[n] = None            # absent in this run, as in the ns
                continue
            v = G[n]
            if n == "_gt_build_dfg_lut" and G.get("GT_DFG_LUT") is None:
                derived["GT_DFG_LUT"] = "_gt_build_dfg_lut()"
                out["GT_DFG_LUT"] = W.tree("static", "GT_DFG_LUT", v())
                out[n] = {"callable": n, "result": "GT_DFG_LUT"}
                continue
            if n == "_sf_fog_cb" and callable(v):
                try:
                    res = v()
                except Exception as e:                      # noqa: BLE001
                    res = {"error": repr(e)}
                derived["_sf_fog_cb()"] = "dict, as passes_geom._fx_static reads it"
                out[n] = {"callable": n, "result": W.tree("static",
                                                          "_sf_fog_cb", res)}
                continue
            if n == "_aoproxy_set_for" and callable(v) \
                    and G.get("AOPROXY_SET") is not None:
                out[n] = {"callable": n, "result": "AOPROXY_SET (cached by "
                          "the first _aoproxy_set_for call: "
                          "cs2filt_reachability_selftest's synthetic "
                          "wpos, 13_part.py:123)"}
                continue
            if n == "_aoproxy_set_for" and callable(v):
                out[n] = {"callable": n, "gap": (
                    "AOPROXY_SET is cached by torch's first _aoproxy_set_for "
                    "call; nothing built it before export"
                    + ("" if not args.dirocc else " -- AND --dirocc IS ON"))}
                continue
            if n in out:
                continue
            out[n] = W.tree("static", n, v)
        return out, derived

    def _xb_world(W):
        """Static world geometry the (unported) cluster_visibility /
        lod_select passes and the raster read."""
        global _XB_FACE0
        face0, tabs = _xb_level_tables()
        _XB_FACE0 = face0
        g = {}
        for nm, t in tabs.items():
            g[nm] = W.tree("static", nm, t)
        del tabs
        g["LOD_FACE0"] = W.tree("static", "LOD_FACE0",
                                np.array(face0, np.int64))
        # FIXES.md #8: the engine post chain as the exact per-channel table
        # tone_encode.comp / pm_composite.comp read in mode 2 (built by
        # torch's own _tone_encode). Absent when the legacy path is active.
        from vk_render import tone_lut as _tl
        _tmode = _tl.tone_mode(globals())
        if _tmode == 2:
            _lf, _lu = _tl.tone_lut_engine(globals())
            g["TONE_LUT_F"] = W.tree("static", "TONE_LUT_F", _lf)
            g["TONE_LUT_U8"] = W.tree("static", "TONE_LUT_U8", _lu)
        elif _tmode == 3:
            # FIXES.md #15b: --engine-exposure on. vkr_render runs the same
            # engine_post.comp / ae_frame.comp / ae_lum.comp as the Python
            # passes; it gets the EnginePost push block as the exact bytes the
            # Python side packs, the colour-correction volume, and the
            # controller's construction parameters (72_scope.py _ae_new).
            _ep = np.frombuffer(_tl.engine_params(globals()), dtype=np.int32)
            g["ENGINE_POST_PARAMS"] = W.tree("static", "ENGINE_POST_PARAMS",
                                             _ep.copy())
            # CC_LUT itself is written by the generic namespace export (the
            # Python pass reads ns.get("CC_LUT")): static/CC_LUT, float32
            # (n,n,n,3), absent when --post-cc is not given.
            _ae0 = _ae_new()
            g["AE_PARAMS"] = W.tree("static", "AE_PARAMS", np.array(
                [float(_ae0.lo), float(_ae0.hi), float(_ae0.scale),
                 float(_ae0.up), float(_ae0.down), float(_ae0.smooth),
                 _ae_tm.AE_KEY, _ae_tm.AE_INITIAL]
                + list(_ae_tm.AE_HISTORY_WEIGHTS), np.float32))
        for nm in ("VS_VPOS_H", "uvs", "uvs2", "vcolor", "VPAINT", "lmattr",
                   "centers", "radii", "centers_h", "lod_dist",
                   "level_begin", "level_counts", "n_levels", "CHUNK",
                   "VS_ON", "UVSTAGE_ON", "VS_DT"):
            g[nm] = W.tree("static", nm, globals().get(nm))
        if args.occlusion:
            for nm in ("vertices_h", "occ_used", "occluder_faces",
                       "corners_h", "HIZ_H", "HIZ_W"):
                g[nm] = W.tree("static", nm, globals().get(nm))
        if UVSTAGE_ON:
            # render_window:126-147 per chunk on uvs[used]; every op there
            # is per-vertex, so evaluating it on ALL vertices once and
            # indexing by `used` is the identical value. foliage_uv_animation
            # depends on the chunk time and is NOT folded in (gap).
            _selv = torch.ones(len(uvs), dtype=torch.long, device=device)
            if args.secondary_uv == "material":
                _sv = torch.zeros(len(vertices), device=device)
                for _c in range(3):
                    _sv[faces0[:, _c]] = face_sec_0
                _selv = (_sv + 1).long()
            elif args.secondary_uv != "off":
                _selv = torch.full((len(uvs),), int(args.secondary_uv),
                                   dtype=torch.long, device=device)
            g["UV_SEL_ALL"] = W.tree("static", "UV_SEL_ALL", _selv)
            g["UV_ATTR_ALL"] = W.tree("static", "UV_ATTR_ALL",
                                      vsx.secondary_uv(uvs, uvs2, _selv,
                                                       None))
        return g

    def _np(t, dt):
        t = t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)
        return np.ascontiguousarray(t.astype(dt))

    def _xb_palette_map(skin, ids):
        """skin_anim.bone_transforms' join, precomputed per (bundle, clip):
        >= 0 the rig track of a palette bone the clip poses; -1 identity
        (unsubstituted orphan); <= -2 copy palette bone (-m - 2) (the
        nearest posed ancestor that is in the palette)."""
        pal = list(skin["palette"])
        pidx = {nm: i for i, nm in enumerate(pal)}
        anc = skin.get("palette_ancestors") or [[]] * len(pal)
        m = []
        for i, nm in enumerate(pal):
            if nm in ids:
                m.append(ids.index(nm))
                continue
            chain = [c for c in (anc[i] or []) if c in ids and c in pidx]
            m.append(-(pidx[chain[0]]) - 2 if chain else -1)
        return np.asarray(m, np.int32)

    def _xb_anim_static(W, tag, kind, b):
        """What pm_skin.comp needs, in pm_pose_arrays' own frames: `loc`
        (SOURCE axes) and nrm/tan mapped back to source axes, the skin
        binding, the dead-vertex mask (sum of weights <= 1e-6, computed here
        exactly as torch computes it), the palette binds and, per exported
        clip, the palette join. Weapons: the part of each vertex and each
        part's root bind + rig socket (pm_weapon_geom)."""
        skin = b["skin"]
        nrm = _pm_to_src_axes_np(_np(b["nrm"], np.float32))
        tan = _pm_to_src_axes_np(_np(b["tan"], np.float32))
        A = {"loc": W.put("static", f"{tag}.loc", _np(b["loc"], np.float32)),
             "nrm_src": W.put("static", f"{tag}.nrm_src",
                              np.ascontiguousarray(nrm)),
             "tan_src": W.put("static", f"{tag}.tan_src",
                              np.ascontiguousarray(tan))}
        if kind == "team":
            idx = _np(skin["index"], np.int64)
            wgt = _np(skin["weight"], np.float32)
            idx = idx.reshape(idx.shape[0], -1)
            wgt = wgt.reshape(wgt.shape[0], -1)
            dead = (wgt.astype(np.float64).sum(1, keepdims=True) <= 1e-6)
            maps = np.stack([_xb_palette_map(skin, list(blk["bone_ids"]))
                             for _c, blk in _XB["clips"]]) \
                if _XB["clips"] else np.zeros((0, len(skin["palette"])),
                                              np.int32)
            A.update({
                "index": W.put("static", f"{tag}.skin_index",
                               idx.astype(np.int32)),
                "weight": W.put("static", f"{tag}.skin_weight", wgt),
                "dead": W.put("static", f"{tag}.skin_dead",
                              dead[:, 0].astype(np.int32)),
                "bind_t": W.put("static", f"{tag}.bind_t",
                                _np(skin["bind_t"], np.float32)),
                "bind_q": W.put("static", f"{tag}.bind_q",
                                _np(skin["bind_q"], np.float32)),
                "maps": W.put("static", f"{tag}.palette_maps", maps),
                "npal": len(skin["palette"]), "K": int(idx.shape[1])})
        else:
            pal = list(skin["palette"])
            if b.get("_sockets") is not None:
                parts = [b["_sockets"][k] for k in ("L", "R")]
                part = _np(b["_vside"], np.int32)
            else:
                parts = [("weapon_offset", "wpn")]
                part = np.zeros(int(b["loc"].shape[0]), np.int32)
            roots = []
            for root, _sock in parts:
                ai = pal.index(root)
                roots.append(np.concatenate([
                    _np(skin["bind_t"][ai], np.float32),
                    _np(skin["bind_q"][ai], np.float32)]))
            A.update({
                "part": W.put("static", f"{tag}.part", part),
                "root_bind": W.put("static", f"{tag}.root_bind",
                                   np.stack(roots).astype(np.float32)),
                "sockets": [sk for _r, sk in parts]})
        return A

    def _xb_anims_static(W):
        """sched-independent tables of every exported (clip, t): its clip's
        parents and socket tracks, and the torch-sampled local bones."""
        socks = ["wpn"] + [PM_HAND_SOCKETS[k] for k in ("L", "R")]
        par, poff, ntr, cs_ = [], [0], [], []
        for clip, blk in _XB["clips"]:
            p_ = [int(x) for x in blk["parents"]]
            par.extend(p_)
            poff.append(len(par))
            ntr.append(len(p_))
            cs_.append([(-1 if _anim.bone_track(blk, sn) is None
                         else int(_anim.bone_track(blk, sn))) for sn in socks])
        aoff, ac, at, aq = [0], [], [], []
        for ci, tt, qq in _XB["anims"]:
            ac.append(ci)
            at.append(tt.reshape(-1, 3))
            aq.append(qq.reshape(-1, 4))
            aoff.append(aoff[-1] + tt.shape[0])
        cat = (lambda L_, w: np.concatenate(L_).astype(np.float32) if L_
               else np.zeros((0, w), np.float32))
        return {
            "sockets": socks,
            "clip_parents": W.put("static", "pm.anim.clip_parents",
                                  np.asarray(par, np.int32)),
            "clip_poff": W.put("static", "pm.anim.clip_poff",
                               np.asarray(poff, np.int32)),
            "clip_sock": W.put("static", "pm.anim.clip_sock",
                               np.asarray(cs_, np.int32).reshape(-1, 3)),
            "clip_names": [c["clip"] for c, _b in _XB["clips"]],
            "anim_clip": W.put("static", "pm.anim.anim_clip",
                               np.asarray(ac, np.int32)),
            "anim_off": W.put("static", "pm.anim.anim_off",
                              np.asarray(aoff, np.int32)),
            "anim_t": W.put("static", "pm.anim.anim_t", cat(at, 3)),
            "anim_q": W.put("static", "pm.anim.anim_q", cat(aq, 4)),
            "n_anims": len(_XB["anims"]), "n_clips": len(_XB["clips"])}

    def _xb_players_static(W):
        """Per bundle: topology, uv, material of triangle, texture pages
        (pm_pages / pm_weapon_pages, as passes_players.Mesh uploads them)
        and the unique pose stack (pose 0 = base)."""
        out = []
        for bi, Bd in enumerate(_XB["bundles"]):
            kind, name = Bd["kind"], Bd["name"]
            b = PM_BUNDLES[name] if kind == "team" else PM_WBUNDLES[name]
            tag = f"pm.{kind}.{name}"
            pages = []
            for mi in range(len(b["materials"])):
                pg = (pm_pages(name, mi) if kind == "team"
                      else pm_weapon_pages(name, mi))
                pages.append(W.tree("static", f"{tag}.page{mi}", pg))
            P = Bd["poses"]
            poses = {}
            for w, what in enumerate(("pos", "nrm", "tan")):
                poses[what] = W.put("static", f"{tag}.pose_{what}",
                                    np.stack([p[w] for p in P]))
            ent = {}
            if not args.export_pose_stacks:
                ent["anim"] = _xb_anim_static(W, tag, kind, b)
            out.append({
                **ent,
                "kind": kind, "name": name,
                "nv": int(P[0][0].shape[0]),
                "ntri": int(b["tri"].shape[0]),
                "nmat": len(b["materials"]),
                "n_poses": len(P),
                "tri": W.put("static", f"{tag}.tri", b["tri"]),
                "uv": W.put("static", f"{tag}.uv", b["uv"]),
                "mat_of_tri": W.put("static", f"{tag}.mat_of_tri",
                                    b["mat_of_tri"]),
                "pages": pages, "poses": poses,
                "pose0": ("bind (bundle pos/nrm/tan)" if kind == "team"
                          else "zeros (no socket pose)")})
        return out

    def _xb_pass_table(reads):
        """VK_PASSES in pipeline order, the module that fills each entry, and
        the formula inputs (ns keys + args) it reads."""
        owner = {}
        for mod, r in reads.items():
            for p in r["passes"]:
                owner.setdefault(p, mod)
        out = []
        # The registry as it stands AFTER every pass module's register():
        # under --backend torch nothing registered, so entries a module adds
        # (passes_surf's "sfam") are applied here from its INSERT_AFTER.
        for name in _xb.pipeline_order(VK_PASSES):
            mod = owner.get(name)
            ent = {"name": name, "module": mod,
                   "status": "ported" if mod else "unported"}
            if mod:
                ent["reads_ns"] = reads[mod]["ns"]
                ent["reads_args"] = reads[mod]["args"]
            out.append(ent)
        return out

    def _xb_push_constants(reads):
        """Push-constant values that are pure functions of run constants,
        computed with the pass modules' own formulas (python double, then
        float32 at the pack). Everything else is given by its formula
        inputs (globals + args) under passes[i].reads_*."""
        pc = {}
        if globals().get("SKY_CUBE") is not None:
            th = float(getattr(args, "sky_cube_zrot", 115.0) or 115.0) \
                * 3.141592653589793 / 180.0
            pc["sky_pass"] = {
                "layout": "<IIIifffII B,H,W,N,cos,sin,SKY_LEVEL,write_aov,tb1",
                "N": int(SKY_CUBE.shape[1]),
                "cos": float(np.float32(math.cos(th))),
                "sin": float(np.float32(math.sin(th))),
                "SKY_LEVEL": float(np.float32(float(SKY_LEVEL))),
                "tb1": 1 if args.lod_per_frame else 0,
                "note": "inverse = frames/sky_inv (torch's own CUDA inverse "
                        "of the chunk's mvp, FIXES.md #2); gemm when the "
                        "chunk is one frame"}
        if args.playermodels:
            def v3(x):
                return [float(t) for t in np.asarray(
                    _xb.to_np(x), np.float32).reshape(-1)[:3]]
            VOL = globals().get("VOL")
            pc["playermodels.vm_gt_shade"] = {
                "layout": "<4f4f4f4f6i sun_dir,0 SUN_COLOR,0 SUN_AMBIENT,0 "
                          "VOL_LO,VOL_INV N,quality,has_vol,D,H,W",
                "sun_dir": v3(sun_dir), "SUN_COLOR": v3(SUN_COLOR),
                "SUN_AMBIENT": v3(SUN_AMBIENT),
                "VOL_LO": (v3(VOL_LO) if VOL is not None else [0.0] * 3),
                "VOL_INV": (float(np.float32(VOL_INV)) if VOL is not None
                            else 0.0),
                "quality": int(args.shader_quality),
                "has_vol": int(VOL is not None),
                "vol_dhw": ([int(s) for s in VOL.shape[2:5]]
                            if VOL is not None else [0, 0, 0])}
        return pc

    def _xb_run():
        t_start = time.time()
        root = args.export_bundle
        if os.path.exists(os.path.join(root, "manifest.json")):
            raise SystemExit(f"REFUSED: --export-bundle {root} already holds "
                             f"a bundle; give an empty directory")
        print(f"EXPORT BUNDLE -> {root}", flush=True)

        # ---- warm-up call (state only), BEFORE anything is written ----
        warm = min(args.batch, len(rows))
        sched = _xb_schedule()
        # The warm-up is the REAL one (90_selftestsb.py:363-371): it is the
        # only render whose results are setup state -- pm_script advances
        # through rows [0, warm), and lazily built globals the passes read
        # are created by it (AOPROXY_SET is normally ALREADY cached by
        # cs2filt_reachability_selftest in 90_selftests, which is why this
        # stage runs after it; otherwise the warm-up synthesises it from the first
        # chunk's per-pixel wpos, GT_DFG_LUT by gt_env_brdf). Rendering it
        # is the only way to get those values exactly; its frames are
        # discarded, as in a real run.
        WARMING_UP[0] = True
        _XB["record"], _XB["call"] = False, -1
        try:
            _ = RENDER_WINDOW(mvps[:warm], eyes[:warm], FWD[:warm],
                              TIME_S[:warm])
            torch.cuda.synchronize()
            del _
        except torch.cuda.OutOfMemoryError as e:
            # A real render may skip a failed warm-up (90_selftestsb), but a
            # bundle may NOT: the warm-up builds setup state the bundle
            # records (AOPROXY_SET, _WATER_NOISE, pm_script's state), so
            # continuing wrote a silently wrong bundle. Nothing has been
            # written yet (the writer starts below), so refuse cleanly.
            raise SystemExit(
                f"REFUSED: --export-bundle: the torch warm-up render ran out "
                f"of GPU memory ({e.__class__.__name__}); its setup state "
                f"(AOPROXY_SET, _WATER_NOISE, player script state) would be "
                f"missing from the bundle. Nothing was written to {root}. "
                f"Free the GPU or lower --batch and re-export.")
        WARMING_UP[0] = False
        torch.cuda.empty_cache()

        W = _xb.BundleWriter(root)
        reads = _xb.all_pass_reads()
        outputs, sw, sh = _xb_outputs()
        world = _xb_world(W)
        t_static = time.time()
        _XB["record"] = True
        for index, (begin, bsz) in enumerate(sched):
            VS_FRAME0[0] = begin
            _XB["call"] = index
            _xb_window(mvps[begin:begin + bsz], eyes[begin:begin + bsz],
                       FWD[begin:begin + bsz], TIME_S[begin:begin + bsz])
        t_walk = time.time()

        G, derived = _xb_globals(W, reads)
        G.update(world)
        players = {"S": float(np.float32(S)),
                   "mode": ("pose-stacks" if args.export_pose_stacks
                            else "gpu-skin"),
                   "pose_column": ("pose id into the bundle's pose stack "
                                   "(0 = base)" if args.export_pose_stacks
                                   else "anim id + 1 into players.anims "
                                   "(0 = the bundle's base pose: bind for a "
                                   "team, zeros for a weapon)"),
                   "bundles": _xb_players_static(W),
                   "draw_order": "per call: teams sorted by name, then "
                                 "weapons sorted by name (75_playermodel.py)",
                   "formula": "29_part.py:455-483 in float32, no FMA: "
                              "r0=a2*s+a0*c; r2=a2*c-a0*s; pos=((r0+y)*S, "
                              "(a1+z)*S, (r2+x)*S); nrm/tan=(r0,a1,r2) on the "
                              "pose's nrm/tan; slots without an instance = 0"}
        if not args.export_pose_stacks:
            players["anims"] = _xb_anims_static(W)

        # ---- frames/ ----
        Fr = _XB["frames"]
        F = len(Fr)
        hud_px, hud_col = _xb_hud(sw, sh)
        ib = np.zeros(F, np.int64)
        ic = np.zeros(F, np.int64)
        inst_i = np.array(_XB["inst_i"], np.int64).reshape(-1, 6)
        if len(inst_i):
            order = np.argsort(inst_i[:, 0], kind="stable")
            inst_i = inst_i[order]
            inst_f = np.array(_XB["inst_f"], np.float32).reshape(-1, 5)[order]
            cnt = np.bincount(inst_i[:, 0], minlength=F)
            ic[:] = cnt
            ib[1:] = np.cumsum(cnt)[:-1]
        else:
            inst_f = np.zeros((0, 5), np.float32)
        hb = np.zeros(F, np.int64)
        hc = np.array([len(p) for p in hud_px], np.int64)
        if F:
            hb[1:] = np.cumsum(hc)[:-1]
        stackf = lambda k, dt: np.array([fr[k] for fr in Fr], dt)  # noqa: E731
        fdesc = {}
        for k, dt, note in (
                ("row", np.int64, "absolute row (camera pose) index"),
                ("tick", np.int64, "demo tick of the row"),
                ("call", np.int64, "render_window call (sched/calls)"),
                ("chunk", np.int64, "inner world chunk (sched/chunks)"),
                ("empty", np.uint8, "1 = chunk sees ZERO world faces: torch "
                                    "emits a BLACK uint8 frame (no sky, no "
                                    "post chain) and +inf depth"),
                ("agent", np.int64, "session agent (0 single)"),
                ("fidx", np.int64, "frame index within the agent's video"),
                ("pad", np.uint8, "padding row (rendered, never written)"),
                ("mvp", np.float32, "(4,4) clip = mvp @ [p,1]"),
                ("eye", np.float32, "(3,) metres"),
                ("fwd", np.float32, "(3,)"),
                ("tsec", np.float32, "TIME_S row"),
                ("sky_mvp", np.float32, "SKY_MVP row torch's sky uses "
                                        "(the frame's own mvp)"),
                ("sky_inv", np.float32, "torch.linalg.inv of it, computed "
                                        "on the render device with the "
                                        "chunk's batch shape"),
                ("flash", np.float32, "flashbang whiteout alpha "
                                      "(row_flash_alpha), 0 = none")):
            fdesc[k] = {"array": W.put("frames", k, stackf(k, dt)),
                        "note": note}
        for k, a, note in (
                ("pm_inst_begin", ib, "first sched/pm_inst_* row"),
                ("pm_inst_count", ic, "player instances this frame"),
                ("hud_px_begin", hb, "first sched/hud_px row"),
                ("hud_px_count", hc, "HUD pixels this frame"),
                ("hud_color", hud_col, "(3,) uint8 HUD colour")):
            fdesc[k] = {"array": W.put("frames", k, a), "note": note}

        # ---- sched/ ----
        rngs = (np.concatenate(_XB["ranges"]) if _XB["ranges"]
                else np.zeros((0, 2), np.int64))
        sdesc = {
            "calls": {"array": W.put("sched", "calls", np.array(
                _XB["calls"], np.int64).reshape(-1, 6)),
                "cols": ["row_begin", "n", "chunk_begin", "chunk_count",
                         "draw_begin", "draw_count"]},
            "chunks": {"array": W.put("sched", "chunks", np.array(
                _XB["chunks"], np.int64).reshape(-1, 8)),
                "cols": ["call", "row0", "row1", "range_begin", "range_count",
                         "empty", "n_visible_clusters", "n_faces"]},
            "chunk_t": {"array": W.put("sched", "chunk_t", np.array(
                _XB["chunk_t"], np.float64), keep_f64=True),
                "note": "(VS_FRAME0+c0)*VS_DT: vertex_stage / foliage-uv time"},
            "chunk_eye": {"array": W.put("sched", "chunk_eye", np.array(
                _XB["chunk_eye"], np.float32).reshape(-1, 3)),
                "note": "torch eye[c0:c1].mean(0) per chunk: the LOD eye "
                        "of the GPU decision (cull_lod.comp)"},
            "pm_draws": {"array": W.put("sched", "pm_draws", np.array(
                _XB["draws"], np.int64).reshape(-1, 4)),
                "cols": ["call", "kind(0 team,1 weapon)", "bundle", "nslots"]},
            "pm_inst_i": {"array": W.put("sched", "pm_inst_i", inst_i),
                          "cols": ["frame", "draw", "slot", "pose", "ent_j",
                                   "team(0 ct,1 t,-1)"]},
            "pm_inst_f": {"array": W.put("sched", "pm_inst_f", inst_f),
                          "cols": ["cos", "sin", "x", "y", "z"]},
            "hud_px": {"array": W.put("sched", "hud_px", np.concatenate(
                hud_px) if hud_px else np.zeros((0, 2), np.int32)),
                "cols": ["y", "x"], "note": "display orientation, painted "
                "with frames/hud_color AFTER the frame leaves the "
                "renderer (session sink, before the mux)"},
        }
        gaps = []
        if args.export_vis_ranges:
            sdesc["vis_ranges"] = {
                "array": W.put("sched", "vis_ranges", rngs),
                "cols": ["face_begin", "face_count"],
                "note": "VERIFICATION ONLY (--export-vis-ranges): into "
                        "static/LOD_* (global face rows); concatenated in "
                        "order = render_window's sub_faces"}
        if VS_ON:
            gaps.append("VS_ON: vertex_stage(t) moves VS_VPOS per chunk; "
                        "positions are NOT exported (static/VS_VPOS_H is "
                        "bind). Port vertex_stage or extend the bundle.")
        if UVSTAGE_ON and args.foliage_uv_animation:
            gaps.append("--foliage-uv-animation: per-chunk uv scroll not "
                        "folded into UV_ATTR_ALL")
        if args.dirocc and globals().get("AOPROXY_SET") is None:
            gaps.append("--dirocc: AOPROXY_SET needs the first chunk's wpos")
        if args.viewmodel:
            gaps.append("--viewmodel: viewmodel pass decisions not exported")
        if args.decal_project == "on" or args.sprite_particles == "on":
            gaps.append("decal/sprite layers: per-chunk CPU inputs not "
                        "exported")
        manifest = {
            "schema": _xb.SCHEMA,
            "generator": "src/counter_strike_render/stages/82_vk_export.py",
            "dims": {"width": int(args.width), "height": int(args.height),
                     "H": int(H), "W": int(globals()["W"]),
                     "out_width": int(sw), "out_height": int(sh),
                     "supersample": int(args.supersample)},
            "fps": args.fps,
            "frames": {"count": F, "arrays": fdesc},
            "schedule": {
                "batch": int(args.batch),
                "inner_chunk": 1 if args.lod_per_frame else int(CHUNK),
                "lod_per_frame": bool(args.lod_per_frame),
                "warmup": {"rows": [0, warm], "rendered_by_torch": True,
                           "recorded": False,
                           "why": "setup state: pm_script advance, "
                                  "AOPROXY_SET, lazily built tables"},
                "calls": len(_XB["calls"]), "chunks": len(_XB["chunks"]),
                "tables": sdesc},
            "outputs": outputs,
            "args": _xb.args_json(args),
            "globals": G,
            "derived": derived,
            "decisions": _XB_DECISIONS,
            "cull": {"decided_on": "gpu",
                     "vis_ranges": bool(args.export_vis_ranges),
                     "note": "visibility / LOD / face order are computed "
                             "by the renderer from frames/mvp + "
                             "sched/chunk_eye (cull_lod.comp, "
                             "cull_expand.comp); chunks.range_* and "
                             "sched/vis_ranges are filled only with "
                             "--export-vis-ranges (verification)"},
            "world": {"n_levels": int(n_levels), "LOD_FACE0": _XB_FACE0,
                      "notes": [
                          "render_window compacts each chunk's faces with "
                          "torch.unique(return_inverse) before the raster; "
                          "triangle order and vertex values are unchanged, "
                          "so a raster over global vertex ids gives the "
                          "same (u, v, z/w, tri_id+1).",
                          "uv_attr = uvs[used] (UVSTAGE_ON false) or "
                          "UV_ATTR_ALL[used]."]},
            "players": players,
            "hud": {"drawn": SESSION is not None and bool(args.session_out),
                    "how": "pixels listed in sched/hud_px are set to "
                           "hud_color (89_hud.py _hud_draw_segments)"},
            "quirks": [
                "sky: each frame's sky uses its own camera (render_window "
                "sets SKY_MVP = mvp[c0:c1] per chunk; the frame-0 sky "
                "quirk was fixed, FIXES.md #2). frames/sky_* carry the "
                "matrix and the inverse torch computes for the chunk.",
                "empty-view chunk: black frame, +inf depth for the "
                "playermodel pass; if EVERY chunk of a call is empty the "
                "playermodel pass is skipped and pm_script does not "
                "advance (already reflected in the records).",
                "warm-up: 90_selftestsb renders rows [0, batch) once before "
                "the schedule; the exporter runs that same torch render, so "
                "pm_script state and lazily built globals (AOPROXY_SET: cached "
                "by 90_selftests' reachability selftest from SYNTHETIC wpos, "
                "a torch quirk reproduced as-is) are exactly a real run's. Its "
                "frames are not output and the C++ driver does not "
                "repeat it."],
            "passes": _xb_pass_table(reads),
            "push_constants": _xb_push_constants(reads),
            "pass_reads": reads,
            "gaps": gaps,
            "selfcheck": {"players_bitexact": dict(_XB["check"])},
        }
        miss = _xb.check_keys(manifest, reads)
        manifest["missing_keys"] = miss
        W.write_manifest(manifest)
        t_end = time.time()
        print(f"EXPORT BUNDLE wrote {root}: {F} frames, "
              f"{len(_XB['calls'])} calls, {len(_XB['chunks'])} chunks, "
              f"{len(rngs)} vis ranges, {len(inst_i)} player instances, "
              + (f"{sum(len(b['poses']) for b in _XB['bundles'])} unique "
                 f"poses, " if args.export_pose_stacks else
                 f"{len(_XB['anims'])} unique (clip, t) samples "
                 f"({len(_XB['clips'])} clips; GPU-skinned), ") +
              f"{len(W.table)} arrays, {W.nbytes / 2**20:.1f} MiB; "
              f"warm-up + world static {t_static - t_start:.1f}s, walk "
              f"{t_walk - t_static:.1f}s, write {t_end - t_walk:.1f}s; "
              f"player check {_XB['check']}; missing keys {miss or 'none'}",
              flush=True)
        if _XB["check"]["mismatch"]:
            raise SystemExit("EXPORT BUNDLE: player records do not "
                             "reproduce torch's placement bit-exactly")

    import hashlib                                     # noqa: E402
    import weakref                                     # noqa: E402
    _xb_run()
    raise SystemExit(0)
