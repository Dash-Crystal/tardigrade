# Weapon content: `weapons/` and `vm/`

How the renderer's two weapon content families were rebuilt on 2026-12-03, after the
provisioning host (`terul-cluster:/data/cs2-artifacts/work/{weapons,vm}`) and ws-1's
`~/content/` copy were gone.

| Family | What | Consumer | Production |
|---|---|---|---|
| `weapons/<bundle>.pt` | world (third-person) weapon, `space == "model-source-units"`, attach bone `weapon_offset` in `skin["palette"]` | `_pm_wbundle` / `pm_weapon_for` (`stages/71_muzzle_flash.py`), hung on the character clip's `wpn` bone | ON (`--playermodel-weapons`, or `--content-root`) |
| `vm/<rig>.pt` | first-person viewmodel bundles, view-space metres | `--viewmodel` path (`stages/70_viewmodel.py`) | OFF; `--content-root` only checks the dir exists |

## Source
- Game: local CS2 install `/mnt/steam/steamapps/common/Counter-Strike Global Offensive/game`,
  `csgo/steam.inf`: ClientVersion **2000951**, PatchVersion 1.42.0.1 (548 pak01 chunks).
- NOTE: the existing `pm_bundles/` (ct.pt, t.pt, agents.clips.pt) on ws-2 were built from
  ws-1's OLDER install (`~/cs2/game`, 496 chunks). See "Compatibility".

## Toolchain (this host is NixOS; generic manylinux wheels do not run)
- Python: `nix build --impure --expr '(builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux.python3.withPackages (p: [p.torch p.numpy p.zstandard p.lz4 p.imagecodecs])'`
  (CPython 3.14, torch 2.15 CPU, numpy 2.5), then `python -m venv --system-site-packages`.
- BC7 / EAC decode: `texture2ddecoder` built from source in that venv
  (`nix shell nixpkgs#gcc nixpkgs#gnumake -c <venv>/bin/python -m pip install --no-binary :all: texture2ddecoder`).
  nixpkgs' `imagecodecs` is built WITHOUT its BCN codec, so it cannot be the backend.
- meshopt: `nixpkgs#meshoptimizer` 1.3 (source-built by nixpkgs), bound via
  `MESHOPT_LIB=<store>/lib/libmeshoptimizer.so` (`meshopt/meshopt.py` honours it).
- `build_weapon_rigs.py` / `extract_*.py` add a `vcs/` dir to `sys.path`: that is the
  original harness layout (`harness/gpu_render/vcs/{vpk,kv3v5}.py`). In this repo those
  modules live directly in `packtools/`, so the missing `vcs/` is a dead path entry, harmless.

## Commands
```
export MESHOPT_LIB=/nix/store/<hash>-meshoptimizer-1.3/lib/libmeshoptimizer.so
PY=<venv>/bin/python; G="/mnt/steam/steamapps/common/Counter-Strike Global Offensive/game"
# world weapons, one per weapon (default mesh = body_legacy, see below)
$PY -I packtools/extract_playermodel.py --game "$G" --vmdl <weapon .vmdl_c> \
    --name <bundle> --out-dir weapons --allow-stub
# viewmodels, every weapon skeleton (idempotent: only builds uncovered rigs)
$PY -I packtools/build_weapon_rigs.py --game "$G" --vm-dir vm --python $PY
```
`--allow-stub` is required for weapons: the stub guard is a CHARACTER height check
(< 32 source units) and every weapon is shorter than that by design.

Mesh: the default (first embedded mesh) is `body_legacy` for every weapon that has one,
which is what the renderer's world-weapon path was written against (71_muzzle_flash.py
~:514: "the model-space extraction takes `body_legacy`"). `weapon_c4` ships only
`body_hd`, so c4 uses that.

## Weapon set: all 64 weapons in the replay catalogs
Union of the 155 replays' `weapon_catalog` headers = 64 names (plus `--`). The display
name -> bundle map is shipped as `weapons/weapon_map_all.json` (use it as
`--playermodel-weapon-map`; the per-match `inputs/weapon_map.json` the pipeline writes
covers only that match's weapons). Bundle names = model stems
(`m4a1_silencer`, `knife_bowie`, ...) except the default knives, which keep the names the
existing map uses: `knife` (= knife_default_ct) and `knife_t` (= knife_default_t).
Notable joins: M4A4 -> `m4a4` (CS2 renamed the model dir from m4a1), Zeus x27 -> `taser`,
P2000 -> `hkp2000`, Dual Berettas -> `elite`, Huntsman -> `knife_tactical`,
Shadow Daggers -> `knife_push`, Paracord -> `knife_cord`, Nomad -> `knife_outdoor`,
Survival -> `knife_canis`, Classic -> `knife_css`.

Result: 64 of 64 bundles built, 256 MB, 100% material coverage on every one.
61 carry `weapon_offset`; 3 do NOT and will be refused by `_pm_wbundle` (by design, no
attach point is invented):
- `elite` (Dual Berettas): `weapon_r` / `weapon_l` (two guns)
- `knife_push` (Shadow Daggers): `weapon_r` / `weapon_l`
- `molotov`: `lighter` / `molotov` (two props)
Drawing these needs a two-socket attach rule in the renderer; not done here.

## vm/ result
65 of 65 weapon skeletons (`animation/skeletons/weapons/*.vnmskel_c`) built, 283 MB
(includes healthshot and every knife skin). First pass built 61; aug/c4 needed the KV3
fix below, galil/incendiary the `model_for` fallback below.

## Producer fixes
1. `build_weapon_rigs.py` `model_for`: rigs `galil` and `incendiary` are named by a
   PREFIX of their model's last token (`weapon_rif_galilar`, `weapon_incendiarygrenade`).
   Added a fallback used only when the exact suffix rule finds nothing.
2. `kv3v5.py`: node types 26 / 27 (`UINT32_ZERO` / `UINT32_ONE`, payload-free constants)
are new in this game build and made `weapon_c4`, `weapon_rif_aug` and
`weapon_pist_revolver` fail with "unknown KV3 node type 27". Semantics read from
ValveResourceFormat (`BinaryKV3.NodeType.cs`, `BinaryKV3.cs`: `return 0U` / `return 1U`).

## Compatibility with the older-build pm_bundles
The weapon attaches by NAME: the weapon's `weapon_offset` onto the character clip's
`wpn` bone (`agents.clips.pt`, schema iji/model-clips/v2). Verified end to end with the
torch renderer on ws-2 (inferno p0 gow, ticks 530–546, argv of
`src/vk_render/REFERENCE_DUMPS.md` + `--playermodel-weapons content/weapons`):
glock18 / usp_silencer / c4 bundles load with `weapon_offset`, and on-screen players draw
them (frame 4: t#0 glock18 212 px, t#2 87 px, t#5 71 px, t#4 c4 3,140 px; CTs are
off-screen). Visual check: the C4 is held in both hands in front of the body and the
pistols sit in the extended hand. Mixed builds therefore join cleanly for these weapons.
Known oddity (renderer, not content): the C4 carrier plays `idles_pistol`.

Full production resolution: with `weapons/` and `vm/` in place,
`--content-root ~/tardigrade-render/content --map de_inferno` RESOLVES all 10 families
(world, irradiance, direct_light_shadows, sky_cube, light_environment, fam_side,
probe_field, pm_bundles, weapons, vm) and renders; frame 4 is byte-identical to the
explicit-path run above.

## Deployed
ws-2 `~/tardigrade-render/content/weapons/` (64 .pt + `weapon_map_all.json`, 256 MB) and
`~/tardigrade-render/content/vm/` (65 .pt, 283 MB).
