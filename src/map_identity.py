"""Map identity is FIT FROM TRAJECTORY DATA and enforced by refusal.

The header lies (upstream D10, measured live: header said de_mirage, the
trajectories fit de_inferno). No pipeline stage may choose a world pack by a
string a human or a header wrote. The interlock:

  1. identify_map(recording) -> the map, from two pieces of game-owned
     evidence, or REFUSE:
       a. CALLOUTS. The recording's location catalog (the callout names its
          players stood in) against every map's own `env_cs_place` names,
          extracted from the map's entity lump (packtools/extract_map_places.py
          -> map_places.json). With >= MIN_CALLOUTS callouts, the map whose
          place set contains >= CALLOUT_FRACTION of them wins; a tie between
          DIFFERENT maps is a stop, and callouts matching no map mean the map
          is absent from this game build -- also a stop.
       b. OVERVIEW FIT, for recordings that carry no callouts: the all-player
          position bbox against every map's overview square; the map whose
          square the bbox fills most TIGHTLY (with slack > -MARGIN) wins,
          and a near-tie is a stop. "Contained by the square" alone is not
          identity: the squares overlap, so the old contains-only test
          refused nearly every recording.
     Maps whose calibrations AND place sets are identical (de_ancient and
     de_ancient_night, de_inferno and de_inferno_s2, ...) are ONE candidate,
     named by the shortest name -- the evidence cannot tell them apart, so
     that is not an ambiguity to refuse on.
  2. resolve_pack(map_name, pack_dir) -> the pack path derived from the
     FITTED name; the pack must exist.
  3. bind(recording, pack_dir) -> (map_name, pack_path) or SystemExit.
     Callers get the pair from ONE function; there is no argument to pass a
     map name in, so there is nothing to pass wrongly.

Calibrations and place names are READ from extracted game resources; their
location is configurable but their CONTENT is the game's own.
"""
from __future__ import annotations

import glob
import json
import os
import re

OVERVIEW_DIRS = (
    os.path.expanduser("~/dox/runs/cs-tard21/render/extracted/resource/overviews"),
    "assets/overviews",
    "overviews",
)
PLACES_FILES = (
    "assets/map_places.json",
    "map_places.json",
)
_MARGIN = 200.0           # world units of tolerance at the map edge
MIN_CALLOUTS = 5          # fewer than this and the callout test is not used
CALLOUT_FRACTION = 0.9    # share of the recording's callouts a map must hold
FILL_GAP = 0.08           # overview-fill lead the winner needs over the next


def _calibrations(dirs=OVERVIEW_DIRS):
    out = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.txt")):
            txt = open(p, errors="replace").read()

            def g(k):
                m = re.search(rf'"{k}"\s+"?(-?[\d.]+)"?', txt)
                return float(m.group(1)) if m else None
            px, py, sc = g("pos_x"), g("pos_y"), g("scale")
            if None in (px, py, sc):
                continue
            name = os.path.splitext(os.path.basename(p))[0]
            out[name] = (px, px + 1024 * sc, py - 1024 * sc, py)
    return out


def _places(files=PLACES_FILES):
    """{map: frozenset(place names)} from the first map_places.json found."""
    for f in files:
        if os.path.isfile(f):
            doc = json.load(open(f))
            maps = doc.get("maps", doc)
            return {m: frozenset(v) for m, v in maps.items() if v}
    return {}


def _groups(cal, places):
    """Merge maps that the evidence cannot distinguish (same calibration and
    same place set) into one candidate named by its shortest member."""
    keys = {}
    for m in set(cal) | set(places):
        keys.setdefault((cal.get(m), places.get(m)), []).append(m)
    return {min(ms, key=lambda n: (len(n), n)): sorted(ms) for ms in keys.values()}


def trajectory_bbox(recording, stride=64):
    xs, ys = [], []
    for pi in range(len(recording.players)):
        p = recording.player(pi)
        n = recording.player_sample_count(pi)
        for t in range(0, n, stride):
            s = p.sample(t)
            if s is not None and s.position.present:
                xs.append(s.position.x)
                ys.append(s.position.y)
    if not xs:
        raise SystemExit("REFUSING map identification: recording decodes "
                         "ZERO positioned samples.")
    return min(xs), max(xs), min(ys), max(ys)


def _fit(bbox, square):
    """(slack, fill) of a bbox inside an overview square."""
    bx0, bx1, by0, by1 = bbox
    x0, x1, y0, y1 = square
    slack = min(bx0 - x0, x1 - bx1, by0 - y0, y1 - by1)
    fill = ((bx1 - bx0) * (by1 - by0)) / ((x1 - x0) * (y1 - y0))
    return slack, fill


def decide(bbox, callouts, cal, places):
    """Pure decision: (map, evidence string) or SystemExit. Separated from the
    recording so it is testable on synthetic inputs."""
    groups = _groups(cal, places)
    callouts = sorted({c for c in callouts if c})
    if len(callouts) >= MIN_CALLOUTS and places:
        scored = []
        for g, members in groups.items():
            s = places.get(g)
            if s is None:
                continue
            frac = sum(c in s for c in callouts) / len(callouts)
            scored.append((frac, g))
        scored.sort(reverse=True)
        best_frac, best = scored[0]
        if best_frac < CALLOUT_FRACTION:
            raise SystemExit(
                f"REFUSING: the recording's {len(callouts)} callouts match no "
                f"map's place names (best {best!r} holds {best_frac:.0%}); the "
                f"map is likely absent from the game build the place table "
                f"came from. Callouts: {callouts}")
        tied = [g for f, g in scored if f >= best_frac - 1e-9 and g != best]
        if tied:
            raise SystemExit(
                f"REFUSING: callouts fit {[best] + tied} equally "
                f"({best_frac:.0%}); ambiguity is a stop, not a choice.")
        if best in cal:
            slack, fill = _fit(bbox, cal[best])
            if slack <= -_MARGIN:
                raise SystemExit(
                    f"REFUSING: callouts say {best!r} but the positions leave "
                    f"its overview square by {-slack:.0f} units.")
        return best, f"callouts {best_frac:.0%} of {len(callouts)}"
    fits = []
    for g in groups:
        if g in cal:
            slack, fill = _fit(bbox, cal[g])
            if slack > -_MARGIN:
                fits.append((fill, slack, g))
    if not fits:
        raise SystemExit(f"REFUSING: trajectory bbox {bbox} fits NO known "
                         f"map's overview and carries no callouts.")
    fits.sort(reverse=True)
    if len(fits) > 1 and fits[0][0] - fits[1][0] < FILL_GAP:
        raise SystemExit(
            f"REFUSING: no callouts, and the overview fit is a near-tie "
            f"({fits[0][2]!r} fill {fits[0][0]:.2f} vs {fits[1][2]!r} "
            f"{fits[1][0]:.2f}); ambiguity is a stop, not a choice.")
    return fits[0][2], f"overview fill {fits[0][0]:.2f} (no callouts)"


def identify_map(recording, dirs=OVERVIEW_DIRS, places_files=PLACES_FILES):
    """The ONE fitted map name, or refusal. Header is printed as a comment
    and compared, never trusted."""
    cal = _calibrations(dirs)
    places = _places(places_files)
    if not cal and not places:
        raise SystemExit(f"REFUSING map identification: no overview "
                         f"calibrations under {dirs} and no place table in "
                         f"{places_files}.")
    bbox = trajectory_bbox(recording)
    best, why = decide(bbox, getattr(recording, "locations", None) or [],
                       cal, places)
    header = getattr(recording, "map_name_header",
                     getattr(recording, "map_name", "?"))
    tag = "AGREES" if best == header else "CONTRADICTS"
    print(f"map identity: FITTED {best!r} ({why}); header {header!r} {tag} "
          f"and was not used.", flush=True)
    return best


def resolve_pack(map_name, pack_dir):
    path = os.path.join(pack_dir, f"{map_name}.pt")
    if not os.path.isfile(path):
        raise SystemExit(
            f"REFUSING: fitted map {map_name!r} has no pack at {path}. "
            f"Stage the correct pack; do NOT rename another map's pack.")
    return path


def bind(recording, pack_dir, dirs=OVERVIEW_DIRS, places_files=PLACES_FILES):
    """(fitted_map_name, pack_path) -- the only sanctioned way for match
    tooling to obtain a world pack."""
    name = identify_map(recording, dirs, places_files)
    return name, resolve_pack(name, pack_dir)
