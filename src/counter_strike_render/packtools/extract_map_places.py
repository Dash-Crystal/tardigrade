#!/usr/bin/env python3
"""Every map's callout names, READ from its entity lump -> map_places.json.

`src/map_identity.py` identifies a recording's map from the callouts its
players stood in (the recording's location catalog). The names it matches
against are the map's own `env_cs_place` entities in
`maps/<map>/entities/default_ents.vents_c` -- the same strings the game
reports as a player's location. They are read here, never typed by hand.

    python3 extract_map_places.py --game ~/cs2/game --out map_places.json

Maps without any `env_cs_place` entity (e.g. de_eldorado, ar_pool_day) get an
empty list: identification falls back to the overview fit for them.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import light_environment_extract as L  # noqa: E402

SKIP = ("workshop_", "graphics_settings", "lobby", "ui", "editor",
        "prefabs", "templates")


def map_places(vpk_path, map_name):
    """Sorted unique `place_name`s of the map's env_cs_place entities."""
    _, doc = L.read_entities(vpk_path, map_name)
    names = set()
    for d in L._walk(doc):
        if d.get("classname") == "env_cs_place":
            v = d.get("place_name")
            if isinstance(v, str) and v:
                names.add(v)
    return sorted(names)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, help="depot game/ root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = {}
    for p in sorted(glob.glob(os.path.join(a.game, "csgo", "maps", "*.vpk"))):
        m = os.path.basename(p)[:-4]
        if "vanity" in m or m.startswith(SKIP):
            continue
        try:
            out[m] = map_places(p, m)
        except SystemExit as e:
            print(f"{m}: skipped ({e})", file=sys.stderr)
            continue
        print(f"{m}: {len(out[m])} places", flush=True)
    steam = os.path.join(a.game, "csgo", "steam.inf")
    build = None
    if os.path.isfile(steam):
        for line in open(steam):
            if line.startswith("ClientVersion="):
                build = line.split("=", 1)[1].strip()
    json.dump({"schema": "tardigrade/map-places/v1", "game_build": build,
               "maps": out}, open(a.out, "w"), indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
