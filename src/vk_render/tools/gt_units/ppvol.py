"""ppvol.py PACKTOOLS MAP_VPK MAP: dump EVERY key (incl. nested) of post_processing_volume /
env_tonemap_controller* / env_sky / light_environment entities, so bounds, master flags and model refs
are visible."""
import json
import sys

sys.path.insert(0, sys.argv[1])
import light_environment_extract as L  # noqa: E402

entry, doc = L.read_entities(sys.argv[2], sys.argv[3])
want = ("post_processing_volume", "env_tonemap_controller", "env_tonemap_controller2", "env_sky",
        "light_environment", "env_combined_light_probe_volume")
seen = {}
for ent in L._walk(doc):
    cn = ent.get("classname")
    if cn in want:
        seen[cn] = seen.get(cn, 0) + 1
        if cn == "env_combined_light_probe_volume" and seen[cn] > 1:
            continue
        print("=====", cn)
        print(json.dumps(ent, indent=1, default=str)[:6000])
print("counts:", seen)
