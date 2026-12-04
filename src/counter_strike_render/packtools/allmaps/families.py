import re
KNOWN = {"csgo_environment_blend.vfx", "csgo_environment.vfx", "csgo_foliage.vfx", "csgo_complex.vfx",
         "csgo_simple.vfx", "csgo_simple_3layer_parallax.vfx", "csgo_glass.vfx",
         "csgo_static_overlay.vfx", "csgo_effects.vfx", "csgo_vertexlitgeneric.vfx",
         "csgo_black_unlit.vfx", "csgo_water_fancy.vfx", "csgo_lightmappedgeneric.vfx", "generic.vfx"}
for m in "cs_italy cs_office de_ancient de_anubis de_mirage de_nuke de_overpass de_train de_vertigo".split():
    t = open(f"vout/{m}/torch.log", errors="replace").read()
    line = [l for l in t.splitlines() if l.startswith("CLASSMATRIX attribution")]
    if not line:
        print(m, "no CLASSMATRIX"); continue
    fams = re.findall(r"(\S+)=(\d+):(\d+):(\d)", line[-1])
    drew = [(f, int(px)) for f, n, px, _ in fams if int(px) > 0]
    pop = [(f, int(n)) for f, n, px, _ in fams if int(n) > 0]
    new = [f for f, n in pop if f not in KNOWN]
    print(m, "drew:", ", ".join(f"{f.replace('.vfx','')}={px}" for f, px in drew))
    print("   populated but not in Inferno/Dust2 set:", new)
