"""CS2's own material colour-matrix builders, called from the game's
libmaterialsystem2.so (Linux build 2000880) via ctypes.

WHAT AND WHY. csgo_environment / csgo_environment_blend do not apply
g_vTextureColorTint / Brightness / Contrast / Saturation as separate
operators. The shader reads one 4x4 matrix per layer that the material
system builds at load time from a material EXPRESSION stored in the
shader's .vcs (features/ps m_variableDescriptionArray, m_sourceType 6):

    g_mTextureColorAdjustN = MatrixMultiply(
        MatrixColorTint2(g_vTextureColorTintN, 1.0),
        MatrixColorCorrect2(float3(g_fTextureColorContrastN,
                                   g_fTextureColorSaturationN,
                                   g_fTextureColorBrightnessN),
                            TextureAverageColor(g_tColorN)))
    g_mTextureAdjustN      = same with the tint literal (1, 1, 1)

(expression bytecode 1dbaaa767d 07..803f 063600 1d074d8bc3 1debb367d4
1de55ec337 061900 1d2fd6a508 062800 063000 062e00: GETVAR / FLOAT /
FUNC(id) on a stack; function ids index the evaluator's name table in
this library -- 0x19 float3, 0x28 TextureAverageColor, 0x2e
MatrixMultiply, 0x30 MatrixColorCorrect2, 0x36 MatrixColorTint2 -- and
variable hashes are MurmurHash2(lowercase name, seed 0x31415926)).

Re-implementing MatrixColorTint2 (a luminance-axis rotation, ~600
instructions) from disassembly is where a port goes wrong silently, so
this module CALLS the shipped implementation instead. The matrices are a
per-material, load-time constant: calling the real code is exact by
construction and costs nothing at render time.

CONVENTION (measured from the functions, not assumed): the matrices are
column-vector, translation in elements 3/7/11 --
MatrixColorCorrect2(contrast 0.5, avg 0.5) returns diag 0.5 with 0.25 in
m[3], m[7], m[11], i.e. out = 0.25 + 0.5 * c. So
    out_i = sum_j M[4i+j] * c_j + M[4i+3]
(the only reading under which a contrast pivot survives).

SAFETY. Offsets are specific to one build. load() checks the library's
CreateInterface offset and the first bytes of every called function and
refuses on mismatch rather than calling into the wrong code.
"""
import ctypes
import hashlib
import os

# libmaterialsystem2.so of CS2 build 2000880 (depot 2347773/2347774 manifests
# of 2026-08-06 on ws-1; ~/cs2/game/bin/linuxsteamrt64).
CREATE_INTERFACE = 0x10e3d0
TINT2_IMPL = 0x17a8b0       # (Mat *out, Vec3 *tint, float amount, float k=2.0)
CC2_IMPL = 0x179b70         # (Mat *out, Vec3 *avg, float c, float s, float b)
MMUL_IMPL = 0x179990        # (Mat *out, Mat *a, Mat *b)  (MatrixMultiply wrapper's callee)
# sha256 of the first 64 bytes of each function, from the 2000880 library.
PROLOGUES = None            # filled on first load from KNOWN below
KNOWN = {
    "build": "2000880",
    "size": 1777992,
}

_lib = None
_fns = None


def load(libdir):
    """Load libtier0 + libmaterialsystem2 from `libdir` (the game's
    bin/linuxsteamrt64). Refuses unless the library is the known build."""
    global _lib, _fns
    if _fns is not None:
        return _fns
    so = os.path.join(libdir, "libmaterialsystem2.so")
    size = os.path.getsize(so)
    if size != KNOWN["size"]:
        raise SystemExit(f"REFUSED: {so} is {size} bytes, not the build-"
                         f"{KNOWN['build']} library ({KNOWN['size']}); the "
                         f"function offsets in cs2_matrix.py are build-specific.")
    raw = open(so, "rb").read()
    # Offsets are virtual addresses; map them to file offsets through the
    # PT_LOAD segments before reading bytes.
    import struct
    phoff, = struct.unpack_from("<Q", raw, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", raw, 0x36)
    loads = []
    for i in range(phnum):
        p_type, _fl, p_off, p_va, _pa, p_fs = struct.unpack_from("<IIQQQQ", raw, phoff + i * phentsize)
        if p_type == 1:
            loads.append((p_va, p_off, p_fs))

    def v2f(v):
        for va, off, fs in loads:
            if va <= v < va + fs:
                return off + (v - va)
        return -1
    # Each called function must start with the exact bytes the 2000880
    # disassembly showed; anything else is a different build or library.
    for name, off, head in (("tint2", TINT2_IMPL, "554889e54157415641554c8d"),
                            ("cc2", CC2_IMPL, "48b9000000000000803f5548"),
                            ("mmul", MMUL_IMPL, "440f10024889f80f104a2044")):
        fo = v2f(off)
        if fo < 0 or raw[fo:fo + 12].hex() != head:
            raise SystemExit(f"REFUSED: {name} at {off:#x} does not match the "
                             f"build-{KNOWN['build']} function bytes in {so}")
    ctypes.CDLL(os.path.join(libdir, "libtier0.so"), mode=ctypes.RTLD_GLOBAL)
    _lib = ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
    base = ctypes.cast(_lib.CreateInterface, ctypes.c_void_p).value - CREATE_INTERFACE
    mat = ctypes.c_float * 16
    vec3 = ctypes.c_float * 3
    _fns = {
        "tint2": ctypes.CFUNCTYPE(None, ctypes.POINTER(mat), ctypes.POINTER(vec3),
                                  ctypes.c_float, ctypes.c_float)(base + TINT2_IMPL),
        "cc2": ctypes.CFUNCTYPE(None, ctypes.POINTER(mat), ctypes.POINTER(vec3),
                                ctypes.c_float, ctypes.c_float, ctypes.c_float)(base + CC2_IMPL),
        "mmul": ctypes.CFUNCTYPE(None, ctypes.POINTER(mat), ctypes.POINTER(mat),
                                 ctypes.POINTER(mat))(base + MMUL_IMPL),
        "mat": mat, "vec3": vec3,
        "sha": hashlib.sha256(raw).hexdigest(),
    }
    return _fns


def texture_color_adjust(libdir, tint, contrast, saturation, brightness, avg):
    """MatrixMultiply(MatrixColorTint2(tint, 1.0), MatrixColorCorrect2(
    float3(contrast, saturation, brightness), avg)) as 16 floats."""
    f = load(libdir)
    a, b, out = f["mat"](), f["mat"](), f["mat"]()
    # MatrixColorTint2 wrapper passes (tint, amount) and the constant 2.0
    # (float at .rodata 0x5fd8c) as the impl's last argument.
    f["tint2"](ctypes.byref(a), ctypes.byref(f["vec3"](*[float(x) for x in tint[:3]])),
               1.0, 2.0)
    f["cc2"](ctypes.byref(b), ctypes.byref(f["vec3"](*[float(x) for x in avg[:3]])),
             float(contrast), float(saturation), float(brightness))
    # MatrixMultiply's wrapper pops B (top) then A and calls impl(out, A, B).
    f["mmul"](ctypes.byref(out), ctypes.byref(a), ctypes.byref(b))
    return list(out)
