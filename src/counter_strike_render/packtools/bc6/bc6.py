"""BC6H (BPTC float) -> float32 for Source 2 vtex_c cube arrays.

Block decode is bcdec.h (public domain, iOrange/bcdec) compiled to libbc6.so.
I did NOT hand-transcribe the 14-mode bit layout: for a spec that fiddly the
dominant risk is transcription error, and a separately-tested implementation
is the safer choice. All the validation below is mine and is what establishes
the result -- see validate_bc6.py.
"""
import ctypes, struct, os
import numpy as np

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libbc6.so'))
_lib.bc6h_decode.argtypes = [ctypes.c_char_p, ctypes.c_void_p,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int]

def decode(block_bytes, w, h, is_signed=0):
    out = np.empty((h, w, 3), np.float32)
    _lib.bc6h_decode(block_bytes, out.ctypes.data, w, h, is_signed)
    return out

class VTex:
    def __init__(self, path):
        d = open(path, 'rb').read()
        self.d = d
        self.res_size = struct.unpack_from('<I', d, 0)[0]
        p = 8 + struct.unpack_from("<I", d, 8)[0]
        self.blocks = {}
        for _ in range(struct.unpack_from("<I", d, 12)[0]):
            nm = d[p:p+4].decode(); o, s = struct.unpack_from('<II', d, p+4)
            self.blocks[nm] = (p+4+o, s); p += 12
        o = self.blocks['DATA'][0]
        self.width, self.height, self.depth = struct.unpack_from('<HHH', d, o+20)
        self.fmt, self.nmip = struct.unpack_from('<BB', d, o+26)
        edo, edc = struct.unpack_from('<II', d, o+32)
        self.extra = {}
        p = o + 32 + edo
        for _ in range(edc):
            t, eo, es = struct.unpack_from('<III', d, p)
            self.extra[t] = (p+4+eo, es); p += 12
        # type 4 = COMPRESSED_MIP_SIZE : (version, offset, count) then u32[count]
        eo, _ = self.extra[4]
        ver, off, cnt = struct.unpack_from('<III', d, eo)
        self.mip_sizes = list(struct.unpack_from(f'<{cnt}I', d, eo + 4 + off))
        # type 5 = CUBEMAP_RADIANCE_SH : (offset, count) then float[count]
        so, _ = self.extra[5]
        off, cnt = struct.unpack_from('<II', d, so)
        self.sh = np.frombuffer(d, '<f4', count=cnt, offset=so + off).reshape(-1, 3, 9)
        self.data_off = self.res_size
        self.nfaces = 6 * self.depth
        self._mipcache = {}

    def raw_mip_size(self, m):
        s = max(self.width >> m, 4) * max(self.height >> m, 4)   # 1 byte/texel BC6H
        return s * self.nfaces

    def mip_offset(self, m, smallest_first=True):
        """Byte offset of mip m within the data section."""
        if smallest_first:
            return self.data_off + sum(self.mip_sizes[i]
                                       for i in range(self.nmip - 1, m, -1))
        return self.data_off + sum(self.mip_sizes[:m])

    def mip_bytes(self, mip, smallest_first=True):
        """Raw (decompressed) BC6H block bytes for a whole mip level."""
        k=(mip,smallest_first)
        if k in self._mipcache:
            return self._mipcache[k]
        off = self.mip_offset(mip, smallest_first)
        n, raw = self.mip_sizes[mip], self.raw_mip_size(mip)
        blob = self.d[off:off+n]
        if n != raw:                       # LZ4 block; verified exact on mip3
            import lz4.block as _L
            blob = _L.decompress(blob, uncompressed_size=raw)
            assert len(blob) == raw, (len(blob), raw)
        self._mipcache[k] = blob
        return blob

    def face(self, mip, face_index, smallest_first=True, is_signed=0):
        w = max(self.width >> mip, 4)
        per = w * w
        blob = self.mip_bytes(mip, smallest_first)
        return decode(blob[face_index*per:(face_index+1)*per], w, w, is_signed)

    def probe(self, mip, probe_index, is_signed=0):
        """(6, N, N, 3) float32 -- faces of one probe. Interleave is
        probe-major (index = probe*6 + face); established by SH oracle."""
        import numpy as _np
        return _np.stack([self.face(mip, probe_index*6+f, True, is_signed)
                          for f in range(6)])
