#include <stdint.h>
#include <string.h>
#define BCDEC_IMPLEMENTATION
#include "bcdec.h"

/* Decode a BC6H image of w*h texels (w,h multiples of 4) to RGB float32.
   Blocks are stored row-major, 4x4 texels each, 16 bytes each. */
void bc6h_decode(const uint8_t *src, float *dst, int w, int h, int isSigned)
{
    int bw = w / 4, bh = h / 4;
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            const uint8_t *blk = src + ((size_t)by * bw + bx) * 16;
            float *out = dst + ((size_t)by * 4 * w + bx * 4) * 3;
            bcdec_bc6h_float(blk, out, w * 3, isSigned);
        }
    }
}
