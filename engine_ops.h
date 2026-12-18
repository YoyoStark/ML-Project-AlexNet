// ============================================================================
// engine_ops.h  --  the engine's building blocks
//
// Each block is a small function with "#pragma HLS INLINE", so HLS merges it
// back into the loop that calls it: splitting the code into named pieces does
// NOT add modules or change the hardware.
//
//   load_pixel   read one input activation, zero for padding, sign handling
//   mac_pe       PE multiply-accumulates with one weight word
//   next_tap     step the (kx, ky, ci) counters and input address to the next tap
//   output_unit  bias + ReLU + rounding shift (AP_RND) + saturation (AP_SAT)
//   read_bias    one 16-bit bias from the byte-wide data port (2 byte reads)
// ============================================================================
#ifndef ENGINE_OPS_H
#define ENGINE_OPS_H

#include "alexnet_engine.h"

// One input activation at (iy, ix) of the current input channel.
// rowaddr = address of row iy in that channel. Outside the image => 0 (padding).
// in_signed: conv1 input (image) is int8, every later layer's input is uint8.
static act_t load_pixel(const uint8_t *fmem, faddr_t rowaddr, coord_t iy, coord_t ix,
                        dim_t H, dim_t W, bool in_signed)
{
#pragma HLS INLINE
    act_t a = 0;
    bool inb = (iy >= 0) && (iy < (coord_t)H) && (ix >= 0) && (ix < (coord_t)W);
    if (inb) {
        uint8_t raw = fmem[(uaddr_t)(rowaddr + ix)];
        if (in_signed) a = (ap_int<8>)raw;   // sign-extend
        else           a = (ap_uint<8>)raw;  // zero-extend
    }
    return a;
}

// PE multiply-accumulates: acc[p] += w[p] * a, one 8x9-bit product per PE
// (mapped to one DSP each, or to LUTs with -DMUL_LUT).
static void mac_pe(int32_t acc[PE], wword_t wv, act_t a)
{
#pragma HLS INLINE
    for (int p = 0; p < PE; p++) {
#pragma HLS UNROLL
        ap_int<8> w = wv.range(8 * p + 7, 8 * p);
        ap_int<17> prod = w * a;
#ifdef MUL_LUT
#ifdef __VITIS_HLS__
#pragma HLS BIND_OP variable=prod op=mul impl=fabric
#else
#pragma HLS RESOURCE variable=prod core=Mul_LUT
#endif
#endif
        acc[p] += (int32_t)prod;
    }
}

// Advance to the next kernel tap: kx fastest, then ky, then input channel.
// Only adders and compares (no multiplier): the input address moves by
// +1 (next column), +W (next row) or +H*W (next channel).
static void next_tap(k_t &kx, k_t &ky, coord_t &ix, coord_t &iy,
                     faddr_t &cbase, faddr_t &rowaddr,
                     k_t K, dim_t W, hw_t HW, coord_t ix0, coord_t iy0, faddr_t roff0)
{
#pragma HLS INLINE
    if (kx == K - 1) {
        kx = 0;
        ix = ix0;
        if (ky == K - 1) {          // next input channel
            ky = 0;
            iy = iy0;
            cbase += HW;
            rowaddr = cbase + roff0;
        } else {                    // next kernel row
            ky++;
            iy++;
            rowaddr += W;
        }
    } else {                        // next kernel column
        kx++;
        ix++;
    }
}

// Shared output unit: converts a 32-bit sum to the 8-bit output format.
//   + bias (already at the accumulator's scale), ReLU, then
//   AP_RND: add rnd = 2^(shift-1) and shift right, AP_SAT: clamp to 8 bits.
// Returned as 9-bit signed so both int8 (fc8 logits) and uint8 fit.
static act_t output_unit(int32_t acc, int16_t bias, bool relu, bool out_signed,
                         ap_uint<4> shift, ap_uint<15> rnd)
{
#pragma HLS INLINE
    int32_t v = acc + (int32_t)bias;
    if (relu && v < 0) v = 0;
    v = (v + (int32_t)rnd) >> shift;
    act_t q;
    if (out_signed) q = (v > 127) ? 127 : ((v < -128) ? -128 : v);
    else            q = (v > 255) ? 255 : v;
    return q;
}

// One 16-bit bias, stored little-endian as 2 bytes at byte address addr.
static int16_t read_bias(const uint8_t *fmem, uaddr_t addr)
{
#pragma HLS INLINE
    ap_uint<16> v;
    v.range(7, 0)  = fmem[addr];
    v.range(15, 8) = fmem[addr + 1];
    return (int16_t)(ap_int<16>)v;
}

#endif
