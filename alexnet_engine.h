// ============================================================================
// alexnet_engine.h  --  single shared engine for torchvision AlexNet inference
// EECS420 course project (Vivado HLS / Vitis HLS, target xczu7ev-ffvc1156-2-e)
//
// One engine runs all 8 layers (conv1..conv5 and fc6..fc8; an FC layer is a
// 1x1 convolution on a 1x1 image). Layer parameters are read at run time from
// a small configuration table in DDR, so the same hardware serves every layer.
//
// Number formats (fixed point, all stored as plain 8-bit integers):
//   value = integer / 2^F, where F = number of fractional bits of the layer.
//   For ap_fixed<W,I> the integer is the raw bit pattern and F = W - I, e.g.
//   ap_fixed<8,-2> weights of fc6 are raw int8 with F = 10.
//   Product of an 8-bit weight (Fw) and an 8-bit activation (Fa) has
//   F = Fw + Fa; the 32-bit accumulator keeps that scale. The bias is stored
//   already aligned to that scale (done once by export_hls_data.py), and one
//   rounding right shift (AP_RND) + saturation (AP_SAT) gives the 8-bit output.
//   This is bit-for-bit what ap_fixed<8,I,AP_RND,AP_SAT> would produce, but it
//   needs only ONE shifter instead of one datapath per number format.
//
// Source files:
//   alexnet_types.h   PE count, weight word, narrow bit widths
//   alexnet_cfg.h     layer table layout (CFG_*), flags, co-sim sizes
//   engine_ops.h      building blocks: pixel load, MAC, tap step, output unit
//   engine.cpp        the engine's loop nest (one layer)
//   alexnet_top.cpp   top function: AXI interfaces, layer sequencer
// ============================================================================
#ifndef ALEXNET_ENGINE_H
#define ALEXNET_ENGINE_H

#include "alexnet_types.h"
#include "alexnet_cfg.h"

// Top level: runs layers [first, last) of the table.
//   wmem : packed 8-bit weights (PE per word)               -> m_axi gmem_w
//   fmem : ONE byte memory holding everything else          -> m_axi gmem_d
//          [layer table][biases][image][each layer's output]
//          The layer table starts at byte 0 (CFG_WORDS little-endian int32
//          per layer); biases are little-endian int16 at the byte address
//          given by CFG_BOFF. A byte-wide port needs no byte-lane shifters or
//          masks, and one pointer instead of three saves control registers.
// At PE=1 the weights are bytes too, so wmem and fmem share ONE AXI master.
void alexnet_top(const wword_t *wmem, uint8_t *fmem, ap_uint<4> first, ap_uint<4> last);

// The shared engine: runs ONE layer described by its arguments (engine.cpp).
// Called from a single place in alexnet_top, so there is exactly one instance.
void engine(const wword_t *wmem, uint8_t *fmem,
            tap_t N, k_t K, dim_t H, dim_t W, hw_t HW, k_t S, k_t pad, faddr_t padW,
            faddr_t SW, ch_t groups, ch_t Cout, dim_t Ho, dim_t Wo, hw_t outHW,
            k_t poolk, coord_t ps_in, faddr_t ps_inW, ap_uint<3> flags, ap_uint<4> shift,
            waddr_t w_off, uaddr_t b_off, faddr_t in_off, uaddr_t out_off,
            ap_uint<15> rnd);

#endif
