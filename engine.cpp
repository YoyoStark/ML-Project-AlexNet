// ============================================================================
// engine.cpp  --  the shared conv/FC engine: loop nest for ONE layer
//   (building blocks in engine_ops.h, top function in alexnet_top.cpp)
//
// Hardware per engine (independent of the layer being run):
//   PE x (8x9-bit multiply, 32-bit accumulate, 9-bit max)
//   1 x (bias add, ReLU, rounding barrel shift, saturate)   shared by all PEs
//   address counters (adders only, no multipliers)
// No feature map or weight is kept on chip: everything streams from DDR.
//
// Loop order for one layer:
//   for each group of PE output channels
//     for each output pixel (py,px)               (after pooling)
//       for each pool tap (wy,wx)                 (1x1 if no pooling)
//         acc[p] = sum over (ci,ky,kx) of w[p]*x  (pipelined, II=1)
//         v      = sat(round((acc[p] + bias) >> shift))  (ReLU first if enabled)
//         mx[p]  = max(mx[p], v)                 (max-pool on the 8-bit outputs)
//       write mx[p]
// Max-pooling after bias/ReLU/rounding/saturation gives exactly the same
// result as pooling first (all of those are monotonic) but needs only 9-bit
// comparators instead of 32-bit ones. Overlapping pool windows recompute some conv outputs (about 2.25x
// for pooled layers); this costs time, not hardware, and removes the need for
// any line buffer.
// ============================================================================
#include "engine_ops.h"

void engine(const wword_t *wmem, uint8_t *fmem,
            tap_t N, k_t K, dim_t H, dim_t W, hw_t HW, k_t S, k_t pad, faddr_t padW,
            faddr_t SW, ch_t groups, ch_t Cout, dim_t Ho, dim_t Wo, hw_t outHW,
            k_t poolk, coord_t ps_in, faddr_t ps_inW, ap_uint<3> flags, ap_uint<4> shift,
            waddr_t w_off, uaddr_t b_off, faddr_t in_off, uaddr_t out_off,
            ap_uint<15> rnd)
{
    const bool relu       = flags[0];
    const bool in_signed  = flags[1];
    const bool out_signed = flags[2];

    int32_t acc[PE];
    act_t mx[PE];               // pooled 8-bit output (signed or unsigned fits in 9 bits)
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
#pragma HLS ARRAY_PARTITION variable=mx complete dim=1

    waddr_t wbase = w_off;      // first weight word of this channel group
    uaddr_t obase = out_off;    // address of out[co0][0][0]
    ch_t co0 = 0;               // first output channel of this group
    const uaddr_t ostep = (uaddr_t)outHW * PE;   // constant PE: shifts/adds only

GROUP:
    for (ch_t g = 0; g < groups; g++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=512
#pragma HLS LOOP_FLATTEN off
        pix_t pix = 0;              // py*Wo + px
        coord_t iy_py = -(coord_t)pad;   // first input row used by pooled row py
        faddr_t roff_py = -padW;    // iy_py * W
    PY:
        for (dim_t py = 0; py < Ho; py++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=27
#pragma HLS LOOP_FLATTEN off
            coord_t ix_px = -(coord_t)pad;
        PX:
            for (dim_t px = 0; px < Wo; px++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=27
#pragma HLS LOOP_FLATTEN off
                coord_t iy0 = iy_py;
                faddr_t roff0 = roff_py;
            WY:
                for (k_t wy = 0; wy < poolk; wy++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=3
#pragma HLS LOOP_FLATTEN off
                    coord_t ix0 = ix_px;
                WX:
                    for (k_t wx = 0; wx < poolk; wx++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=3
#pragma HLS LOOP_FLATTEN off
                        for (int p = 0; p < PE; p++) {
#pragma HLS UNROLL
                            acc[p] = 0;
                        }
                        // ---- multiply-accumulate over all Cin*K*K taps ----
                        k_t kx = 0, ky = 0;
                        coord_t iy = iy0, ix = ix0;
                        faddr_t cbase = in_off;             // ci*H*W + in_off
                        faddr_t rowaddr = in_off + roff0;   // cbase + iy*W
                    MAC:
                        for (tap_t t = 0; t < N; t++) {
#pragma HLS LOOP_TRIPCOUNT min=9 max=9216
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
                            wword_t wv = wmem[wbase + t];
                            act_t a = load_pixel(fmem, rowaddr, iy, ix, H, W, in_signed);
                            mac_pe(acc, wv, a);
                            next_tap(kx, ky, ix, iy, cbase, rowaddr, K, W, HW, ix0, iy0, roff0);
                        }
                        // ---- bias + ReLU + round + saturate + max-pool, one channel per cycle ----
                        const bool first_tap = (wy == 0) && (wx == 0);
                        const bool last_tap  = (wy == poolk - 1) && (wx == poolk - 1);
                        uaddr_t oaddr = obase + pix;
                        uaddr_t baddr = b_off + ((uaddr_t)co0 << 1);   // 2 bytes per bias
                        ch_t co = co0;
                    POST:
                        for (int p = 0; p < PE; p++) {
#pragma HLS LOOP_FLATTEN off
                            if (co < Cout) {
                                act_t q = output_unit(acc[p], read_bias(fmem, baddr), relu, out_signed, shift, rnd);
                                if (first_tap || q > mx[p]) mx[p] = q;  // max-pool
                                if (last_tap) fmem[oaddr] = (uint8_t)mx[p].range(7, 0);
                            }
                            oaddr += outHW;
                            baddr += 2;
                            co++;
                        }
                        ix0 += S;
                    }
                    iy0 += S;
                    roff0 += SW;
                }
                pix++;
                ix_px += ps_in;
            }
            iy_py += ps_in;
            roff_py += ps_inW;
        }
        wbase += N;
        obase += ostep;
        co0 += PE;
    }
}

