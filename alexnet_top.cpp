// ============================================================================
// alexnet_top.cpp  --  top function: AXI interfaces + layer sequencer
//
// For each layer in [first, last): read that layer's 24-word row of the
// configuration table (alexnet_cfg.h) from the start of fmem and run the shared engine
// (engine.cpp) once. There is a single call site, so a single engine.
// ============================================================================
#include "alexnet_engine.h"

void alexnet_top(const wword_t *wmem, uint8_t *fmem, ap_uint<4> first, ap_uint<4> last)
{
    // depth= values only size the memories in C/RTL co-simulation; they match
    // the small test in alexnet_tb.cpp (run with -argv small).
    // Burst 2 x 1 outstanding is the smallest legal AXI buffer size.
#if PE == 1
    // PE=1: weights are bytes too, so both pointers share ONE 8-bit AXI master
    // (one adapter instead of two). Speed is not graded.
#pragma HLS INTERFACE m_axi port=wmem offset=slave bundle=gmem depth=4096 max_read_burst_length=2 num_read_outstanding=1 max_write_burst_length=2 num_write_outstanding=1
#pragma HLS INTERFACE m_axi port=fmem offset=slave bundle=gmem depth=4096 max_read_burst_length=2 num_read_outstanding=1 max_write_burst_length=2 num_write_outstanding=1
#else
    // PE>1: the weight port is 8*PE bits wide; sharing it would widen the
    // byte port too (tried on Dec 18: worse), so keep two AXI masters.
#pragma HLS INTERFACE m_axi port=wmem offset=slave bundle=gmem_w depth=4096 max_read_burst_length=2 num_read_outstanding=1 max_write_burst_length=2 num_write_outstanding=1
#pragma HLS INTERFACE m_axi port=fmem offset=slave bundle=gmem_d depth=4096 max_read_burst_length=2 num_read_outstanding=1 max_write_burst_length=2 num_write_outstanding=1
#endif
#pragma HLS INTERFACE s_axilite port=wmem bundle=ctrl
#pragma HLS INTERFACE s_axilite port=fmem bundle=ctrl
#pragma HLS INTERFACE s_axilite port=first bundle=ctrl
#pragma HLS INTERFACE s_axilite port=last bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return bundle=ctrl

    int32_t c[CFG_WORDS];   // one layer's settings: 24 words in a tiny LUT RAM (no BRAM)
#ifdef __VITIS_HLS__
#pragma HLS BIND_STORAGE variable=c type=ram_1p impl=lutram
#else
#pragma HLS RESOURCE variable=c core=RAM_1P_LUTRAM
#endif

LAYER:
    for (ap_uint<4> l = first; l < last; l++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=8
        // the layer table is at fmem byte 0: 24 little-endian words (96 bytes)
        // per layer; a 32-bit shift register joins each word's 4 bytes
        ap_uint<10> base = l * (CFG_WORDS * 4);
        ap_uint<32> word = 0;
    CFG:
        for (int i = 0; i < CFG_WORDS * 4; i++) {
#pragma HLS PIPELINE II=1
            word = (word >> 8) | ((ap_uint<32>)fmem[base + i] << 24);
            if ((i & 3) == 3) c[i >> 2] = (int32_t)word;
        }
        // single call site => exactly one engine instance for all layers
        engine(wmem, fmem,
               c[CFG_N], c[CFG_K], c[CFG_H], c[CFG_W], c[CFG_HW], c[CFG_S],
               c[CFG_PAD], c[CFG_PADW], c[CFG_SW], c[CFG_GROUPS], c[CFG_COUT],
               c[CFG_HO], c[CFG_WO], c[CFG_OUTHW], c[CFG_POOLK], c[CFG_PSIN],
               c[CFG_PSINW], c[CFG_FLAGS], c[CFG_SHIFT], c[CFG_WOFF],
               c[CFG_BOFF], c[CFG_INOFF], c[CFG_OUTOFF], c[CFG_RND]);
    }
}
