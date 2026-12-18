// ============================================================================
// alexnet_cfg.h  --  layer configuration table (what the engine reads per layer)
//
// CFG_WORDS int32 values per layer, stored in DDR. The host (testbench or ARM)
// fills the table and does every product/division, so the hardware needs no
// multipliers or dividers for addressing. tb_util.h make_cfg() fills it.
// ============================================================================
#ifndef ALEXNET_CFG_H
#define ALEXNET_CFG_H

enum {
    CFG_N = 0,       // Cin*K*K  (taps per output value)
    CFG_K,           // kernel size
    CFG_H,           // input height
    CFG_W,           // input width
    CFG_HW,          // H*W      (input channel stride)
    CFG_S,           // conv stride
    CFG_PAD,         // conv padding
    CFG_PADW,        // pad*W
    CFG_SW,          // S*W
    CFG_GROUPS,      // ceil(Cout/PE)
    CFG_COUT,        // output channels
    CFG_HO,          // output height (after pooling, or conv output if no pool)
    CFG_WO,          // output width
    CFG_OUTHW,       // Ho*Wo    (output channel stride)
    CFG_POOLK,       // pool window (3) or 1 for no pooling
    CFG_PSIN,        // pool_stride*S   (input step between pooled outputs)
    CFG_PSINW,       // pool_stride*S*W
    CFG_FLAGS,       // bit0 ReLU, bit1 signed input, bit2 signed output
    CFG_SHIFT,       // output right shift = (Fw+Fin) - Fout, 0..15 (AlexNet: 6..10)
    CFG_WOFF,        // first weight word of the layer
    CFG_BOFF,        // byte address in fmem of the layer's first bias (int16, little-endian)
    CFG_INOFF,       // byte offset of the input feature map in fmem
    CFG_OUTOFF,      // byte offset of the output feature map in fmem
    CFG_RND,         // rounding constant 1 << (shift-1), 0 if shift == 0 (AP_RND)
    CFG_WORDS = 24
};

enum { FLAG_RELU = 1, FLAG_IN_SIGNED = 2, FLAG_OUT_SIGNED = 4 };

// Array sizes used by the small co-simulation test. They must equal the
// depth= values of the m_axi pragmas in alexnet_top.cpp.
#define COSIM_DEPTH_W    4096
#define COSIM_DEPTH_F    4096

#endif
