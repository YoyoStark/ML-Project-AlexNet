// ============================================================================
// alexnet_tb.cpp  --  C testbench for alexnet_top
//
//   argv[1] = path of the data folder written by export_hls_data.py
//             -> runs the whole network on ONE image, layer by layer, and
//                compares every layer with
//                  (a) golden_q_*: bit-exact fixed-point reference (must match)
//                  (b) golden_f_*: float PyTorch output (shows quantization error)
//             optional argv[2], argv[3] = first and last layer (1..8) to run;
//             earlier layers then take their input from the golden files.
//   argv[1] = small
//             -> small random conv + FC layers checked against a plain C
//                reference; this is the test to use for C/RTL co-simulation.
// Returns 0 on success (needed by Vivado HLS to pass csim/cosim).
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>
#include "alexnet_engine.h"

using std::string;
using std::vector;

struct Layer {
    char name[16];
    int Cin, H, W, Cout, K, S, pad, poolk, pools, Ho, Wo, flags, shift, Fout, woff, boff;
    int inoff, outoff;
};

// Fill one row of the hardware configuration table (all products done here).
static void make_cfg(const Layer &L, int32_t *c, int bias_base) {
    if (L.shift > 15) { printf("ERROR: %s shift %d > 15 (engine supports 0..15)\n", L.name, L.shift); exit(1); }
    memset(c, 0, sizeof(int32_t) * CFG_WORDS);
    c[CFG_N] = L.Cin * L.K * L.K;
    c[CFG_K] = L.K;
    c[CFG_H] = L.H;
    c[CFG_W] = L.W;
    c[CFG_HW] = L.H * L.W;
    c[CFG_S] = L.S;
    c[CFG_PAD] = L.pad;
    c[CFG_PADW] = L.pad * L.W;
    c[CFG_SW] = L.S * L.W;
    c[CFG_GROUPS] = (L.Cout + PE - 1) / PE;
    c[CFG_COUT] = L.Cout;
    c[CFG_HO] = L.Ho;
    c[CFG_WO] = L.Wo;
    c[CFG_OUTHW] = L.Ho * L.Wo;
    c[CFG_POOLK] = L.poolk;
    c[CFG_PSIN] = L.pools * L.S;
    c[CFG_PSINW] = L.pools * L.S * L.W;
    c[CFG_FLAGS] = L.flags;
    c[CFG_SHIFT] = L.shift;
    c[CFG_WOFF] = L.woff;
    c[CFG_BOFF] = bias_base + 2 * L.boff;   // byte address of the first bias in fmem
    c[CFG_INOFF] = L.inoff;
    c[CFG_OUTOFF] = L.outoff;
    c[CFG_RND] = L.shift ? (1 << (L.shift - 1)) : 0;
}

static bool read_file(const string &path, vector<char> &buf) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { printf("ERROR: cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf.resize(n);
    size_t got = n ? fread(&buf[0], 1, n, f) : 0;
    fclose(f);
    return (long)got == n;
}

// Pack bytes (tap-major, PE bytes per tap) into weight words.
static void pack_weights(const vector<int8_t> &bytes, vector<wword_t> &words) {
    words.assign(bytes.size() / PE, 0);
    for (size_t i = 0; i < words.size(); i++)
        for (int p = 0; p < PE; p++)
            words[i].range(8 * p + 7, 8 * p) = (uint8_t)bytes[i * PE + p];
}

// Put the layer table (at byte 0) and the biases (at bias_base) into fmem as
// little-endian bytes, exactly as the hardware reads them.
static void write_meta(vector<uint8_t> &fmem, const vector<int32_t> &cfg, const vector<int16_t> &bias, int bias_base) {
    for (size_t i = 0; i < cfg.size(); i++)
        for (int b = 0; b < 4; b++) fmem[i * 4 + b] = (uint8_t)((uint32_t)cfg[i] >> (8 * b));
    for (size_t i = 0; i < bias.size(); i++) {
        fmem[bias_base + 2 * i]     = (uint8_t)((uint16_t)bias[i]);
        fmem[bias_base + 2 * i + 1] = (uint8_t)((uint16_t)bias[i] >> 8);
    }
}

// ------------------------------------------------------------- small test
static unsigned g_seed = 12345;
static int rnd() {   // small LCG, values -128..127 (no C++11 needed)
    g_seed = g_seed * 1103515245u + 12345u;
    return (int)((g_seed >> 16) & 0xFF) - 128;
}

// Plain reference of one layer, written independently of the engine.
static void ref_layer(const Layer &L, const vector<int8_t> &w /*[Cout][Cin][K][K]*/,
                      const vector<int16_t> &b, const vector<uint8_t> &fin, vector<uint8_t> &fout) {
    int Hc = (L.H + 2 * L.pad - L.K) / L.S + 1, Wc = (L.W + 2 * L.pad - L.K) / L.S + 1;
    for (int co = 0; co < L.Cout; co++)
        for (int py = 0; py < L.Ho; py++)
            for (int px = 0; px < L.Wo; px++) {
                long long best = -(1LL << 40);
                for (int wy = 0; wy < L.poolk; wy++)
                    for (int wx = 0; wx < L.poolk; wx++) {
                        int oy = py * L.pools + wy, ox = px * L.pools + wx;
                        if (oy >= Hc || ox >= Wc) { printf("bad pool geometry\n"); exit(1); }
                        long long acc = 0;
                        for (int ci = 0; ci < L.Cin; ci++)
                            for (int ky = 0; ky < L.K; ky++)
                                for (int kx = 0; kx < L.K; kx++) {
                                    int iy = oy * L.S - L.pad + ky, ix = ox * L.S - L.pad + kx;
                                    if (iy < 0 || iy >= L.H || ix < 0 || ix >= L.W) continue;
                                    uint8_t raw = fin[L.inoff + (ci * L.H + iy) * L.W + ix];
                                    int a = (L.flags & FLAG_IN_SIGNED) ? (int)(int8_t)raw : (int)raw;
                                    acc += (long long)w[((co * L.Cin + ci) * L.K + ky) * L.K + kx] * a;
                                }
                        if (acc > best) best = acc;
                    }
                long long v = best + b[L.boff + co];
                if ((L.flags & FLAG_RELU) && v < 0) v = 0;
                v = L.shift ? (v + (1LL << (L.shift - 1))) >> L.shift : v;
                long long lo = (L.flags & FLAG_OUT_SIGNED) ? -128 : 0, hi = (L.flags & FLAG_OUT_SIGNED) ? 127 : 255;
                if (v > hi) v = hi;
                if (v < lo) v = lo;
                fout[L.outoff + (co * L.Ho + py) * L.Wo + px] = (uint8_t)v;
            }
}

static int small_test() {
    // layer A: conv 3x9x9 -> (PE+3) ch, K3 S2 pad1, pool 3/2, signed input
    //          (conv out 5x5 -> pooled 2x2); Cout not a multiple of PE on purpose
    // layer B: FC (PE+3)*2*2 -> 10, no ReLU, signed output
    Layer A = {"convA", 3, 9, 9, PE + 3, 3, 2, 1, 3, 2, 2, 2, FLAG_RELU | FLAG_IN_SIGNED, 6, 0, 0, 0, 0, 0};
    Layer B = {"fcB", (PE + 3) * 4, 1, 1, 10, 1, 1, 0, 1, 1, 1, 1, FLAG_OUT_SIGNED, 7, 0, 0, 0, 0, 0};

    vector<int8_t> wA(A.Cout * A.Cin * 9), wB(B.Cout * B.Cin);
    for (size_t i = 0; i < wA.size(); i++) wA[i] = (int8_t)rnd();
    for (size_t i = 0; i < wB.size(); i++) wB[i] = (int8_t)rnd();
    vector<int16_t> bias(A.Cout + B.Cout);
    for (size_t i = 0; i < bias.size(); i++) bias[i] = (int16_t)(rnd() * 16);
    // fmem layout: [table 2 x 96 bytes][biases from byte 192][data from byte 256]
    const int bias_base = 2 * CFG_WORDS * 4, data_base = 256;
    A.boff = 0;
    B.boff = A.Cout;
    A.inoff = data_base;
    A.outoff = data_base + 3 * 81;
    B.inoff = A.outoff;
    B.outoff = A.outoff + A.Cout * 4;
    // arrays are exactly the co-sim depths (the RTL memory model copies that many)
    vector<uint8_t> fmem(COSIM_DEPTH_F, 0);
    for (int i = 0; i < 3 * 81; i++) fmem[A.inoff + i] = (uint8_t)rnd();

    // pack weights: for each group of PE channels, each tap, PE bytes
    vector<int8_t> bytes;
    const Layer *Ls[2] = {&A, &B};
    const vector<int8_t> *Ws[2] = {&wA, &wB};
    int woff = 0;
    for (int l = 0; l < 2; l++) {
        const Layer &L = *Ls[l];
        int N = L.Cin * L.K * L.K, G = (L.Cout + PE - 1) / PE;
        for (int g = 0; g < G; g++)
            for (int t = 0; t < N; t++)
                for (int p = 0; p < PE; p++) {
                    int co = g * PE + p;
                    bytes.push_back(co < L.Cout ? (*Ws[l])[co * N + t] : 0);
                }
        if (l == 0) A.woff = woff; else B.woff = woff;
        woff += G * N;
    }
    vector<wword_t> wmem;
    pack_weights(bytes, wmem);
    wmem.resize(COSIM_DEPTH_W, 0);
    vector<int32_t> cfg(2 * CFG_WORDS, 0);
    make_cfg(A, &cfg[0], bias_base);
    make_cfg(B, &cfg[CFG_WORDS], bias_base);
    write_meta(fmem, cfg, bias, bias_base);
    printf("small test: %d weight words, %d fmem bytes\n", (int)wmem.size(), (int)fmem.size());

    vector<uint8_t> ref = fmem;
    ref_layer(A, wA, bias, ref, ref);
    ref_layer(B, wB, bias, ref, ref);

    alexnet_top(&wmem[0], &fmem[0], 0, 2);

    int err = 0;
    for (size_t i = 0; i < fmem.size(); i++)
        if (fmem[i] != ref[i]) {
            if (err < 10) printf("  mismatch at %d: hw %d ref %d\n", (int)i, fmem[i], ref[i]);
            err++;
        }
    printf("small test: %s (%d mismatches)\n", err ? "FAIL" : "PASS", err);
    return err ? 1 : 0;
}

// ------------------------------------------------------------- full AlexNet
static int full_test(const string &dir, int first, int last) {
    // layer table
    FILE *f = fopen((dir + "/layers.txt").c_str(), "r");
    if (!f) { printf("ERROR: cannot open %s/layers.txt (run export_hls_data.py)\n", dir.c_str()); return 1; }
    vector<Layer> Ls;
    char line[512];
    int file_pe = -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') { sscanf(line, "# pe %d", &file_pe); continue; }
        Layer L;
        memset(&L, 0, sizeof L);
        if (sscanf(line, "%15s %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d", L.name, &L.Cin, &L.H, &L.W,
                   &L.Cout, &L.K, &L.S, &L.pad, &L.poolk, &L.pools, &L.Ho, &L.Wo, &L.flags, &L.shift,
                   &L.Fout, &L.woff, &L.boff) == 17)
            Ls.push_back(L);
    }
    fclose(f);
    // weight offsets depend on PE, so they are recomputed here (the w_off
    // column of layers.txt is only valid for the PE it was exported with)
    long total_words = 0;
    {
        int woff = 0;
        for (size_t l = 0; l < Ls.size(); l++) {
            Ls[l].woff = woff;
            woff += ((Ls[l].Cout + PE - 1) / PE) * Ls[l].Cin * Ls[l].K * Ls[l].K;
        }
        total_words = woff;
    }
    int nl = (int)Ls.size();
    if (last < 0 || last > nl) last = nl;
    if (first < 0) first = 0;

    vector<char> buf0;
    if (!read_file(dir + "/bias.bin", buf0)) return 1;
    vector<int16_t> bias(buf0.size() / 2);
    memcpy(&bias[0], &buf0[0], buf0.size());
    // fmem layout: [layer table, 96 bytes per layer][biases, 2 bytes each]
    //              [image][every layer's output one after another]
    const int bias_base = nl * CFG_WORDS * 4;
    const int data_base = (bias_base + 2 * (int)bias.size() + 3) & ~3;
    int off = data_base + 3 * 224 * 224;
    for (int l = 0; l < nl; l++) {
        Ls[l].inoff = (l == 0) ? data_base : Ls[l - 1].outoff;
        Ls[l].outoff = off;
        off += Ls[l].Cout * Ls[l].Ho * Ls[l].Wo;
    }
    vector<uint8_t> fmem(off, 0);
    vector<int32_t> cfg(nl * CFG_WORDS);
    for (int l = 0; l < nl; l++) make_cfg(Ls[l], &cfg[l * CFG_WORDS], bias_base);
    write_meta(fmem, cfg, bias, bias_base);

    vector<char> buf;
    if (!read_file(dir + "/image.bin", buf)) return 1;
    memcpy(&fmem[data_base], &buf[0], buf.size());
    // inputs of a later first layer come from the golden file of the layer before it
    if (first > 0) {
        if (!read_file(dir + "/golden_q_" + Ls[first - 1].name + ".bin", buf)) return 1;
        memcpy(&fmem[Ls[first].inoff], &buf[0], buf.size());
    }
    char wname[64];
    sprintf(wname, "/weights_pe%d.bin", PE);
    vector<wword_t> wmem;
    {
        string wpath = dir + wname;
        FILE *wf = fopen(wpath.c_str(), "rb");
        if (!wf) { printf("ERROR: cannot open %s (run: python repack_weights.py --pe %d)\n", wpath.c_str(), PE); return 1; }
        fseek(wf, 0, SEEK_END);
        long nbytes = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        printf("reading %s (%ld bytes)\n", wpath.c_str(), nbytes);
        if (nbytes != total_words * PE) {
            printf("ERROR: %s has %ld bytes, expected %ld for PE=%d\n", wpath.c_str(), nbytes, total_words * PE, PE);
            fclose(wf);
            return 1;
        }
        wmem.resize(nbytes / PE);
        vector<unsigned char> chunk(PE * 65536);
        size_t w = 0;
        while (w < wmem.size()) {
            size_t want = wmem.size() - w;
            if (want > 65536) want = 65536;
            size_t got = fread(&chunk[0], PE, want, wf);
            if (got != want) { printf("ERROR: short read in %s\n", wpath.c_str()); fclose(wf); return 1; }
            for (size_t i = 0; i < got; i++, w++)
                for (int p = 0; p < PE; p++)
                    wmem[w].range(8 * p + 7, 8 * p) = chunk[i * PE + p];
        }
        fclose(wf);
    }
    printf("Loaded %d layers, %d weight words (PE=%d), %d biases, fmem %d bytes\n", nl,
           (int)wmem.size(), PE, (int)bias.size(), off);

    int total_err = 0;
    for (int l = first; l < last; l++) {
        const Layer &L = Ls[l];
        printf("\n[%s] %dx%dx%d -> %dx%dx%d ... ", L.name, L.Cin, L.H, L.W, L.Cout, L.Ho, L.Wo);
        fflush(stdout);
        alexnet_top(&wmem[0], &fmem[0], l, l + 1);

        int n = L.Cout * L.Ho * L.Wo;
        vector<char> gq, gf;
        if (!read_file(dir + "/golden_q_" + L.name + ".bin", gq)) return 1;
        if (!read_file(dir + "/golden_f_" + L.name + ".bin", gf)) return 1;
        const float *fl = (const float *)&gf[0];
        bool sgn = (L.flags & FLAG_OUT_SIGNED) != 0;
        double scale = 1.0 / (1 << L.Fout), maxe = 0, se = 0, sr = 0;
        int err = 0, maxd = 0;
        for (int i = 0; i < n; i++) {
            uint8_t hw = fmem[L.outoff + i];
            int d = abs((int)hw - (int)(uint8_t)gq[i]);
            if (d) { err++; if (d > maxd) maxd = d; }
            double v = (sgn ? (int)(int8_t)hw : (int)hw) * scale;
            double e = fabs(v - fl[i]);
            if (e > maxe) maxe = e;
            se += e * e;
            sr += (double)fl[i] * fl[i];
        }
        printf("bit-exact mismatches %d/%d%s\n", err, n, err ? "  <-- FAIL" : "  (PASS)");
        printf("        vs float PyTorch: max |err| %.4f, relative RMS error %.2f%%\n", maxe,
               sr > 0 ? 100.0 * sqrt(se / sr) : 0.0);
        total_err += err;
    }

    if (last == nl) {
        // top-5 of the hardware logits vs the float model
        const Layer &L = Ls[nl - 1];
        vector<string> names;
        FILE *cf = fopen((dir + "/classes.txt").c_str(), "r");
        while (cf && fgets(line, sizeof line, cf)) { line[strcspn(line, "\r\n")] = 0; names.push_back(line); }
        if (cf) fclose(cf);
        vector<char> gf;
        read_file(dir + "/golden_f_" + string(L.name) + ".bin", gf);
        const float *fl = (const float *)&gf[0];
        vector<int> used(L.Cout, 0), usedf(L.Cout, 0);
        printf("\nTop-5   hardware (fixed point)                  | PyTorch float\n");
        for (int k = 0; k < 5; k++) {
            int bi = -1, bf = -1;
            for (int i = 0; i < L.Cout; i++) {
                int v = (int8_t)fmem[L.outoff + i];
                if (!used[i] && (bi < 0 || v > (int8_t)fmem[L.outoff + bi])) bi = i;
                if (!usedf[i] && (bf < 0 || fl[i] > fl[bf])) bf = i;
            }
            used[bi] = usedf[bf] = 1;
            printf("  %d. %4d %-28s %6.2f | %4d %-28s %6.2f\n", k + 1, bi,
                   bi < (int)names.size() ? names[bi].c_str() : "", (int8_t)fmem[L.outoff + bi] / (double)(1 << L.Fout), bf,
                   bf < (int)names.size() ? names[bf].c_str() : "", fl[bf]);
        }
    }
    printf("\n%s: %d bit-exact mismatches in total\n", total_err ? "FAIL" : "PASS", total_err);
    return total_err ? 1 : 0;
}

int main(int argc, char **argv) {
    // biases and the layer table go to the byte-wide port as their raw bytes,
    // which assumes a little-endian PC (x86/ARM: always true)
    setvbuf(stdout, NULL, _IONBF, 0);   // print immediately, even if something crashes later
    printf("alexnet_tb: PE=%d, sizeof(wword_t)=%d\n", PE, (int)sizeof(wword_t));
    // usage: alexnet_tb small                       (co-sim test)
    //        alexnet_tb [data folder] [first last]  (layers 1..8)
    // Without a folder the testbench looks for env ALEXNET_DATA, then for the
    // data/ folder next to the sources as seen from the HLS csim build folder.
    if (argc > 1 && !strcmp(argv[1], "small")) return small_test();
    if (argc == 1 && small_test() != 0) return 1;   // quick self-check first
    int a = 1;
    string dir;
    if (argc > 1 && !isdigit((unsigned char)argv[1][0])) dir = argv[a++];
    if (dir.empty() && getenv("ALEXNET_DATA")) dir = getenv("ALEXNET_DATA");
    if (dir.empty()) {
        // The real data folder is tried first. HLS copies test-bench folders into
        // csim/build only once and never refreshes that copy, so "data" (the copy)
        // is only a last resort: otherwise a newly exported image would be ignored.
        const char *cand[] = {"../../../../hls/data", "../../../../data", "../../../data", "../../data", "../data", "data"};
        for (int i = 0; i < 6 && dir.empty(); i++) {
            FILE *t = fopen((string(cand[i]) + "/layers.txt").c_str(), "r");
            if (t) { fclose(t); dir = cand[i]; }
        }
    }
    if (dir.empty()) {
        printf("ERROR: data folder not found. Run export_hls_data.py first, or set ALEXNET_DATA.\n");
        return 1;
    }
    printf("data folder: %s\n", dir.c_str());
    int first = argc > a ? atoi(argv[a]) - 1 : 0;
    int last = argc > a + 1 ? atoi(argv[a + 1]) : -1;
    return full_test(dir, first, last);
}
