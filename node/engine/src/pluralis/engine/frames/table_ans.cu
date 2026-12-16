// The table ANS of a coded frame's symbols (`frames.table_ans`): range ANS with a frequency table per class of
// channels, one warp a lane, and per frame either the shared tables both stages build from the cut's spectrum or a
// table per class fitted to the frame's own symbols, sent in the frame, whichever codes it smaller.
//
// Precedent: the fixed-table coder of the codec research (research/fixed-table-ans, `kernels.cu`, whose kernels below,
// ft_*, are its own) and its per-frame tables (`adapt.cu`, the ad_* kernels), measured on an RTX PRO 6000 Blackwell.
//
// Rows. A frame codes n rows of d int16 symbols, the channels in the tables' coding order (V's columns sorted by the
// cut's spectrum), so position p has class p * NCLASS / d. Row r's lane l holds positions [l*d/L, (l+1)*d/L) and is its
// own rANS stream: 32-bit state, 16-bit words, frequencies summing to 2**PREC. A symbol q in [-KCLIP, KCLIP] is the
// symbol q + KCLIP; a larger one is ESCSYM, then in the same lane e = 2 * min(|q| - KCLIP - 1, OVER) + sign from the
// escape table, and past OVER |q| as two raw bytes.
//
// Frame, in 16-bit words: AMAGIC, the mode (0 the shared tables, 1 the frame's own, 2 the symbols raw), the shared
// tables' digest; then for modes 0 and 1 the coder's frame: HEADER words (magic, PREC, L, n low, n high, d, 0, 0), a
// word count a lane, the lanes' words back to back; and for mode 1 last the table block, TBW words: field
// c * NPACK + s (class c, symbol s < NSYM - 1) holds that frequency in PREC bits, packed low bit first, ESC's being
// 2**PREC less the rest. Mode 2 carries the n * d symbols as they are, for a frame some lane of which outgrew its slot.
// A frame's own frequencies are 0 for a symbol its class doesn't use and at least 1 for one it does, ESC's and the
// symbol 0's always at least 1, so none is 2**PREC, which the state's renormalisation can't take.
//
// Why a warp a lane: a lane's steps are serial, and a step that loads from memory or branches costs a GPU thread far
// more than its arithmetic. The 32 threads of a warp read a lane's symbols and words 32 at a time (a run), the serial
// steps of a run keep to registers (`__shfl_sync`), and a decode step finds its symbol by comparing the slot with the
// class's 32 cumulative frequencies at once (`__ballot_sync`, `__popc`).
//
// PREC, NSYM (32: a warp a class's table), NCLASS, ESCSYM, KCLIP, OVER and AMAGIC come through -D flags.

#include <cstdint>
#include <cuda_runtime.h>

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define MASK ((1u << PREC) - 1u)
#define MTOT (1u << PREC)
#define RANS_L (1u << 16)
#define HEADER 8
#define PREFIX 3
#define MAGIC 0xA5F7u
#define RAW_BITS (PREC - 8)
#define RAW_FC(b) (((1u << RAW_BITS) << 16) | ((b) << RAW_BITS))
#define RAW_RCP (0xFFFFFFFFu >> RAW_BITS)
#define FULL 0xFFFFFFFFu
#define CHUNK 1024
#define SPARE 136
#define NPACK (NSYM - 1)
#define TBW ((NCLASS * NPACK * PREC + 15) / 16)

__device__ __forceinline__ u32 warp_sum(u32 v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

// words before this lane's: the totals of the chunks before its chunk, then the counts before it in its chunk
template <typename C>
__device__ __forceinline__ u32 lane_offset(const C* counts, const u32* chunk_total, int lane, int t) {
    const int chunk = lane / CHUNK;
    u32 s = 0;
    for (int i = t; i < chunk; i += 32) s += chunk_total[i];
    for (int i = chunk * CHUNK + t; i < lane; i += 32) s += (u32)counts[i];
    return warp_sum(s);
}

template <typename C>
__device__ __forceinline__ void chunk_sums(const C* counts, int n_lanes, u32* chunk_total) {
    const int chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), t = threadIdx.x & 31;
    if (chunk * CHUNK >= n_lanes) return;
    const int end = min(n_lanes, (chunk + 1) * CHUNK);
    u32 s = 0;
    for (int i = chunk * CHUNK + t; i < end; i += 32) s += (u32)counts[i];
    s = warp_sum(s);
    if (t == 0) chunk_total[chunk] = s;
}

static __global__ void ft_sums32(const u32* counts, int n_lanes, u32* chunk_total) { chunk_sums(counts, n_lanes, chunk_total); }
static __global__ void ft_sums16(const u16* counts, int n_lanes, u32* chunk_total) { chunk_sums(counts, n_lanes, chunk_total); }

// every lane into its scratch slot of cap words, written downwards so the words end up in decoding order, its word
// count into counts; meta[1] = 1 when a lane outgrew its slot
static __global__ void ft_enc(const short* q, int n_rows, int d, int L, int cap, u32 cmagic, const u32* enc,
                              const u32* rcp, u16* scratch, u32* counts, int* meta) {
    const int lane = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), t = threadIdx.x & 31;
    if (lane >= n_rows * L) return;
    const int r = lane / L, l = lane % L;
    const int p0 = (int)((u32)l * (u32)d / (u32)L), p1 = (int)((u32)(l + 1) * (u32)d / (u32)L);
    const short* row = q + (long long)r * d;
    u16* base = scratch + (long long)lane * cap;
    u32 x = RANS_L, obuf = 0;
    int ptr = cap, nb = 0;
    bool bad = false;

#define CODE(fc, rc, f) { u32 qd = __umulhi(x, rc), rem = x - qd * f;                                     \
        if (rem >= f) { qd += 1; rem -= f; }                                                              \
        x = (qd << PREC) + rem + (fc & 0xFFFFu); }
#define PUT_FAST(fc_, rc_) { const u32 fc = (fc_), rc = (rc_), f = fc >> 16;                              \
        const bool em = x >= (f << (32 - PREC));                                                          \
        if (em && t == nb) obuf = x & 0xFFFFu;                                                            \
        nb += em ? 1 : 0; x = em ? x >> 16 : x;                                                           \
        CODE(fc, rc, f) }
#define PUT_COLD(fc_, rc_) { const u32 fc = (fc_), rc = (rc_), f = fc >> 16;                              \
        if (x >= (f << (32 - PREC))) { --ptr; if (t == 0) base[ptr] = (u16)x; x >>= 16; }                 \
        CODE(fc, rc, f) }
#define FLUSH() { if (t < nb) base[ptr - 1 - t] = (u16)obuf; ptr -= nb; nb = 0; }

    for (int p = p1; p > p0;) {
        if (ptr < SPARE) { bad = true; break; }
        const int m = min(32, p - p0), pb = p - m;
        const bool valid = t < m;
        const int v = valid ? (int)row[pb + t] : 0;
        const u32 c = valid ? __umulhi((u32)(pb + t), cmagic) : 0u;
        const u32 mag = (u32)(v < 0 ? -v : v), sign = v < 0 ? 1u : 0u;
        const bool esc = mag > KCLIP;
        u32 extra = esc ? mag - KCLIP - 1 : 0u;
        if (extra > OVER) extra = OVER;
        const u32 i1 = c * NSYM + (esc ? (u32)ESCSYM : (u32)(v + KCLIP));
        const u32 fc1 = enc[i1], rc1 = rcp[i1];
        u32 fc2 = 0, rc2 = 0;
        if (esc) { const u32 i2 = NCLASS * NSYM + 2 * extra + sign; fc2 = enc[i2]; rc2 = rcp[i2]; }
        const u32 escmask = __ballot_sync(FULL, esc);
        for (int k = m - 1; k >= 0;) {
            const u32 below = escmask & ((2u << k) - 1u);
            const int e = below ? 31 - __clz((int)below) : -1;
            for (; k > e; --k) PUT_FAST(__shfl_sync(FULL, fc1, k), __shfl_sync(FULL, rc1, k))
            if (e >= 0) {
                FLUSH()
                const u32 mk = __shfl_sync(FULL, mag, e);
                if (mk - KCLIP - 1 >= OVER) {
                    PUT_COLD(RAW_FC(mk & 0xFFu), RAW_RCP)
                    PUT_COLD(RAW_FC(mk >> 8), RAW_RCP)
                }
                PUT_COLD(__shfl_sync(FULL, fc2, e), __shfl_sync(FULL, rc2, e))
                PUT_COLD(__shfl_sync(FULL, fc1, e), __shfl_sync(FULL, rc1, e))
                k = e - 1;
            }
        }
        FLUSH()
        p = pb;
    }
    if (!bad && t == 0) { base[ptr - 1] = (u16)x; base[ptr - 2] = (u16)(x >> 16); }
    ptr -= 2;
    if (t == 0) { counts[lane] = bad ? 0u : (u32)(cap - ptr); if (bad) meta[1] = 1; }
#undef FLUSH
#undef PUT_COLD
#undef PUT_FAST
#undef CODE
}

// the lanes to their place in the coder's frame; the last lane writes the frame's length to meta[0]
static __global__ void ft_pack(const u16* scratch, const u32* counts, const u32* chunk_total, int n_rows, int d,
                               int L, int cap, u16* out, int* meta) {
    const int n_lanes = n_rows * L;
    const int lane = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), t = threadIdx.x & 31;
    if (lane >= n_lanes) return;
    const u32 c = counts[lane];
    const u32 off = lane_offset(counts, chunk_total, lane, t);
    if (lane == 0 && t < HEADER) {
        const u32 h[HEADER] = {MAGIC, PREC, (u32)L, (u32)n_rows & 0xFFFFu, (u32)n_rows >> 16, (u32)d, 0u, 0u};
        out[t] = (u16)h[t];
    }
    if (t == 0) {
        out[HEADER + lane] = (u16)c;
        if (lane == n_lanes - 1) meta[0] = HEADER + n_lanes + (int)(off + c);
    }
    const u16* src = scratch + (long long)lane * cap + (cap - (int)c);
    u16* dst = out + HEADER + n_lanes + off;
    for (u32 i = t; i < c; i += 32) dst[i] = src[i];
}

// a lane never reads past its own words, and must come back to its encoder's start having read exactly them, or
// meta[1] is set
static __global__ void ft_dec(const u16* frame, const u32* chunk_total, int n_rows, int d, int L, int per, u32 cmagic,
                              const u16* cum, const u32* lut, short* q, int* meta) {
    const int n_lanes = n_rows * L;
    const int lane = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), t = threadIdx.x & 31;
    if (lane >= n_lanes) return;
    const int r = lane / L, l = lane % L;
    const int p0 = (int)((u32)l * (u32)d / (u32)L), p1 = (int)((u32)(l + 1) * (u32)d / (u32)L);
    const int cnt = frame[HEADER + lane];
    const u16* w = frame + HEADER + n_lanes + lane_offset(frame + HEADER, chunk_total, lane, t);
    short* row = q + (long long)r * d;
    u32 wbuf = t < cnt ? (u32)w[t] : 0u;
    u32 x = (__shfl_sync(FULL, wbuf, 0) << 16) | __shfl_sync(FULL, wbuf, 1);
    int pos = 2;
    u32 cur = __umulhi((u32)p0, cmagic);
    int next = (int)(cur + 1) * per;
    u32 lo = cum[cur * (NSYM + 1) + t], hi = cum[cur * (NSYM + 1) + t + 1];

#define WORD_COLD() if (x < RANS_L) { x = (x << 16) | (pos < cnt ? (u32)w[pos] : 0u); ++pos; }

    for (int p = p0; p < p1;) {
        if (p >= next) { cur += 1; next += per; lo = cum[cur * (NSYM + 1) + t]; hi = cum[cur * (NSYM + 1) + t + 1]; }
        int m = min(min(32, p1 - p), next - p);
        const int bp = pos;
        wbuf = bp + t < cnt ? (u32)w[bp + t] : 0u;
        int val = 0, k = 0, s = 0;
        for (; k < m; ++k) {
            const u32 slot = x & MASK;
            s = __popc(__ballot_sync(FULL, lo <= slot)) - 1;
            const u32 cs = __shfl_sync(FULL, lo, s), fs = __shfl_sync(FULL, hi, s) - cs;
            x = fs * (x >> PREC) + slot - cs;
            if (x < RANS_L) { x = (x << 16) | __shfl_sync(FULL, wbuf, pos - bp); ++pos; }
            if (t == k) val = s - KCLIP;
            if (s == ESCSYM) break;
        }
        if (k < m) {
            const u32 e = lut[((u32)NCLASS << PREC) + (x & MASK)];
            x = ((e >> PREC) & MASK) * (x >> PREC) + (e & MASK);
            WORD_COLD()
            const u32 sym = e >> 24, sign = sym & 1u, extra = sym >> 1;
            u32 mag = extra + KCLIP + 1;
            if (extra == OVER) {
                u32 sl = x & MASK;
                const u32 h8 = sl >> RAW_BITS;
                x = ((x >> PREC) << RAW_BITS) | (sl & ((1u << RAW_BITS) - 1u));
                WORD_COLD()
                sl = x & MASK;
                const u32 l8 = sl >> RAW_BITS;
                x = ((x >> PREC) << RAW_BITS) | (sl & ((1u << RAW_BITS) - 1u));
                WORD_COLD()
                mag = (h8 << 8) | l8;
            }
            if (t == k) val = sign ? -(int)mag : (int)mag;
            m = k + 1;
        }
        if (t < m) row[p + t] = (short)val;
        p += m;
    }
    if (t == 0 && (cnt < 2 || x != RANS_L || pos != cnt)) meta[1] = 1;
#undef WORD_COLD
}

// counts [NCLASS * NSYM] (zeroed) += the frame's symbols by class; grid x over positions, 256 a block (d a multiple of
// 32, so a warp's positions share a class), y over rows
static __global__ void ad_hist(const short* q, int n_rows, int d, u32 cmagic, u32* counts) {
    __shared__ u32 h[NCLASS * NSYM];
    for (int i = threadIdx.x; i < NCLASS * NSYM; i += blockDim.x) h[i] = 0u;
    __syncthreads();
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < d) {
        const u32 base = __umulhi((u32)p, cmagic) * NSYM;
        for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
            const int v = q[(long long)r * d + p];
            const u32 key = base + ((v > KCLIP || v < -KCLIP) ? (u32)ESCSYM : (u32)(v + KCLIP));
            const u32 peers = __match_any_sync(__activemask(), key);
            if ((threadIdx.x & 31u) == (u32)(__ffs(peers) - 1)) atomicAdd(&h[key], (u32)__popc(peers));
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NCLASS * NSYM; i += blockDim.x)
        if (h[i]) atomicAdd(&counts[i], h[i]);
}

// a warp a class, thread t symbol t: the frame's own frequencies, their encoder entries, and the bits the class's
// symbols cost under them and under the shared tables
static __global__ void ad_build(const u32* counts, const u32* fix_enc, u32* a_enc, u32* a_rcp, u16* a_freq,
                                float* bits) {
    const int c = blockIdx.x, t = threadIdx.x;
    const u32 k = counts[c * NSYM + t];
    const bool present = k > 0u || t == ESCSYM || t == KCLIP;
    const u32 np = (u32)__popc(__ballot_sync(FULL, present));
    u64 tot = k;
    for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(FULL, tot, o);
    if (tot == 0) tot = 1;
    u32 f = present ? (u32)(((u64)k * (u64)(MTOT - np)) / tot) + 1u : 0u;
    u32 s = f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    u32 best = (f << 5) | (31u - (u32)t);
    for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(FULL, best, o));
    if ((u32)t == 31u - (best & 31u)) f += MTOT - s;
    u32 incl = f;
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_up_sync(FULL, incl, o);
        if (t >= o) incl += y;
    }
    a_enc[c * NSYM + t] = (f << 16) | (incl - f);
    a_rcp[c * NSYM + t] = f ? FULL / f : 0u;
    a_freq[c * NSYM + t] = (u16)f;
    const u32 ff = fix_enc[c * NSYM + t] >> 16;
    float ba = k ? (float)k * ((float)PREC - log2f((float)f)) : 0.f;
    float bf = k ? (float)k * ((float)PREC - log2f((float)ff)) : 0.f;
    for (int o = 16; o > 0; o >>= 1) {
        ba += __shfl_xor_sync(FULL, ba, o);
        bf += __shfl_xor_sync(FULL, bf, o);
    }
    if (t == 0) { bits[2 * c] = ba; bits[2 * c + 1] = bf; }
}

// the frame's mode (force: -1 the cheaper, 0 the shared tables, 1 its own) and the class entries ft_enc reads; a
// lane's final state carries up to 16 bits of its symbols for nothing, so each estimate is first less 16 bits a lane
static __global__ void ad_choose(const float* bits, int force, int n_lanes, const u32* fix_enc, const u32* fix_rcp,
                                 const u32* a_enc, const u32* a_rcp, u32* enc, u32* rcp, int* mode) {
    __shared__ int m;
    if (threadIdx.x < 32) {
        float a = 0.f, f = 0.f;
        if (force < 0)
            for (int c = threadIdx.x; c < NCLASS; c += 32) { a += bits[2 * c]; f += bits[2 * c + 1]; }
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(FULL, a, o);
            f += __shfl_xor_sync(FULL, f, o);
        }
        if (threadIdx.x == 0) {
            const float free_bits = 16.f * (float)n_lanes;
            a = fmaxf(a - free_bits, 0.f);
            f = fmaxf(f - free_bits, 0.f);
            m = force >= 0 ? force : (a + 16.f * (float)TBW < f ? 1 : 0);
            *mode = m;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NCLASS * NSYM; i += blockDim.x) {
        enc[i] = m ? a_enc[i] : fix_enc[i];
        rcp[i] = m ? a_rcp[i] : fix_rcp[i];
    }
}

// meta: [0] the coder's frame length (ft_pack), [1] a lane outgrew its slot, [2] the mode (ad_choose), [3] the whole
// frame's length, written here with the frame's three leading words and, for mode 1, the table block
static __global__ void ad_finish(const u16* a_freq, u32 digest, u16* out, int* meta) {
    const int md = meta[2], words = meta[0];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        out[0] = (u16)AMAGIC;
        out[1] = (u16)md;
        out[2] = (u16)digest;
        meta[3] = PREFIX + words + (md ? TBW : 0);
    }
    if (!md) return;
    u16* tb = out + PREFIX + words;
    for (int w = i; w < TBW; w += gridDim.x * blockDim.x) {
        const int b0 = 16 * w;
        u32 v = 0u;
        for (int e = b0 / PREC; e * PREC < b0 + 16 && e < NCLASS * NPACK; ++e) {
            const u32 f = a_freq[(e / NPACK) * NSYM + e % NPACK];
            const int sh = e * PREC - b0;
            v |= sh >= 0 ? (f << sh) : (f >> -sh);
        }
        tb[w] = (u16)(v & 0xFFFFu);
    }
}

// a warp a class: the class's cumulative frequencies ft_dec reads, from a mode-1 frame's table block (its last TBW of
// `size` words); meta[1] = 1 when they don't sum to 2**PREC with ESC at least 1
static __global__ void ad_dec_tables(const u16* frame, long long size, u16* cum, int* meta) {
    const int c = blockIdx.x, t = threadIdx.x;
    const u16* tb = frame + size - TBW;
    u32 f = 0u;
    if (t < NPACK) {
        const int b = (c * NPACK + t) * PREC, w = b >> 4, sh = b & 15;
        const u32 lo = tb[w], hi = w + 1 < TBW ? (u32)tb[w + 1] : 0u;
        f = ((lo | (hi << 16)) >> sh) & MASK;
    }
    u32 s = f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (t == NSYM - 1) f = s < MTOT ? MTOT - s : 0u;
    if (t == 0 && s >= MTOT) meta[1] = 1;
    u32 incl = f;
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_up_sync(FULL, incl, o);
        if (t >= o) incl += y;
    }
    u16* dst = cum + c * (NSYM + 1);
    dst[t] = (u16)(incl - f);
    if (t == NSYM - 1) dst[NSYM] = (u16)incl;
}

// ------------------------------------------------------------------------------------------------------ launchers
// Every kernel runs on `stream`, the caller's (torch's current stream), one warp a lane or a class.

int table_ans_lane_cap(int d, int lanes) { return ((d + lanes - 1) / lanes + SPARE + 31) / 32 * 32; }

int table_ans_prefix_words() { return PREFIX; }

int table_ans_header_words() { return HEADER; }

int table_ans_block_words() { return TBW; }

cudaError_t table_ans_encode(const short* q, int n, int d, int lanes, int force, u32 digest, u32 cmagic, int hist_rows,
                             const u32* fix_enc, const u32* fix_rcp, u32* enc, u32* rcp, u32* a_enc, u32* a_rcp,
                             u16* a_freq, u32* hist, float* bits, u16* scratch, u32* counts, u32* chunk_total,
                             u16* out, int* meta, cudaStream_t stream) {
    const int n_lanes = n * lanes, cap = table_ans_lane_cap(d, lanes);
    cudaError_t status = cudaMemsetAsync(meta, 0, 4 * sizeof(int), stream);
    if (status != cudaSuccess) return status;
    if (force != 0) {
        status = cudaMemsetAsync(hist, 0, NCLASS * NSYM * sizeof(u32), stream);
        if (status != cudaSuccess) return status;
        ad_hist<<<dim3((d + 255) / 256, hist_rows), 256, 0, stream>>>(q, n, d, cmagic, hist);
        ad_build<<<NCLASS, 32, 0, stream>>>(hist, fix_enc, a_enc, a_rcp, a_freq, bits);
    }
    ad_choose<<<1, 256, 0, stream>>>(bits, force, n_lanes, fix_enc, fix_rcp, a_enc, a_rcp, enc, rcp, meta + 2);
    ft_enc<<<n_lanes, 32, 0, stream>>>(q, n, d, lanes, cap, cmagic, enc, rcp, scratch, counts, meta);
    if (n_lanes > CHUNK) ft_sums32<<<(n_lanes + CHUNK - 1) / CHUNK, 32, 0, stream>>>(counts, n_lanes, chunk_total);
    ft_pack<<<n_lanes, 32, 0, stream>>>(scratch, counts, chunk_total, n, d, lanes, cap, out + PREFIX, meta);
    ad_finish<<<(TBW + 255) / 256, 256, 0, stream>>>(a_freq, digest, out, meta);
    return cudaGetLastError();
}

cudaError_t table_ans_decode(const u16* frame, long long size, int n, int d, int lanes, int mode, int per, u32 cmagic,
                             const u16* fix_cum, u16* cum, const u32* lut, u32* chunk_total, short* q, int* meta,
                             cudaStream_t stream) {
    cudaError_t status = cudaMemsetAsync(meta, 0, 2 * sizeof(int), stream);
    if (status != cudaSuccess) return status;
    if (mode == 2) {
        return cudaMemcpyAsync(q, frame + PREFIX, (size_t)n * d * sizeof(short), cudaMemcpyDeviceToDevice, stream);
    }
    const u16* tables = fix_cum;
    if (mode == 1) {
        ad_dec_tables<<<NCLASS, 32, 0, stream>>>(frame, size, cum, meta);
        tables = cum;
    }
    const u16* coded = frame + PREFIX;
    const int n_lanes = n * lanes;
    if (n_lanes > CHUNK) ft_sums16<<<(n_lanes + CHUNK - 1) / CHUNK, 32, 0, stream>>>(coded + HEADER, n_lanes, chunk_total);
    ft_dec<<<n_lanes, 32, 0, stream>>>(coded, chunk_total, n, d, lanes, per, cmagic, tables, lut, q, meta);
    return cudaGetLastError();
}
