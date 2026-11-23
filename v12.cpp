// Standalone v12: no project headers or input files.
// Build: hipcc --offload-arch=gfx938 -O3 v12.cpp -o v12
// Run: ./v12 [pages=1769] [device=0] [fake_prefix=0]

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

// E4M3FN bytes -> FP32; used by the CPU reference (and by V1).
__host__ __device__ float decode_fp8(uint8_t x) {
    unsigned exponent = (x >> 3) & 15, mantissa = x & 7;
    if (exponent == 15 && mantissa == 7) return NAN;
    float value;
    if (exponent == 0)
        value = float(mantissa) / 512.f;
    else {
        uint32_t bits = ((exponent + 120) << 23) | (mantissa << 20);
        memcpy(&value, &bits, sizeof(value));
    }
    return (x & 128) ? -value : value;
}

// MMAC operands: 8 FP8 bytes; a full D64 fragment contains two operands.
using v4i = int __attribute__((ext_vector_type(4)));
using fp8x8 = uint8_t __attribute__((ext_vector_type(8)));
using fp8x16 = uint8_t __attribute__((ext_vector_type(16)));
using fp32x4 = float __attribute__((ext_vector_type(4)));
using intx2 = int __attribute__((vector_size(8)));
union f8x16_t {
    fp8x16 data;
    struct {
        fp8x8 front, rear;
    };
};

__device__ __forceinline__ void builtin_fp8_mmac(const fp8x8& a, const fp8x8& b, fp32x4& c) {
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(*reinterpret_cast<const intx2*>(&a),
                                                        *reinterpret_cast<const intx2*>(&b),
                                                        c,
                                                        false,
                                                        false);
}

__device__ __forceinline__ void wait_vm() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void wait_lds() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ void mmac_boundary() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_nop 0" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ float relu(float x) {
    float v;
    asm("v_max3_f32 %0, %1, %1, 0" : "=v"(v) : "v"(x));
    return v;
}

using fp32x2 = float __attribute__((ext_vector_type(2)));
// V6c = V6b + per-token scale, full-page output and raw head shuffles.
__device__ __forceinline__ void load_k(const uint8_t* page, int row, int lane, uint8_t* dst) {
    uintptr_t address = reinterpret_cast<uintptr_t>(page);
    v4i desc = {int(__builtin_amdgcn_readfirstlane(uint32_t(address))),
                int(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32))),
                -2,
                0x20000};
    int col = (lane % 8) ^ (lane / 8);
#pragma unroll
    for (int it = 0; it < 2; it++) {
        auto* p = dst + it * 1024;
        __builtin_amdgcn_raw_buffer_load_lds(desc,
                                             *(__attribute__((address_space(3))) int**)(&p),
                                             16,
                                             (lane / 8) * 128 + col * 16,
                                             (row + it * 8) * 128,
                                             0,
                                             0);
    }
    __builtin_amdgcn_sched_barrier(0);
}
__device__ __forceinline__ float xor_head_sum(float x, int lane, int mask) {
    return __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ mask) * 4, __float_as_uint(x)));
}
__global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void kernel(const uint8_t* q,
                                                                            const uint8_t* kv_block,
                                                                            uint64_t kv_stride,
                                                                            const float* weights,
                                                                            uint64_t logits_stride,
                                                                            uint64_t table_stride,
                                                                            const int* lens,
                                                                            float* logits,
                                                                            const int* table,
                                                                            int16_t* masks,
                                                                            int persistent) {
    constexpr int Rows = 2, Groups = 6 / Rows;
    int lane = threadIdx.x, req = blockIdx.x / (persistent * Groups), local = blockIdx.x % (persistent * Groups);
    int first = req * 6 + (local % Groups) * Rows, seed = local / Groups;
    int lengths[Rows], max_len = 0;
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        lengths[r] = max(0, min(int(logits_stride), lens[first + r]));
        max_len = max(max_len, lengths[r]);
    }
    max_len = __builtin_amdgcn_readfirstlane(max_len);
    if (seed * 64 >= max_len) return;
    __shared__ __align__(1024) uint8_t sk[2048];
    f8x16_t rq[Rows][2][2];
    float rw[Rows][8];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int d = 0; d < 2; d++)
                rq[r][h][d] = *reinterpret_cast<const f8x16_t*>(q + uint64_t(first + r) * 4096 +
                                                                (lane % 16 + h * 16) * 128 + (lane / 16) * 16 + d * 64);
#pragma unroll
            for (int c = 0; c < 4; c++) rw[r][h * 4 + c] = weights[(first + r) * 32 + h * 16 + c * 4 + lane / 16];
        }
    }
    const uint64_t table_base = uint64_t(req * 6) * table_stride;
    int physical = __builtin_amdgcn_readfirstlane(table[table_base + seed]);
    const uint8_t* page = kv_block + uint64_t(physical) * kv_stride;
    float scale = reinterpret_cast<const float*>(page + 8192)[lane];
    wait_vm();
    load_k(page, 0, lane, sk);
    const uint64_t mask_stride = (logits_stride + 15) / 16;
    for (int pg = seed; pg * 64 < max_len; pg += persistent) {
        int next_pg = pg + persistent;
        bool has_next = next_pg * 64 < max_len;
        int next_physical = 0;
        if (has_next) next_physical = table[table_base + next_pg];
        const uint8_t* next_page = nullptr;
        float next_scale = 0.f;
        float page_sums[Rows][4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            wait_vm();
            f8x16_t rk[2];
#pragma unroll
            for (int d = 0; d < 2; d++)
                rk[d] = *reinterpret_cast<const f8x16_t*>(sk + (lane % 16) * 128 +
                                                          (((lane / 16 + d * 4) ^ ((lane % 16) & 7)) * 16));
            wait_lds();
            if (i < 3) load_k(page, (i + 1) * 16, lane, sk);
            if (i == 1 && has_next) {
                next_physical = __builtin_amdgcn_readfirstlane(next_physical);
                next_page = kv_block + uint64_t(next_physical) * kv_stride;
                next_scale = reinterpret_cast<const float*>(next_page + 8192)[lane];
            }
            if (i == 3 && has_next) load_k(next_page, 0, lane, sk);
            fp32x4 acc[Rows][2] = {};
#pragma unroll
            for (int d = 0; d < 2; d++) {
#pragma unroll
                for (int r = 0; r < Rows; r++) {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        builtin_fp8_mmac(rk[d].front, rq[r][h][d].front, acc[r][h]);
                        builtin_fp8_mmac(rk[d].rear, rq[r][h][d].rear, acc[r][h]);
                    }
                }
            }
            mmac_boundary();
            fp32x2 pair_sum = {0.f, 0.f};
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    fp32x2 values = {relu(acc[0][h][c]), relu(acc[1][h][c])};
                    fp32x2 weight = {rw[0][h * 4 + c], rw[1][h * 4 + c]};
                    pair_sum = __builtin_elementwise_fma(values, weight, pair_sum);
                }
            }
            pair_sum += fp32x2{xor_head_sum(pair_sum[0], lane, 16), xor_head_sum(pair_sum[1], lane, 16)};
            pair_sum += fp32x2{xor_head_sum(pair_sum[0], lane, 32), xor_head_sum(pair_sum[1], lane, 32)};
            page_sums[0][i] = pair_sum[0];
            page_sums[1][i] = pair_sum[1];
        }
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            float sum = (lane < 16 ? page_sums[r][0] : lane < 32 ? page_sums[r][1]
                         : lane < 48 ? page_sums[r][2] : page_sums[r][3]) * scale;
            int token = pg * 64 + lane;
            bool valid = token < lengths[r] && __float_as_uint(sum) != 0u;
            uint64_t bits = __ballot(valid);
            if (valid) logits[uint64_t(first + r) * logits_stride + token] = sum;
            if (lane == 0) {
                auto* mask_row = masks + uint64_t(first + r) * mask_stride;
                if ((mask_stride & 3) == 0 && pg * 4 + 3 < mask_stride)
                    *reinterpret_cast<uint64_t*>(mask_row + pg * 4) = bits;
                else {
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        if (pg * 4 + i < mask_stride)
                            mask_row[pg * 4 + i] = int16_t(bits >> (16 * i));
                }
            }
        }
        if (has_next) {
            page = next_page;
            scale = next_scale;
        }
    }
}

// A small deterministic random generator; all versions receive identical data.
static uint32_t random_state = 1;
uint32_t random_u32() {
    random_state = random_state * 1664525u + 1013904223u;
    return random_state;
}
uint8_t random_fp8() {
    uint32_t bits = random_u32();
    return uint8_t((bits >> 24) & 0x80) | uint8_t(0x20 + ((bits >> 16) & 31));  // finite E4M3FN
}
void check(hipError_t status) {
    if (status != hipSuccess) {
        fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
        exit(1);
    }
}

int main(int argc, char** argv) {
    // ./vv6c [pages=1769] [device=0] [fake_prefix=0]
    const int pages = argc > 1 ? atoi(argv[1]) : 1769;
    const int device = argc > 2 ? atoi(argv[2]) : 0;
    const bool fake_prefix = argc > 3 && atoi(argv[3]) != 0;
    if (pages < 1 || pages > 4096) {
        fprintf(stderr, "pages must be in [1,4096]\n");
        return 1;
    }
    check(hipSetDevice(device));
    hipDeviceProp_t prop;
    check(hipGetDeviceProperties(&prop, device));
    if (strncmp(prop.gcnArchName, "gfx938", 6) != 0) {
        fprintf(stderr, "This example requires gfx938.\n");
        return 1;
    }

    // Same workload as the long benchmark: 5 requests, 6 queries each.
    const int requests = 5, queries = requests * 6;
    const int seq = pages * 64, mask_stride = seq / 16;
    const int page_bytes = 64 * 128 + 64 * sizeof(float);  // 8448
    const size_t q_bytes = queries * 32 * 128;
    const size_t k_bytes = size_t(requests) * pages * page_bytes;
    const size_t w_bytes = queries * 32 * sizeof(float);
    const size_t lens_bytes = queries * sizeof(int);
    const size_t table_bytes = size_t(queries) * pages * sizeof(int);
    const size_t out_bytes = size_t(queries) * seq * sizeof(float);
    const size_t mask_bytes = size_t(queries) * mask_stride * sizeof(int16_t);

    // Host buffers: only malloc/free, no Tensor, vector, or input files.
    auto* q = static_cast<uint8_t*>(malloc(q_bytes));
    auto* k = static_cast<uint8_t*>(malloc(k_bytes));
    auto* weights = static_cast<float*>(malloc(w_bytes));
    auto* lens = static_cast<int*>(malloc(lens_bytes));
    auto* table = static_cast<int*>(malloc(table_bytes));
    auto* output = static_cast<float*>(malloc(out_bytes));
    auto* mask = static_cast<int16_t*>(malloc(mask_bytes));
    if (!q || !k || !weights || !lens || !table || !output || !mask) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    for (size_t i = 0; i < q_bytes; ++i) q[i] = random_fp8();
    for (int p = 0; p < requests * pages; ++p) {
        auto* page = k + size_t(p) * page_bytes;
        for (int i = 0; i < 64 * 128; ++i) page[i] = random_fp8();
        auto* scales = reinterpret_cast<float*>(page + 64 * 128);
        for (int i = 0; i < 64; ++i) scales[i] = (1 + random_u32() % 100) / 1000.f;
    }
    for (int i = 0; i < queries * 32; ++i) weights[i] = (int(random_u32() % 2001) - 1000) / 1000.f;
    for (int r = 0; r < queries; ++r) {
        lens[r] = seq - 63 + r % 6;  // 113153..113158 with 1769 pages
        for (int p = 0; p < pages; ++p)
            table[r * pages + p] = (r / 6) * pages + pages - 1 - p;  // shared within request
    }

    // Mode 1 emulates fresh fake-prefill cache: zero K AND scale in the prefix.
    // With 1769 pages: 112640 zero tokens followed by 576 random tokens.
    const int prefix_tokens = fake_prefix && seq > 576 ? seq - 576 : 0;
    if (fake_prefix) {
        for (int req = 0; req < requests; ++req)
            for (int p = 0; p < prefix_tokens / 64; ++p) {
                int physical = table[req * 6 * pages + p];
                memset(k + size_t(physical) * page_bytes, 0, page_bytes);
            }
    }
    printf("v6c mode=%s prefix_tokens=%d random_suffix_tokens=%d\n",
           fake_prefix ? "fake-prefix" : "random",
           prefix_tokens,
           seq - prefix_tokens);

    // Device buffers: hipMalloc, then copy the random inputs.
    uint8_t *dq, *dk;
    float *dw, *dout;
    int *dlens, *dtable;
    int16_t* dmask;
    check(hipMalloc(&dq, q_bytes));
    check(hipMalloc(&dk, k_bytes));
    check(hipMalloc(&dw, w_bytes));
    check(hipMalloc(&dlens, lens_bytes));
    check(hipMalloc(&dtable, table_bytes));
    check(hipMalloc(&dout, out_bytes));
    check(hipMalloc(&dmask, mask_bytes));
    check(hipMemcpy(dq, q, q_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dk, k, k_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dw, weights, w_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dlens, lens, lens_bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(dtable, table, table_bytes, hipMemcpyHostToDevice));
    check(hipMemset(dout, 0xff, out_bytes));  // sentinel for unwritten output
    check(hipMemset(dmask, 0, mask_bytes));

    const int persistent = pages < 256 ? pages : 256;
    const int blocks = (queries / 2) * persistent;
    // First launch is used for the correctness check.
    kernel<<<blocks, 64>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent);
    check(hipGetLastError());
    check(hipDeviceSynchronize());
    check(hipMemcpy(output, dout, out_bytes, hipMemcpyDeviceToHost));
    check(hipMemcpy(mask, dmask, mask_bytes, hipMemcpyDeviceToHost));

    // Check the mask everywhere; CPU dot products sample every 4096 tokens
    // plus the first/last valid token, avoiding a huge CPU reference loop.
    int errors = 0, checked = 0;
    float max_error = 0.f;
    for (int r = 0; r < queries; ++r) {
        for (int token = 0; token < seq; ++token) {
            bool keep = (uint16_t(mask[r * mask_stride + token / 16]) >> (token % 16)) & 1;
            uint32_t bits;
            memcpy(&bits, output + r * seq + token, sizeof(bits));
            if ((!keep && bits != 0xffffffffu) || (keep && bits == 0u)) ++errors;
            if (token < prefix_tokens && keep) ++errors;
            if (token >= lens[r]) {
                if (keep) ++errors;
                continue;
            }
            bool prefix_boundary =
                fake_prefix && (token == prefix_tokens - 1 || token == prefix_tokens || token == prefix_tokens + 1);
            if (token != 0 && token != lens[r] - 1 && token % 4096 != 0 && !prefix_boundary) continue;
            const int physical = table[r * pages + token / 64];
            const auto* page = k + size_t(physical) * page_bytes;
            float sum = 0.f;
            for (int head = 0; head < 32; ++head) {
                float dot = 0.f;
                for (int d = 0; d < 128; ++d) {
                    float a = decode_fp8(q[r * 4096 + head * 128 + d]);
                    float b = decode_fp8(page[(token % 64) * 128 + d]);
                    dot = fmaf(a, b, dot);
                }
                sum = fmaf(fmaxf(dot, 0.f), weights[r * 32 + head], sum);
            }
            const auto* scales = reinterpret_cast<const float*>(page + 8192);
            float expected = sum * scales[token % 64];
            float actual = keep ? output[r * seq + token] : 0.f;
            float error = fabsf(actual - expected);
            max_error = fmaxf(max_error, error);
            if (!std::isfinite(actual) || error > 0.002f + 0.002f * fabsf(expected)) ++errors;
            ++checked;
        }
    }
    printf("v6c correctness=%s errors=%d cpu_samples=%d max_abs_error=%g\n",
           errors ? "FAIL" : "PASS",
           errors,
           checked,
           max_error);
    if (errors) return 2;

    // Simple HIP event timing: kernel only, no Graph or test framework.
    for (int i = 0; i < 5; ++i)
        kernel<<<blocks, 64>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent);
    check(hipDeviceSynchronize());
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    const int repeats = 20, rounds = 5;
    float times[rounds];
    for (int round = 0; round < rounds; ++round) {
        check(hipEventRecord(start));
        for (int i = 0; i < repeats; ++i)
            kernel<<<blocks, 64>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent);
        check(hipEventRecord(stop));
        check(hipEventSynchronize(stop));
        check(hipGetLastError());
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        times[round] = ms * 1000.f / repeats;
        printf("v6c round=%d kernel_avg_us=%.3f\n", round, times[round]);
    }
    for (int i = 0; i < rounds; ++i)
        for (int j = i + 1; j < rounds; ++j)
            if (times[j] < times[i]) {
                float t = times[i];
                times[i] = times[j];
                times[j] = t;
            }
    hipFuncAttributes attr;
    check(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)));
    printf(
        "v6c device=%d arch=%s requests=%d queries=%d pages=%d seq=%d "
        "persistent=%d rounds=%d repeats=%d kernel_median_us=%.3f "
        "vgpr=%d lds=%zu\n",
        device,
        prop.gcnArchName,
        requests,
        queries,
        pages,
        seq,
        persistent,
        rounds,
        repeats,
        times[rounds / 2],
        attr.numRegs,
        attr.sharedSizeBytes);

    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    check(hipFree(dq));
    check(hipFree(dk));
    check(hipFree(dw));
    check(hipFree(dlens));
    check(hipFree(dtable));
    check(hipFree(dout));
    check(hipFree(dmask));
    free(q);
    free(k);
    free(weights);
    free(lens);
    free(table);
    free(output);
    free(mask);
    return 0;
}
