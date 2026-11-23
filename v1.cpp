// Standalone v1: no project headers or input files.
// Build: hipcc --offload-arch=gfx938 -O3 v1.cpp -o v1
// Run: ./v1 [pages=1769] [device=0] [fake_prefix=0]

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

// CTA: Cooperative Thread Array 即 thread block
// One query/page per CTA; one token per lane, no LDS or MMAC.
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
    int row = blockIdx.x / table_stride, pg = blockIdx.x % table_stride, lane = threadIdx.x;
    int len = max(0, min(int(logits_stride), lens[row]));
    if (pg * 64 >= len) return;
    int physical = table[uint64_t(row / 6 * 6) * table_stride + pg];
    const uint8_t* page = kv_block + uint64_t(physical) * kv_stride;
    int token = pg * 64 + lane;
    float sum = 0;
    if (token < len) {
        for (int h = 0; h < 32; h++) {
            float dot = 0;
#pragma unroll 4
            for (int d = 0; d < 128; d++)
                dot = fmaf(decode_fp8(q[uint64_t(row) * 4096 + h * 128 + d]), decode_fp8(page[lane * 128 + d]), dot);
            sum = fmaf(fmaxf(dot, 0.f), weights[row * 32 + h], sum);
        }
        sum *= reinterpret_cast<const float*>(page + 8192)[lane];
    }
    bool valid = token < len && __float_as_uint(sum) != 0u;
    // GPU 的 wavefront 内投票指令：把各个线程自己的 valid，汇总成一个位掩码。
    uint64_t bits = __ballot(valid);
    if (valid) logits[uint64_t(row) * logits_stride + token] = sum;
    if (lane < 4 && pg * 4 + lane < int((logits_stride + 15) / 16))
        masks[uint64_t(row) * ((logits_stride + 15) / 16) + pg * 4 + lane] = int16_t(bits >> (lane * 16));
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
    // ./vv1 [pages=1769] [device=0] [fake_prefix=0]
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
    printf("v1 mode=%s prefix_tokens=%d random_suffix_tokens=%d\n", fake_prefix ? "fake-prefix" : "random",
           prefix_tokens, seq - prefix_tokens);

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
    const int blocks = queries * pages;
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
    printf("v1 correctness=%s errors=%d cpu_samples=%d max_abs_error=%g\n", errors ? "FAIL" : "PASS", errors, checked,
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
        printf("v1 round=%d kernel_avg_us=%.3f\n", round, times[round]);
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
        "v1 device=%d arch=%s requests=%d queries=%d pages=%d seq=%d "
        "persistent=%d rounds=%d repeats=%d kernel_median_us=%.3f "
        "vgpr=%d lds=%zu\n",
        device, prop.gcnArchName, requests, queries, pages, seq, persistent, rounds, repeats, times[rounds / 2],
        attr.numRegs, attr.sharedSizeBytes);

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
