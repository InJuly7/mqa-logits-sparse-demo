"""Generate one host runner, keeping each demo's device code in its own namespace."""
from pathlib import Path
from textwrap import indent

src = Path("demos/v12.cpp").read_text()
print(src[:src.index("// E4M3FN")])
print("#include <vector>")
for group in ("mqa", "warm"):
    for i in range(1, 13):
        print(f'namespace {group}{i:02d} {{\n#include "demos/v{i}.cpp"\n}}')
print("using mqa12::check, mqa12::decode_fp8, mqa12::random_fp8, mqa12::random_u32;")
print(src[src.index("int main("):src.index("    const int blocks =")])
print("""
    printf("device=%s arch=%s CU=%d clock_kHz=%d\\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.clockRate);
    auto grid = [&](int v) { return v == 1 ? queries*pages : (v == 2 ? queries : queries/2)*persistent; };
    auto launch = [&](int id) {
        int blocks = grid(abs(id));
        switch (id) {""")
for sign, group in [(1, "mqa"), (-1, "warm")]:
    for i in range(1, 13):
        print(f"        case {sign*i}: {group}{i:02d}::kernel<<<blocks, 64>>>("
              "dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, persistent); break;")
print("""
        default: abort();
        }
        check(hipGetLastError());
    };
    if (argc != 5) return 1; // pages device fake_prefix forward|reverse|pmc
    if (!strcmp(argv[4], "pmc")) {
        for (int v=1; v<=12; ++v) {
            for (int w=0; w<5; ++w) launch(-v);
            check(hipDeviceSynchronize());
            launch(v);
            check(hipDeviceSynchronize());
        }
        return 0;
    }
    const void* kernels[] = {nullptr,""")
for i in range(1, 13):
    print(f"        reinterpret_cast<const void*>(mqa{i:02d}::kernel),")
print("""
    };
    std::vector<float> reference(queries*seq);
    std::vector<int16_t> ref_mask(queries*mask_stride);
    for (int v=1; v<=12; v++) {
        hipFuncAttributes a;
        int limit;
        check(hipFuncGetAttributes(&a, kernels[v]));
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&limit, kernels[v], 64, 0));
        check(hipMemset(dout, 0xff, out_bytes));
        check(hipMemset(dmask, 0, mask_bytes));
        launch(v);
""")
print(indent(src[src.index("    check(hipDeviceSynchronize());"):src.index('    printf("v6c correctness')], "    "))
print(Path("tools/measure.inc").read_text())
