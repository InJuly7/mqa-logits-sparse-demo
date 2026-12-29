        if (v == 1) {
            memcpy(reference.data(), output, out_bytes);
            memcpy(ref_mask.data(), mask, mask_bytes);
        }
        float worst = 0;
        int kept = 0, changed = 0;
        for (int j=0; j<queries*seq; ++j) {
            if (ref_mask[j/16] != mask[j/16]) ++errors;
            if (!(uint16_t(mask[j/16]) >> (j%16) & 1)) continue;
            ++kept;
            float err = fabsf(output[j] - reference[j]);
            if (!std::isfinite(output[j]) || err > 0.002f + 0.002f*fabsf(reference[j])) ++errors;
            if (err) ++changed;
            worst = fmaxf(worst, err);
        }
        printf("CHECK v=%d grid=%d block=64 vgpr=%d lds=%zu private=%zu limit=%d cpu=%d "
               "cpu_err=%g vs_v1=%g kept=%d changed=%d errors=%d\n",
               v, grid(v), a.numRegs, a.sharedSizeBytes, a.localSizeBytes, limit, checked,
               max_error, worst, kept, changed, errors);
        fflush(stdout);
        if (errors) return 2;
    }
    bool reverse = !strcmp(argv[4], "reverse");
    if (!reverse && strcmp(argv[4], "forward")) return 1;
    hipEvent_t begin, end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    // Two samples per version per round. Swap A/A' order on alternating rounds.
    for (int v=1; v<=12; ++v)
        for (int w=0; w<5; ++w) launch(v);
    check(hipDeviceSynchronize());
    for (int round=0; round<31; ++round) {
        for (int pass=0; pass<2; ++pass) {
            for (int n=1; n<=12; ++n) {
                int v = reverse ? 13-n : n;
                if (v == 1 && round >= 11) continue;
                int calls = v == 1 ? 1 : 32;
                check(hipEventRecord(begin));
                for (int k=0; k<calls; ++k) launch(v);
                check(hipEventRecord(end));
                check(hipEventSynchronize(end));
                float ms;
                check(hipEventElapsedTime(&ms, begin, end));
                printf("TIME %d %d %d %d %.9f\n", round, pass^(round&1), v, calls, double(ms)*1000/calls);
            }
        }
        fflush(stdout);
    }
    check(hipEventDestroy(begin));
    check(hipEventDestroy(end));
    return 0;
}
