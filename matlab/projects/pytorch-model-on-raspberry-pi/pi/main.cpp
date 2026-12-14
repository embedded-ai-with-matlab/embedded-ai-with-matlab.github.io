// Test driver for the generated MNASNet code on the Raspberry Pi.
// Usage: ./mnasnet images.bin numImages scores.bin
// images.bin holds numImages preprocessed images, each 224*224*3 float32 in
// MATLAB (column-major) order. For every image we call the generated function,
// time it, and write the 1,000 scores to scores.bin.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "mnasnetPredict.h"
#include "mnasnetPredict_initialize.h"
#include "mnasnetPredict_terminate.h"

static long readKb(const char *key) {          // memory numbers from /proc
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; long v = -1;
    while (f && fgets(line, sizeof line, f))
        if (!strncmp(line, key, strlen(key))) { sscanf(line + strlen(key), " %ld", &v); break; }
    if (f) fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s images.bin n scores.bin\n", argv[0]); return 1; }
    int n = atoi(argv[2]);
    const size_t inSize = 224 * 224 * 3, outSize = 1000;
    std::vector<float> in(inSize), out(outSize);
    FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[3], "wb");
    if (!fi || !fo) { perror("open"); return 1; }

    auto t0 = std::chrono::steady_clock::now();
    mnasnetPredict_initialize();
    std::chrono::duration<double, std::milli> init = std::chrono::steady_clock::now() - t0;
    printf("initialize (load weights): %.1f ms\n", init.count());

    for (int k = 0; k < n; ++k) {
        if (fread(in.data(), sizeof(float), inSize, fi) != inSize) { fprintf(stderr, "short read\n"); return 1; }
        auto a = std::chrono::steady_clock::now();
        mnasnetPredict(in.data(), out.data());
        std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - a;
        printf("image %d: %.2f ms\n", k, ms.count());
        fwrite(out.data(), sizeof(float), outSize, fo);
    }
    printf("peak memory (VmHWM): %ld kB\n", readKb("VmHWM:"));
    fclose(fi); fclose(fo);
    mnasnetPredict_terminate();
    return 0;
}
