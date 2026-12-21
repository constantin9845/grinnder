// Host <-> GPU copy cost through pinned memory, for replay_trace.py --bounce.
//
//   nvcc -O2 -o bench_copy scripts/bench_copy.cu && ./bench_copy [device]
//
// For each size: back-to-back cudaMemcpyAsync calls on one stream, wall clock
// from the first call to cudaStreamSynchronize (CPU launch + DMA, as a bounce
// worker would see them). Fits  time per copy = fixed + bytes / bandwidth
// through the smallest and the largest size, shows how well that line matches
// the sizes in between, and prints the replay flags.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));      \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static double per_copy_ns(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                          cudaStream_t s, int n) {
    for (int i = 0; i < 16; ++i) CK(cudaMemcpyAsync(dst, src, bytes, kind, s));   // warm-up
    CK(cudaStreamSynchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) CK(cudaMemcpyAsync(dst, src, bytes, kind, s));
    CK(cudaStreamSynchronize(s));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / n;
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s\n\n", dev, prop.name);

    // I/Os in the traces are 512 B .. 128 KiB; the large sizes pin down bandwidth.
    const std::vector<size_t> sizes = {4096, 16384, 65536, 131072,
                                       size_t(1) << 20, size_t(8) << 20, size_t(64) << 20};
    const size_t max_bytes = sizes.back();
    void* host = nullptr;
    void* gpu = nullptr;
    CK(cudaMallocHost(&host, max_bytes));   // pinned, like a bounce buffer
    CK(cudaMalloc(&gpu, max_bytes));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    struct Dir {
        const char* name;
        cudaMemcpyKind kind;
        const char* use;
    };
    const Dir dirs[] = {{"H2D", cudaMemcpyHostToDevice, "bounce reads"},
                        {"D2H", cudaMemcpyDeviceToHost, "bounce writes"}};
    for (const Dir& d : dirs) {
        void* dst = d.kind == cudaMemcpyHostToDevice ? gpu : host;
        const void* src = d.kind == cudaMemcpyHostToDevice ? host : gpu;
        std::vector<double> t;
        for (size_t b : sizes) {
            // ~2 GiB per size, at least 200 and at most 20000 copies
            const int n = static_cast<int>(
                std::max<size_t>(200, std::min<size_t>(20000, (size_t(2) << 30) / b)));
            t.push_back(per_copy_ns(dst, src, b, d.kind, s, n));
        }
        // Line through the smallest and the largest size.
        const double slope = (t.back() - t.front()) / double(sizes.back() - sizes.front());
        const double fixed = t.front() - sizes.front() * slope;
        const double gbps = 1.0 / slope;   // bytes per ns = GB/s

        std::printf("%s (%s)\n", d.name, d.use);
        std::printf("  %10s %12s %10s %14s\n", "bytes", "per copy", "GB/s", "fit");
        for (size_t i = 0; i < sizes.size(); ++i) {
            const double fit = fixed + sizes[i] * slope;
            std::printf("  %10zu %9.2f us %10.2f %11.2f us\n", sizes[i], t[i] / 1e3,
                        sizes[i] / t[i], fit / 1e3);
        }
        std::printf("  -> --copy-ns %.0f --copy-gbps %.1f\n\n", fixed, gbps);
    }
    std::printf("replay_trace.py takes one pair for both directions: use the H2D line\n"
                "(reads are most of the I/Os); rerun with the D2H line to see the spread.\n");

    CK(cudaStreamDestroy(s));
    CK(cudaFree(gpu));
    CK(cudaFreeHost(host));
    return 0;
}
