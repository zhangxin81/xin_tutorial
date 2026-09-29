#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t status = (expr);                                           \
        if (status != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(status));               \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct Options {
    int rows = 4096;
    int cols = 1024;
    int iters = 200;
    int warmup = 30;
    float epsilon = 1.0e-5f;
    float offset = 0.0f;
    float scale = 1.0f;
    std::string kernel = "all";
};

struct Stats {
    double ms = 0.0;
    double gbps = 0.0;
    double max_abs = 0.0;
    double rms = 0.0;
    int nonfinite = 0;
};

__inline__ __device__ float warp_reduce_sum(float value)
{
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    return value;
}

__inline__ __device__ float block_reduce_sum(float value)
{
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warp_count = (blockDim.x + 31) >> 5;

    value = warp_reduce_sum(value);
    if (lane == 0) {
        warp_sums[warp] = value;
    }
    __syncthreads();

    value = (threadIdx.x < warp_count) ? warp_sums[lane] : 0.0f;
    if (warp == 0) {
        value = warp_reduce_sum(value);
    }
    return value;
}

struct PairSum {
    float sum;
    float sum_sq;
};

__inline__ __device__ PairSum block_reduce_pair(PairSum value)
{
    __shared__ float warp_sum[32];
    __shared__ float warp_sum_sq[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warp_count = (blockDim.x + 31) >> 5;

    value.sum = warp_reduce_sum(value.sum);
    value.sum_sq = warp_reduce_sum(value.sum_sq);
    if (lane == 0) {
        warp_sum[warp] = value.sum;
        warp_sum_sq[warp] = value.sum_sq;
    }
    __syncthreads();

    value.sum = (threadIdx.x < warp_count) ? warp_sum[lane] : 0.0f;
    value.sum_sq = (threadIdx.x < warp_count) ? warp_sum_sq[lane] : 0.0f;
    if (warp == 0) {
        value.sum = warp_reduce_sum(value.sum);
        value.sum_sq = warp_reduce_sum(value.sum_sq);
    }
    return value;
}

__global__ void ln_block_two_pass_kernel(const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows,
                                         int cols,
                                         float epsilon)
{
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        local_sum += x[row * cols + col];
    }
    float row_sum = block_reduce_sum(local_sum);

    __shared__ float shared_mean;
    __shared__ float shared_inv_std;
    if (threadIdx.x == 0) {
        shared_mean = row_sum / static_cast<float>(cols);
    }
    __syncthreads();

    float mean = shared_mean;
    float local_var = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float diff = x[row * cols + col] - mean;
        local_var = fmaf(diff, diff, local_var);
    }
    float row_var = block_reduce_sum(local_var);
    if (threadIdx.x == 0) {
        shared_inv_std = rsqrtf(row_var / static_cast<float>(cols) + epsilon);
    }
    __syncthreads();

    float inv_std = shared_inv_std;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        y[row * cols + col] = (x[row * cols + col] - mean) * inv_std;
    }
}

__global__ void ln_warp_two_pass_kernel(const float* __restrict__ x,
                                        float* __restrict__ y,
                                        int rows,
                                        int cols,
                                        float epsilon)
{
    int lane = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= rows) {
        return;
    }

    float local_sum = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        local_sum += x[row * cols + col];
    }
    float row_sum = warp_reduce_sum(local_sum);
    float mean = __shfl_sync(0xffffffffu, row_sum, 0) / static_cast<float>(cols);

    float local_var = 0.0f;
    for (int col = lane; col < cols; col += 32) {
        float diff = x[row * cols + col] - mean;
        local_var = fmaf(diff, diff, local_var);
    }
    float row_var = warp_reduce_sum(local_var);
    float inv_std = rsqrtf(__shfl_sync(0xffffffffu, row_var, 0) /
                               static_cast<float>(cols) +
                           epsilon);

    for (int col = lane; col < cols; col += 32) {
        y[row * cols + col] = (x[row * cols + col] - mean) * inv_std;
    }
}

__global__ void ln_block_joint_moments_kernel(const float* __restrict__ x,
                                              float* __restrict__ y,
                                              int rows,
                                              int cols,
                                              float epsilon)
{
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    PairSum local{0.0f, 0.0f};
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = x[row * cols + col];
        local.sum += v;
        local.sum_sq = fmaf(v, v, local.sum_sq);
    }
    PairSum reduced = block_reduce_pair(local);

    __shared__ float shared_mean;
    __shared__ float shared_inv_std;
    if (threadIdx.x == 0) {
        float mean = reduced.sum / static_cast<float>(cols);
        float variance = reduced.sum_sq / static_cast<float>(cols) - mean * mean;
        shared_mean = mean;
        shared_inv_std = rsqrtf(fmaxf(variance, 0.0f) + epsilon);
    }
    __syncthreads();

    float mean = shared_mean;
    float inv_std = shared_inv_std;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        y[row * cols + col] = (x[row * cols + col] - mean) * inv_std;
    }
}

static Options parse_args(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        auto eat_int = [&](const char* prefix, int& value) {
            size_t n = std::strlen(prefix);
            if (std::strncmp(argv[i], prefix, n) == 0) {
                value = std::atoi(argv[i] + n);
                return true;
            }
            return false;
        };
        auto eat_float = [&](const char* prefix, float& value) {
            size_t n = std::strlen(prefix);
            if (std::strncmp(argv[i], prefix, n) == 0) {
                value = std::atof(argv[i] + n);
                return true;
            }
            return false;
        };
        if (eat_int("--rows=", opt.rows) || eat_int("--cols=", opt.cols) ||
            eat_int("--iters=", opt.iters) || eat_int("--warmup=", opt.warmup) ||
            eat_float("--epsilon=", opt.epsilon) ||
            eat_float("--offset=", opt.offset) || eat_float("--scale=", opt.scale)) {
            continue;
        }
        const char* kernel_prefix = "--kernel=";
        size_t n = std::strlen(kernel_prefix);
        if (std::strncmp(argv[i], kernel_prefix, n) == 0) {
            opt.kernel = argv[i] + n;
            continue;
        }
        if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--rows=N] [--cols=N] [--iters=N] [--warmup=N] "
                        "[--offset=X] [--scale=X] [--kernel=all|block2|warp|joint]\n",
                        argv[0]);
            std::exit(0);
        }
        std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
        std::exit(2);
    }
    if (opt.rows <= 0 || opt.cols <= 0 || opt.iters <= 0 || opt.warmup < 0) {
        std::fprintf(stderr, "Invalid rows/cols/iters/warmup\n");
        std::exit(2);
    }
    return opt;
}

static void cpu_reference(const std::vector<float>& x,
                          std::vector<double>& ref,
                          const Options& opt)
{
    ref.resize(static_cast<size_t>(opt.rows) * opt.cols);
    for (int row = 0; row < opt.rows; ++row) {
        double sum = 0.0;
        for (int col = 0; col < opt.cols; ++col) {
            sum += static_cast<double>(x[static_cast<size_t>(row) * opt.cols + col]);
        }
        double mean = sum / static_cast<double>(opt.cols);
        double var = 0.0;
        for (int col = 0; col < opt.cols; ++col) {
            double diff = static_cast<double>(x[static_cast<size_t>(row) * opt.cols + col]) - mean;
            var += diff * diff;
        }
        double inv_std = 1.0 / std::sqrt(var / static_cast<double>(opt.cols) + opt.epsilon);
        for (int col = 0; col < opt.cols; ++col) {
            ref[static_cast<size_t>(row) * opt.cols + col] =
                (static_cast<double>(x[static_cast<size_t>(row) * opt.cols + col]) - mean) * inv_std;
        }
    }
}

static void launch_kernel(const std::string& name,
                          const float* d_x,
                          float* d_y,
                          const Options& opt)
{
    constexpr int block_threads = 256;
    if (name == "block2") {
        ln_block_two_pass_kernel<<<opt.rows, block_threads>>>(d_x, d_y, opt.rows, opt.cols,
                                                              opt.epsilon);
    } else if (name == "warp") {
        int warps_per_block = block_threads / 32;
        int blocks = (opt.rows + warps_per_block - 1) / warps_per_block;
        ln_warp_two_pass_kernel<<<blocks, block_threads>>>(d_x, d_y, opt.rows, opt.cols,
                                                           opt.epsilon);
    } else if (name == "joint") {
        ln_block_joint_moments_kernel<<<opt.rows, block_threads>>>(d_x, d_y, opt.rows,
                                                                   opt.cols, opt.epsilon);
    } else {
        std::fprintf(stderr, "Unknown kernel name: %s\n", name.c_str());
        std::exit(2);
    }
    CUDA_CHECK(cudaGetLastError());
}

static Stats run_one(const std::string& name,
                     const float* d_x,
                     float* d_y,
                     std::vector<float>& h_y,
                     const std::vector<double>& ref,
                     const Options& opt)
{
    for (int i = 0; i < opt.warmup; ++i) {
        launch_kernel(name, d_x, d_y, opt);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < opt.iters; ++i) {
        launch_kernel(name, d_x, d_y, opt);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    size_t n = static_cast<size_t>(opt.rows) * opt.cols;
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));

    Stats stats;
    stats.ms = static_cast<double>(total_ms) / opt.iters;
    double squared = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(h_y[i])) {
            stats.nonfinite += 1;
            continue;
        }
        double err = std::abs(static_cast<double>(h_y[i]) - ref[i]);
        stats.max_abs = std::max(stats.max_abs, err);
        squared += err * err;
    }
    stats.rms = std::sqrt(squared / static_cast<double>(n));

    double passes = (name == "joint") ? 2.0 : 3.0;
    double bytes = static_cast<double>(n) * sizeof(float) * passes;
    stats.gbps = bytes / (stats.ms * 1.0e-3) / 1.0e9;
    return stats;
}

int main(int argc, char** argv)
{
    Options opt = parse_args(argc, argv);
    size_t n = static_cast<size_t>(opt.rows) * opt.cols;

    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("gpu,name=%s,cc=%d.%d\n", prop.name, prop.major, prop.minor);
    std::printf("config,rows=%d,cols=%d,iters=%d,warmup=%d,epsilon=%.9g,offset=%.9g,scale=%.9g\n",
                opt.rows, opt.cols, opt.iters, opt.warmup, opt.epsilon, opt.offset, opt.scale);

    std::vector<float> h_x(n);
    std::mt19937 rng(12345);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        h_x[i] = opt.offset + opt.scale * normal(rng);
    }

    std::vector<double> ref;
    auto ref_begin = std::chrono::steady_clock::now();
    cpu_reference(h_x, ref, opt);
    auto ref_end = std::chrono::steady_clock::now();
    double ref_sec = std::chrono::duration<double>(ref_end - ref_begin).count();
    std::printf("cpu_reference_seconds,%.6f\n", ref_sec);

    float* d_x = nullptr;
    float* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<std::string> kernels;
    if (opt.kernel == "all") {
        kernels = {"block2", "warp", "joint"};
    } else {
        kernels = {opt.kernel};
    }

    std::vector<float> h_y(n);
    std::printf("kernel,avg_ms,nominal_gbps,max_abs,rms,nonfinite\n");
    for (const auto& kernel : kernels) {
        Stats stats = run_one(kernel, d_x, d_y, h_y, ref, opt);
        std::printf("%s,%.6f,%.3f,%.9g,%.9g,%d\n", kernel.c_str(), stats.ms,
                    stats.gbps, stats.max_abs, stats.rms, stats.nonfinite);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    return 0;
}
