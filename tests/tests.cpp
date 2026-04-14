#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

#include "tensor.hpp"
#include "convolution.hpp"

using namespace Conv;

void fillRandom(Tensor<float>& tensor) {
    static std::mt19937_64 rng(1234567);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float* data = tensor.data_ptr();
    for (size_t i = 0; i < tensor.size(); ++i) {
        data[i] = dist(rng);
    }
}

void fillSequential(Tensor<float>& tensor) {
    float value = 1.0f;
    for (size_t i = 0; i < tensor.size(); ++i) {
        tensor.data_ptr()[i] = value++;
    }
}

bool nearlyEqual(const Tensor<float>& a, const Tensor<float>& b, float epsilon = 1e-5f) {
    if (a.getDim1() != b.getDim1() || a.getDim2() != b.getDim2() ||
        a.getDim3() != b.getDim3() || a.getDim4() != b.getDim4()) {
        return false;
    }

    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a.data_ptr()[i] - b.data_ptr()[i]);
        float maxAbs = std::max(std::fabs(a.data_ptr()[i]), std::fabs(b.data_ptr()[i]));
        float tolerance = epsilon + epsilon * std::max(1.0f, maxAbs);
        if (diff > tolerance) {
            return false;
        }
    }
    return true;
}

template <typename Func>
double benchmark(const Tensor<float>& input, const Tensor<float>& kernel, Func conv) {
    auto start = std::chrono::steady_clock::now();
    Tensor<float> result = conv(input, kernel);
    auto end = std::chrono::steady_clock::now();
    (void)result;
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void printOutputMatrix(const Tensor<float>& output) {
    size_t N = output.getDim1();
    size_t OH = output.getDim2();
    size_t OW = output.getDim3();
    size_t M = output.getDim4();

    for (size_t n = 0; n < N; ++n) {
        std::cout << "Batch " << n << " output:\n";
        for (size_t m = 0; m < M; ++m) {
            std::cout << "Channel " << m << ":\n";
            for (size_t oh = 0; oh < OH; ++oh) {
                for (size_t ow = 0; ow < OW; ++ow) {
                    std::cout << std::setw(8) << output(n, oh, ow, m);
                }
                std::cout << '\n';
            }
            std::cout << '\n';
        }
    }
}

void compareMethods(const std::string& name, const Tensor<float>& input, const Tensor<float>& kernel, size_t stride) {
    Tensor<float> outputNaive = Convolution::Naive(input, kernel, stride);
    Tensor<float> outputImplicit = Convolution::ImtoCol(input, kernel, stride);
    Tensor<float> outputCache = Convolution::conv_optimized_cache(input, kernel, stride);
    Tensor<float> outputSIMD = Convolution::conv_optimized_simd(input, kernel, stride);

    if (!nearlyEqual(outputNaive, outputImplicit)) {
        std::cerr << name << ": Implicit mismatch\n";
        std::exit(1);
    }
    if (!nearlyEqual(outputNaive, outputCache)) {
        std::cerr << name << ": Cache-Opt mismatch\n";
        std::exit(1);
    }
    if (!nearlyEqual(outputNaive, outputSIMD)) {
        std::cerr << name << ": SIMD-AVX2 mismatch\n";
        std::exit(1);
    }

    std::cout << name << " passed: all methods match.\n";
}

void benchmarkMethods(const std::string& name, const Tensor<float>& input, const Tensor<float>& kernel, size_t stride) {
    auto naiveMs = benchmark(input, kernel, [&](auto&& a, auto&& b) { return Convolution::Naive(a, b, stride); });
    auto implicitMs = benchmark(input, kernel, [&](auto&& a, auto&& b) { return Convolution::ImtoCol(a, b, stride); });
    auto cacheMs = benchmark(input, kernel, [&](auto&& a, auto&& b) { return Convolution::conv_optimized_cache(a, b, stride); });
    auto simdMs = benchmark(input, kernel, [&](auto&& a, auto&& b) { return Convolution::conv_optimized_simd(a, b, stride); });

    std::cout << std::left << std::setw(22) << name
              << std::setw(12) << naiveMs
              << std::setw(12) << implicitMs
              << std::setw(12) << cacheMs
              << std::setw(12) << simdMs
              << '\n';
}

void runKernelSizeTests() {
    std::cout << "\n"
              << "=== Kernel size and implementation comparison ===\n";
    std::cout << std::left << std::setw(22) << "Case"
              << std::setw(12) << "Naive"
              << std::setw(12) << "Implicit"
              << std::setw(12) << "Cache-Opt"
              << std::setw(12) << "SIMD-AVX2"
              << '\n';
    std::cout << std::string(70, '-') << '\n';

    const std::vector<std::tuple<std::string, size_t, size_t, size_t, size_t>> cases = {
        {"16x16x3", 1, 16, 16, 3},
        {"24x24x3", 1, 24, 24, 3},
        {"32x32x3", 1, 32, 32, 3}
    };

    for (auto const& [name, N, H, W, C] : cases) {
        for (size_t K : {3ull, 5ull, 7ull}) {
            std::ostringstream label;
            label << name << " K=" << K;
            Tensor<float> input(N, H, W, C);
            Tensor<float> kernel(16, C, K, K);
            fillRandom(input);
            fillRandom(kernel);
            compareMethods(label.str(), input, kernel, 1);
            benchmarkMethods(label.str(), input, kernel, 1);
        }
    }
}

void runMatrixConvExample() {
    Tensor<float> input(1, 4, 4, 1);
    Tensor<float> kernel(1, 1, 3, 3);

    fillSequential(input);
    for (size_t ky = 0; ky < 3; ++ky) {
        for (size_t kx = 0; kx < 3; ++kx) {
            kernel(0, 0, ky, kx) = 1.0f;
        }
    }

    std::cout << "\n"
              << "Matrix convolution example result:\n";
    Tensor<float> result = Convolution::Naive(input, kernel, 1);
    printOutputMatrix(result);
}

int main() {
    std::cout << "Running convolution method tests...\n";
    runKernelSizeTests();
    runMatrixConvExample();
    std::cout << "\n"
              << "All convolution tests passed successfully.\n";
    return 0;
}
