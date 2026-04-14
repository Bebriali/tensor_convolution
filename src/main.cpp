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

void fillRandom(Tensor<float>& tensor, float minValue = -1.0f, float maxValue = 1.0f) {
    std::mt19937_64 rng(1234567);
    std::uniform_real_distribution<float> dist(minValue, maxValue);

    float* data = tensor.data_ptr();
    for (size_t i = 0; i < tensor.size(); ++i) {
        data[i] = dist(rng);
    }
}

bool nearlyEqual(const Tensor<float>& a, const Tensor<float>& b, float epsilon = 1e-5f) {
    if (a.getDim1() != b.getDim1() || a.getDim2() != b.getDim2() ||
        a.getDim3() != b.getDim3() || a.getDim4() != b.getDim4()) {
        return false;
    }

    auto aSpan = a.data_span();
    auto bSpan = b.data_span();

    for (size_t i = 0; i < aSpan.size(); ++i) {
        float diff = std::fabs(aSpan[i] - bSpan[i]);
        float tolerance = epsilon + epsilon * std::max({1.0f, std::fabs(aSpan[i]), std::fabs(bSpan[i])});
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
    std::chrono::duration<double, std::milli> elapsed = end - start;
    return elapsed.count();
}

struct ConvCase {
    std::string name;
    size_t N;
    size_t H;
    size_t W;
    size_t C;
    size_t M;
    size_t K;
    size_t stride;
};

static double computeFlops(const ConvCase& testCase) {
    const size_t OH = (testCase.H - testCase.K) / testCase.stride + 1;
    const size_t OW = (testCase.W - testCase.K) / testCase.stride + 1;
    return double(testCase.N) * double(OH) * double(OW) * double(testCase.M) * double(testCase.C) * double(testCase.K) * double(testCase.K) * 2.0;
}

int main() {
    std::vector<ConvCase> cases = {
        {"Small", 1, 32, 32, 3, 16, 3, 1},
        {"Large", 2, 128, 128, 32, 64, 3, 1}
    };

    std::cout << std::left << std::setw(12) << "Case"
              << std::setw(18) << "Tensor"
              << std::setw(20) << "Method"
              << std::setw(14) << "Time (ms)"
              << std::setw(12) << "Ratio"
              << std::setw(12) << "GFLOPS"
              << '\n';
    std::cout << std::string(78, '-') << '\n';

    for (auto const& testCase : cases) {
        Tensor<float> input(testCase.N, testCase.H, testCase.W, testCase.C);
        Tensor<float> kernel(testCase.M, testCase.C, testCase.K, testCase.K);
        fillRandom(input);
        fillRandom(kernel);

        auto naiveFunc = [&](const Tensor<float>& in, const Tensor<float>& krn) {
            return Convolution::Naive(in, krn, testCase.stride);
        };
        auto implicitFunc = [&](const Tensor<float>& in, const Tensor<float>& krn) {
            return Convolution::ImtoCol(in, krn, testCase.stride);
        };
        auto cacheFunc = [&](const Tensor<float>& in, const Tensor<float>& krn) {
            return Convolution::conv_optimized_cache(in, krn, testCase.stride);
        };
        auto simdFunc = [&](const Tensor<float>& in, const Tensor<float>& krn) {
            return Convolution::conv_optimized_simd(in, krn, testCase.stride);
        };

        Tensor<float> outputNaive = naiveFunc(input, kernel);
        Tensor<float> outputImplicit = implicitFunc(input, kernel);
        Tensor<float> outputCache = cacheFunc(input, kernel);
        Tensor<float> outputSIMD = simdFunc(input, kernel);

        if (!nearlyEqual(outputNaive, outputImplicit)) {
            std::cerr << "Implicit baseline mismatch for " << testCase.name << std::endl;
            return 1;
        }
        if (!nearlyEqual(outputNaive, outputCache)) {
            std::cerr << "Cache-optimized mismatch for " << testCase.name << std::endl;
            return 1;
        }
        if (!nearlyEqual(outputNaive, outputSIMD)) {
            std::cerr << "SIMD-AVX2 mismatch for " << testCase.name << std::endl;
            return 1;
        }

        const double flops = computeFlops(testCase);
        const double naiveMs = benchmark(input, kernel, naiveFunc);
        const double implicitMs = benchmark(input, kernel, implicitFunc);
        const double cacheMs = benchmark(input, kernel, cacheFunc);
        const double simdMs = benchmark(input, kernel, simdFunc);

        const double naiveGflops = flops / (naiveMs * 1e6);
        const double implicitGflops = flops / (implicitMs * 1e6);
        const double cacheGflops = flops / (cacheMs * 1e6);
        const double simdGflops = flops / (simdMs * 1e6);

        std::ostringstream tensorShape;
        tensorShape << testCase.N << 'x' << testCase.H << 'x' << testCase.W << 'x' << testCase.C;

        std::cout << std::left << std::setw(12) << testCase.name
                  << std::setw(18) << tensorShape.str()
                  << std::setw(20) << "Naive"
                  << std::setw(14) << std::fixed << std::setprecision(2) << naiveMs
                  << std::setw(12) << "-"
                  << std::setw(12) << std::fixed << std::setprecision(2) << naiveGflops
                  << '\n';

        std::cout << std::left << std::setw(12) << ""
                  << std::setw(18) << ""
                  << std::setw(20) << "Implicit"
                  << std::setw(14) << std::fixed << std::setprecision(2) << implicitMs
                  << std::setw(12) << std::fixed << std::setprecision(2) << (naiveMs / implicitMs)
                  << std::setw(12) << std::fixed << std::setprecision(2) << implicitGflops
                  << '\n';

        std::cout << std::left << std::setw(12) << ""
                  << std::setw(18) << ""
                  << std::setw(20) << "Cache-Opt"
                  << std::setw(14) << std::fixed << std::setprecision(2) << cacheMs
                  << std::setw(12) << std::fixed << std::setprecision(2) << (naiveMs / cacheMs)
                  << std::setw(12) << std::fixed << std::setprecision(2) << cacheGflops
                  << '\n';

        std::cout << std::left << std::setw(12) << ""
                  << std::setw(18) << ""
                  << std::setw(20) << "SIMD-AVX2"
                  << std::setw(14) << std::fixed << std::setprecision(2) << simdMs
                  << std::setw(12) << std::fixed << std::setprecision(2) << (naiveMs / simdMs)
                  << std::setw(12) << std::fixed << std::setprecision(2) << simdGflops
                  << '\n';

        std::cout << std::string(78, '-') << '\n';
    }

    std::cout << "Verification passed and benchmark completed." << std::endl;
    return 0;
}