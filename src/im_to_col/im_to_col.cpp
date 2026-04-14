#include "tensor.hpp"
#include "convolution.hpp"

#include <algorithm>
#include <cassert>
#include <immintrin.h>
#include <vector>

using namespace Conv;

Tensor<float> Convolution::ImtoCol(const Tensor<float>& input, const Tensor<float>& kernel, size_t stride) {
    const size_t N = input.getDim1();
    const size_t H = input.getDim2();
    const size_t W = input.getDim3();
    const size_t C = input.getDim4();

    const size_t M = kernel.getDim1();
    const size_t K = kernel.getDim3(); // KH == KW == K
    const size_t KC = K * K * C;

    const size_t OH = (H - K) / stride + 1;
    const size_t OW = (W - K) / stride + 1;
    const size_t PQ = OH * OW;

    Tensor<float> output(N, OH, OW, M);
    const float* kData = kernel.data_ptr();
    float* outData = output.data_ptr();

    const size_t BM = 32;
    const size_t BJ = 64;

    for (size_t n = 0; n < N; ++n) {
        float* batchOut = outData + n * (PQ * M);

        for (size_t jb = 0; jb < PQ; jb += BJ) {
            size_t jbEnd = std::min(jb + BJ, PQ);

            for (size_t mb = 0; mb < M; mb += BM) {
                size_t mbEnd = std::min(mb + BM, M);

                for (size_t k = 0; k < KC; ++k) {
                    const size_t ky = k / (K * C);
                    const size_t kx = (k / C) % K;
                    const size_t c = k % C;

                    for (size_t j = jb; j < jbEnd; ++j) {
                        const size_t p = j / OW;
                        const size_t q = j % OW;
                        const size_t in_h = p * stride + ky;
                        const size_t in_w = q * stride + kx;

                        const float val_in = input(n, in_h, in_w, c);
                        float* outPtr = batchOut + j * M + mb;
                        const float* kernelPtr = kData + mb * KC + c * K * K + ky * K + kx;

                        for (size_t m = 0; m < mbEnd - mb; ++m) {
                            outPtr[m] += val_in * kernelPtr[m * KC];
                        }
                    }
                }
            }
        }
    }

    return output;
}

Tensor<float> Convolution::conv_optimized_cache(const Tensor<float>& input, const Tensor<float>& kernel, size_t stride) {
    const size_t N = input.getDim1();
    const size_t H = input.getDim2();
    const size_t W = input.getDim3();
    const size_t C = input.getDim4();

    const size_t M = kernel.getDim1();
    const size_t K = kernel.getDim3();
    const size_t KC = K * K * C;

    const size_t OH = (H - K) / stride + 1;
    const size_t OW = (W - K) / stride + 1;
    const size_t PQ = OH * OW;

    Tensor<float> output(N, OH, OW, M);
    const float* kData = kernel.data_ptr();
    float* outData = output.data_ptr();

    const size_t BM = 32;
    const size_t BP = 8;
    const size_t BQ = 8;

    for (size_t n = 0; n < N; ++n) {
        float* batchOut = outData + n * PQ * M;

        for (size_t p0 = 0; p0 < OH; p0 += BP) {
            size_t pEnd = std::min(p0 + BP, OH);
            for (size_t q0 = 0; q0 < OW; q0 += BQ) {
                size_t qEnd = std::min(q0 + BQ, OW);
                for (size_t m0 = 0; m0 < M; m0 += BM) {
                    size_t mEnd = std::min(m0 + BM, M);

                    for (size_t ky = 0; ky < K; ++ky) {
                        for (size_t kx = 0; kx < K; ++kx) {
                            for (size_t c = 0; c < C; ++c) {
                                for (size_t p = p0; p < pEnd; ++p) {
                                    size_t in_h = p * stride + ky;
                                    for (size_t q = q0; q < qEnd; ++q) {
                                        size_t in_w = q * stride + kx;
                                        float val_in = input(n, in_h, in_w, c);

                                        float* outPtr = batchOut + ((p * OW + q) * M + m0);
                                        const float* kernelPtr = kData + (m0 * KC + c * K * K + ky * K + kx);

                                        for (size_t m = 0, kOff = 0; m < mEnd - m0; ++m, kOff += KC) {
                                            outPtr[m] += val_in * kernelPtr[kOff];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return output;
}

Tensor<float> Convolution::conv_optimized_simd(const Tensor<float>& input, const Tensor<float>& kernel, size_t stride) {
    const size_t N = input.getDim1();
    const size_t H = input.getDim2();
    const size_t W = input.getDim3();
    const size_t C = input.getDim4();

    const size_t M = kernel.getDim1();
    const size_t K = kernel.getDim3();
    const size_t KC = K * K * C;

    const size_t OH = (H - K) / stride + 1;
    const size_t OW = (W - K) / stride + 1;
    const size_t PQ = OH * OW;

    Tensor<float> output(N, OH, OW, M);
    const float* kData = kernel.data_ptr();
    float* outData = output.data_ptr();

    const size_t M8 = (M / 8) * 8;

    for (size_t n = 0; n < N; ++n) {
        float* batchOut = outData + n * PQ * M;

        for (size_t ky = 0; ky < K; ++ky) {
            for (size_t kx = 0; kx < K; ++kx) {
                for (size_t m0 = 0; m0 < M8; m0 += 8) {
                    std::vector<float> kBlock(C * 8);
                    for (size_t c = 0; c < C; ++c) {
                        const float* kernelPtr = kData + (m0 * KC + c * K * K + ky * K + kx);
                        for (int i = 0; i < 8; ++i) {
                            kBlock[c * 8 + i] = *(kernelPtr + i * KC);
                        }
                    }

                    for (size_t p = 0; p < OH; ++p) {
                        for (size_t q = 0; q < OW; ++q) {
                            float* outBase = batchOut + ((p * OW + q) * M + m0);
                            __m256 outVec = _mm256_loadu_ps(outBase);

                            for (size_t c = 0; c < C; ++c) {
                                float inVal = input(n, p * stride + ky, q * stride + kx, c);
                                __m256 inVec = _mm256_set1_ps(inVal);
                                __m256 kVec = _mm256_loadu_ps(kBlock.data() + c * 8);
                                outVec = _mm256_fmadd_ps(inVec, kVec, outVec);
                            }

                            _mm256_storeu_ps(outBase, outVec);
                        }
                    }
                }

                for (size_t p = 0; p < OH; ++p) {
                    for (size_t q = 0; q < OW; ++q) {
                        float* outBase = batchOut + ((p * OW + q) * M);
                        for (size_t m = M8; m < M; ++m) {
                            float outVal = outBase[m];
                            for (size_t c = 0; c < C; ++c) {
                                float inVal = input(n, p * stride + ky, q * stride + kx, c);
                                const float kernelVal = *(kData + (m * KC + c * K * K + ky * K + kx));
                                outVal += inVal * kernelVal;
                            }
                            outBase[m] = outVal;
                        }
                    }
                }
            }
        }
    }

    return output;
}
