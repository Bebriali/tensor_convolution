#include "tensor.hpp"
#include "convolution.hpp"

using namespace Conv;

Tensor<float> Convolution::Naive(const Tensor<float>& input, const Tensor<float>& kernel, size_t stride) {
    size_t N = input.getDim1();
    size_t H = input.getDim2();
    size_t W = input.getDim3();
    size_t C = input.getDim4();

    size_t M = kernel.getDim1();
    size_t Ck = kernel.getDim2();
    size_t KH = kernel.getDim3();
    size_t KW = kernel.getDim4();

    assert(C == Ck);
    assert(KH == KW);

    size_t OH = (H - KH) / stride + 1;
    size_t OW = (W - KW) / stride + 1;

    Tensor<float> output(N, OH, OW, M);

    for (size_t n = 0; n < N; ++n) {
        for (size_t oh = 0; oh < OH; ++oh) {
            for (size_t ow = 0; ow < OW; ++ow) {
                for (size_t m = 0; m < M; ++m) {
                    float sum = 0.0f;
                    for (size_t c = 0; c < C; ++c) {
                        for (size_t kh = 0; kh < KH; ++kh) {
                            for (size_t kw = 0; kw < KW; ++kw) {
                                size_t in_h = oh * stride + kh;
                                size_t in_w = ow * stride + kw;
                                sum += input(n, in_h, in_w, c) * kernel(m, c, kh, kw);
                            }
                        }
                    }
                    output(n, oh, ow, m) = sum;
                }
            }
        }
    }

    return output;
}