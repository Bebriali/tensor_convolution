#pragma once

#include "tensor.hpp"

namespace Conv {
    class Convolution {
    public:
        // NHWC input tensor, kernel shape [M, C, K, K]
        static Tensor<float> Naive(
            const Tensor<float>& input,
            const Tensor<float>& kernel,
            size_t stride = 1
        );
    
        static Tensor<float> ImtoCol(
            const Tensor<float>& input,
            const Tensor<float>& kernel,
            size_t stride = 1
        );

        static Tensor<float> conv_optimized_cache(
            const Tensor<float>& input,
            const Tensor<float>& kernel,
            size_t stride = 1
        );

        static Tensor<float> conv_optimized_simd(
            const Tensor<float>& input,
            const Tensor<float>& kernel,
            size_t stride = 1
        );
    };
}