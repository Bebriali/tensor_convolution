# Tensor Convolution Benchmark

## Overview

This project implements convolution for 4D tensors in C++20 using four methods:

- `Naive` - direct nested loops in NHWC layout
- `Implicit` - implicit im2col convolution without explicit lowering
- `Cache-Opt` - cache-friendly blocked implicit convolution
- `SIMD-AVX2` - AVX2-accelerated convolution with vectorized output accumulation

The benchmark compares these methods on a small and a large tensor case.

## Build

From the project root:

```bash
cmake -S . -B build
cmake --build build --target tensor_conv
```

The `CMakeLists.txt` enables the following compiler options for GCC/Clang:

- `-O3`
- `-mavx2`
- `-mfma`
- `-march=native`

## Run

Simply execute the built binary:

```bash
./build/tensor_conv
```

The benchmark prints a table containing:

- `Case` - problem size
- `Tensor` - input tensor shape
- `Method` - convolution variant
- `Time (ms)` - execution time
- `Ratio` - speedup relative to naive
- `GFLOPS` - achieved giga-floating-point operations per second

## Tests

A dedicated test target validates all convolution methods and compares them across multiple tensor sizes and kernel sizes.

To build and run tests:

```bash
cmake --build build --target tensor_test
./build/tensor_test
```

The tests include:

- correctness checks for `Naive`, `ImtoCol`, `conv_optimized_cache`, and `conv_optimized_simd`
- comparisons for kernel sizes `K = 3, 5, 7`
- timing output for naive vs implicit vs cache-friendly vs AVX2 implementations

## Performance Results

### Run 1

```text
Case        Tensor            Method              Time (ms)     Ratio       GFLOPS      
------------------------------------------------------------------------------
Small       1x32x32x3         Naive               2.47          -           0.31        
                              Implicit            1.51          1.64        0.52        
                              Cache-Opt           1.10          2.24        0.71        
                              SIMD-AVX2           0.27          9.03        2.84        
------------------------------------------------------------------------------
Large       2x128x128x32      Naive               1550.74       -           0.75        
                              Implicit            613.59        2.53        1.91        
                              Cache-Opt           378.55        4.10        3.09        
                              SIMD-AVX2           151.78        10.22       7.71        
------------------------------------------------------------------------------
Verification passed and benchmark completed.
```

### Run 2

```text
Case        Tensor            Method              Time (ms)     Ratio       GFLOPS      
------------------------------------------------------------------------------
Small       1x32x32x3         Naive               1.84          -           0.42        
                              Implicit            1.19          1.55        0.66        
                              Cache-Opt           0.58          3.17        1.34        
                              SIMD-AVX2           0.18          10.04       4.24        
------------------------------------------------------------------------------
Large       2x128x128x32      Naive               1558.36       -           0.75        
                              Implicit            611.74        2.55        1.91        
                              Cache-Opt           378.93        4.11        3.09        
                              SIMD-AVX2           151.89        10.26       7.71        
------------------------------------------------------------------------------
Verification passed and benchmark completed.
```

### Run 3

```text
Case        Tensor            Method              Time (ms)     Ratio       GFLOPS      
------------------------------------------------------------------------------
Small       1x32x32x3         Naive               1.62          -           0.48        
                              Implicit            1.03          1.57        0.75        
                              Cache-Opt           0.57          2.84        1.36        
                              SIMD-AVX2           0.18          9.14        4.38        
------------------------------------------------------------------------------
Large       2x128x128x32      Naive               1556.86       -           0.75        
                              Implicit            608.12        2.56        1.92        
                              Cache-Opt           396.10        3.93        2.96        
                              SIMD-AVX2           155.01        10.04       7.55        
------------------------------------------------------------------------------
Verification passed and benchmark completed.
```

## Difficulties Faced

1. **Tensor Layout vs Kernel Layout**
   - The input is stored in NHWC.
   - The best SIMD performance requires the kernel weights to be arranged so `M` is the fastest-changing dimension.
   - Without weight repacking, vectorizing across output channels suffers.

2. **Implicit im2col Index Mapping**
   - Implementing the implicit mapping from the paper required careful conversion of the `j` and `k` indices.
   - Creating the lowered matrix requires unnecessary space, that causes more cashe misses.

3. **Cache Blocking**
   - The cache-opt version needed tiling over `M`, `OH`, and `OW`.
   - It was important to eliminate division and module operations from the inner loops.
   - This method improved memory locality and made blazing fast code.

4. **SIMD Performance**
   - The first SIMD implementation collect kernel values into a local buffer.
   - This vector collecting destroyed performance.
   - The fix was to reorder the inner loops so the output vector is accumulated in registers.
