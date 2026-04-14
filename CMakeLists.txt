cmake_minimum_required(VERSION 3.10)
project(TensorConvolution)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include_directories(include)

add_executable(tensor_conv
    src/main.cpp
    src/naive/naive.cpp
    src/im_to_col/im_to_col.cpp
)

enable_testing()
add_executable(tensor_test
    tests/tests.cpp
    src/naive/naive.cpp
    src/im_to_col/im_to_col.cpp
)
add_test(NAME tensor_test COMMAND tensor_test)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(tensor_conv PRIVATE -O3 -mavx2 -mfma -march=native)
    target_compile_options(tensor_test PRIVATE -O3 -mavx2 -mfma -march=native)
endif()