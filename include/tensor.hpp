#pragma once

#include <vector>
#include <cassert>
#include <stdexcept>
#include <span>

namespace Conv{
    template <typename T>
    class Tensor {
    private:
        size_t dim1, dim2, dim3, dim4; // dimensions of 4D tensor
        std::vector<T> data;
    
    public:
        Tensor(size_t dimension1, size_t dimension2, size_t dimension3, size_t dimension4)
            : dim1(dimension1), dim2(dimension2), dim3(dimension3), dim4(dimension4), 
            data(dimension1 * dimension2 * dimension3 * dimension4, T())
        {}
        
        T& at(const std::vector<size_t>& coords) {
            assert(coords.size() == 4);
            size_t index = ((coords[0] * dim2 + coords[1]) * dim3 + coords[2]) * dim4 + coords[3];
            try {
                return data.at(index);
            } catch (const std::out_of_range& e) {
                throw std::out_of_range("Tensor index out of range");
            }
        }
    
        T& at(size_t x, size_t y, size_t z, size_t t) {
            size_t index = ((x * dim2 + y) * dim3 + z) * dim4 + t;
            return data.at(index);
        }
    
        T& operator()(size_t i, size_t j, size_t k, size_t l) {
            return data[((i * dim2 + j) * dim3 + k) * dim4 + l];
        }
    
        // Const versions
        const T& at(const std::vector<size_t>& coords) const {
            assert(coords.size() == 4);
            size_t index = ((coords[0] * dim2 + coords[1]) * dim3 + coords[2]) * dim4 + coords[3];
            return data.at(index);
        }
    
        const T& at(size_t x, size_t y, size_t z, size_t t) const {
            size_t index = ((x * dim2 + y) * dim3 + z) * dim4 + t;
            return data.at(index);
        }
    
        const T& operator()(size_t i, size_t j, size_t k, size_t l) const {
            return data[((i * dim2 + j) * dim3 + k) * dim4 + l];
        }
    
        // Raw access helpers
        T*                  data_ptr()  noexcept        { return data.data(); }
        const T*            data_ptr()  const noexcept  { return data.data(); }
        std::span<T>        data_span() noexcept        { return std::span<T>(data); }
        std::span<const T>  data_span() const noexcept  { return std::span<const T>(data); }
        size_t              size()      const noexcept  { return data.size(); }
    
        // Getters
        size_t getDim1() const { return dim1; }
        size_t getDim2() const { return dim2; }
        size_t getDim3() const { return dim3; }
        size_t getDim4() const { return dim4; }
    };
}