#include "extra/check.hpp"
#include "renderGL/scan.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(){
  try {
    {
      cudaStream_t stream = nullptr;
      std::mt19937 random(0x5ca1u);
      std::uniform_int_distribution<unsigned> byte(0, 255);
      std::array<uint8_t, 256> input{};
      for (auto &value : input) value = byte(random) < 96 ? 0 : static_cast<uint8_t>(byte(random) | 1u);

      for (std::size_t size : {std::size_t{0}, std::size_t{1}, std::size_t{2},
                               std::size_t{127}, std::size_t{255}, std::size_t{256}}) {
        std::vector<uint32_t> expected(size);
        unsigned total = 0;
        for (std::size_t i = 0; i < size; ++i) {
          expected[i] = total;
          total += input[i] != 0;
        }
        // Allocate at least one element because zero-byte cudaMalloc is invalid.
        DeviceBuffer<uint8_t> device_input(size ? size : 1);
        DeviceBuffer<uint32_t> naive(size ? size : 1), small(size ? size : 1), sweep(size ? size : 1);
        if (size) CUDA_CHECK(cudaMemcpy(device_input.data(), input.data(), size, cudaMemcpyHostToDevice));
        const unsigned naive_total = meep::scan::naive(device_input, naive, size, stream);
        const unsigned small_total = meep::scan::small(device_input, small, size, stream);
        const unsigned sweep_total = meep::scan::sweep(device_input, sweep, size, stream);
        if (naive_total != total || small_total != total || sweep_total != total)
          throw std::runtime_error("incorrect scan total for size " + std::to_string(size));
        if (size) {
          std::vector<uint32_t> naive_result(size), small_result(size), sweep_result(size);
          CUDA_CHECK(cudaMemcpy(naive_result.data(), naive.data(), size * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(small_result.data(), small.data(), size * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(sweep_result.data(), sweep.data(), size * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          for (std::size_t i = 0; i < size; ++i) {
            if (naive_result[i] != expected[i] || small_result[i] != expected[i] || sweep_result[i] != expected[i])
              throw std::runtime_error("incorrect scan at index " + std::to_string(i) +
                                       " for size " + std::to_string(size));
          }
        }
      }
      std::cout << "Naive, small, and sweep byte scans match the CPU oracle.\n";
    }
  } catch (const std::exception &error) {
    std::cerr << "scan_byte: " << error.what() << '\n';
    return 1;
  }
}
