#include "extra/check.hpp"
#include "renderGL/scan.hpp"

#include <array>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv){
  bool csv = false;
  bool large_only = false;
  unsigned repetitions = 20;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--csv") csv = true;
    else if (arg == "--large-only") large_only = true;
    else if (arg == "--runs" && i + 1 < argc) {
      std::string value(argv[++i]);
      auto result = std::from_chars(value.data(), value.data() + value.size(), repetitions);
      if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || repetitions == 0) {
        std::cerr << "--runs requires a positive integer\n";
        return 1;
      }
    } else {
      std::cerr << "Usage: scan_test [--csv] [--runs N] [--large-only]\n";
      return 1;
    }
  }
  try {
    if (csv) std::cout << "variant,size,average_ms,runs\n";
    {
      cudaStream_t stream = nullptr;
      std::mt19937 random(0xDEADBEEF);
      std::uniform_int_distribution<unsigned> byte(0, 255);
      constexpr std::size_t max_size = 1u << 25;
      std::vector<uint8_t> input(max_size);
      for (auto &value : input) value = byte(random) < 96 ? 0 : static_cast<uint8_t>(byte(random));

      std::vector<std::size_t> sizes;
      for (std::size_t size = 4; size <= max_size; size *= 2) sizes.push_back(size);
      for (std::size_t size : sizes) {
        std::vector<uint32_t> expected(size);
        uint32_t total = 0;
        for (std::size_t i = 0; i < size; ++i) {
          expected[i] = total;
          total += input[i];
        }
        DeviceBuffer<uint8_t> device_input(size ? size : 1);
        DeviceBuffer<uint32_t> output(size ? size : 1);
        if (size) CUDA_CHECK(cudaMemcpy(device_input.data(), input.data(), size, cudaMemcpyHostToDevice));

        auto check = [&](const char *name, auto run) {
          double elapsed_ms = 0;
          std::vector<uint32_t> actual(size);
          for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
            const auto start = std::chrono::steady_clock::now();
            const unsigned actual_total = run();
            const auto finish = std::chrono::steady_clock::now();
            elapsed_ms += std::chrono::duration<double, std::milli>(finish - start).count();
            if (actual_total != total)
              throw std::runtime_error(std::string(name) + ": incorrect total for size " + std::to_string(size));
            if (size) {
              CUDA_CHECK(cudaMemcpy(actual.data(), output.data(), size * sizeof(uint32_t), cudaMemcpyDeviceToHost));
              for (std::size_t i = 0; i < size; ++i)
                if (actual[i] != expected[i])
                  throw std::runtime_error(std::string(name) + ": incorrect output at index " +
                                           std::to_string(i) + " for size " + std::to_string(size));
            }
          }
          if (csv)
            std::cout << name << ',' << size << ',' << elapsed_ms / repetitions << ',' << repetitions << '\n';
          else
            std::cout << name << ", size " << size << ": " << elapsed_ms / repetitions
                      << " ms average (" << repetitions << " runs)\n";
        };

        if (!large_only) {
          check("dynamic", [&] { return meep::scan::dynamic(device_input, output, size, stream); });
          check("naiveCPU", [&] { return meep::scan::naiveCPU(device_input, output, size, stream); });
          check("naive", [&] { return meep::scan::naive(device_input, output, size, stream); });
          if (size <= 256) {
            check("naiveImproved", [&] { return meep::scan::naiveImproved(device_input, output, size, stream); });
            check("sweep", [&] { return meep::scan::sweep(device_input, output, size, stream); });
            check("sweepPadded", [&] { return meep::scan::sweepPadded(device_input, output, size, stream); });
          }
        }
        check("large naive", [&] { return meep::scan::large(device_input, output, size, stream, meep::scan::Selector::NAIVE); });
        check("large sweep", [&] { return meep::scan::large(device_input, output, size, stream, meep::scan::Selector::SWEEP); });
        check("large padded sweep", [&] { return meep::scan::large(device_input, output, size, stream, meep::scan::Selector::SWEEP_PAD); });
      }

      if (!large_only) {
      // Exercise 32-bit values beyond the range of a byte.
      const std::array<uint32_t, 4> wide_input{300, 0, 1000, 7};
      const std::array<uint32_t, 4> wide_expected{0, 300, 300, 1300};
      DeviceBuffer<uint32_t> wide_device(4), wide_output(4);
      CUDA_CHECK(cudaMemcpy(wide_device.data(), wide_input.data(), sizeof(wide_input), cudaMemcpyHostToDevice));
      for (auto scan : {meep::scan::naiveCPU<uint32_t>, meep::scan::naive<uint32_t>, meep::scan::naiveImproved<uint32_t>, meep::scan::sweep<uint32_t>}) {
        if (scan(wide_device, wide_output, 4, stream) != 1307)
          throw std::runtime_error("incorrect 32-bit scan total");
        std::array<uint32_t, 4> actual{};
        CUDA_CHECK(cudaMemcpy(actual.data(), wide_output.data(), sizeof(actual), cudaMemcpyDeviceToHost));
        if (actual != wide_expected) throw std::runtime_error("incorrect 32-bit scan output");
      }

      }
      if (!csv) std::cout << "All tested integer scans match the CPU oracle.\n";
    }
  } catch (const std::exception &error) {
    std::cerr << "scan_test: " << error.what() << '\n';
    return 1;
  }
}
