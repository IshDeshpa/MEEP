#include "extra/check.hpp"

#ifdef MEEP_ENABLE_GL_INTEROP
#include "renderGL/sort_transparent.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv){
  bool csv = false;
  unsigned repetitions = 20;
  unsigned max_size = 1u << 16;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--csv") csv = true;
    else if ((arg == "--runs" || arg == "--max-size") && i + 1 < argc) {
      unsigned &value = arg == "--runs" ? repetitions : max_size;
      std::string text(argv[++i]);
      auto result = std::from_chars(text.data(), text.data() + text.size(), value);
      if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0) {
        std::cerr << arg << " requires a positive integer\n";
        return 1;
      }
    } else {
      std::cerr << "Usage: sort_test [--csv] [--runs N] [--max-size N]\n";
      return 1;
    }
  }
  try {
    if (csv) std::cout << "variant,size,average_ms,runs\n";
    cudaStream_t stream = nullptr;
    // Check the generic interface with values unrelated to CellInstance.
    for (auto selector : {meep::sort::Selector::CPU, meep::sort::Selector::GPU}) {
      const float input_keys[] = {-2.0f, 3.0f, 3.0f, 0.0f};
      const int input_values[] = {10, 20, 30, 40};
      const float expected_keys[] = {3.0f, 3.0f, 0.0f, -2.0f};
      const int expected_values[] = {20, 30, 40, 10};
      float actual_keys[4];
      int actual_values[4];
      DeviceBuffer<float> keys(4);
      DeviceBuffer<int> values(4);
      CUDA_CHECK(cudaMemcpy(keys.data(), input_keys, sizeof(input_keys), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(values.data(), input_values, sizeof(input_values), cudaMemcpyHostToDevice));
      meep::sort::sort(keys, values, stream, selector);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(actual_keys, keys.data(), sizeof(actual_keys), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(actual_values, values.data(), sizeof(actual_values), cudaMemcpyDeviceToHost));
      if (!std::equal(std::begin(actual_keys), std::end(actual_keys), std::begin(expected_keys)) ||
          !std::equal(std::begin(actual_values), std::end(actual_values), std::begin(expected_values)))
        throw std::runtime_error("generic sort returned incorrect keys or values");
    }
    std::mt19937 random(0xDEADBEEF);
    std::uniform_int_distribution<int> depth(-1024, 1024);
    std::vector<CellInstance> input(max_size);
    for (unsigned i = 0; i < max_size; ++i) {
      input[i].coord = Coord(static_cast<int>(i), 0, depth(random));
      input[i].color = {1, 2, 3, 4};
      input[i].facemask = 0x3f;
    }
    const glm::mat4 view(1.0f);
    for (std::size_t size = 4; size <= max_size; size *= 2) {
      std::vector<CellInstance> expected(input.begin(), input.begin() + size);
      // Identity view gives depth = -z; farthest objects come first.
      std::stable_sort(expected.begin(), expected.end(), [](const auto &a, const auto &b) {
        return a.coord.z < b.coord.z;
      });
      DeviceBuffer<CellInstance> device_input(size);
      std::vector<CellInstance> actual(size);
      auto check = [&](const char *name, meep::transparent_sort::Selector selector) {
        double elapsed_ms = 0;
        for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
          CUDA_CHECK(cudaMemcpy(device_input.data(), input.data(), size * sizeof(CellInstance), cudaMemcpyHostToDevice));
          const auto start = std::chrono::steady_clock::now();
          meep::transparent_sort::sort(device_input, view, stream, selector);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const auto finish = std::chrono::steady_clock::now();
          elapsed_ms += std::chrono::duration<double, std::milli>(finish - start).count();
          CUDA_CHECK(cudaMemcpy(actual.data(), device_input.data(), size * sizeof(CellInstance), cudaMemcpyDeviceToHost));
          for (std::size_t i = 0; i < size; ++i)
            if (actual[i].coord != expected[i].coord || actual[i].color.r != expected[i].color.r ||
                actual[i].color.g != expected[i].color.g || actual[i].color.b != expected[i].color.b ||
                actual[i].color.a != expected[i].color.a || actual[i].facemask != expected[i].facemask)
              throw std::runtime_error(std::string(name) + ": incorrect output at index " +
                                       std::to_string(i) + " for size " + std::to_string(size));
        }
        if (csv)
          std::cout << name << ',' << size << ',' << elapsed_ms / repetitions << ',' << repetitions << '\n';
        else
          std::cout << name << ", size " << size << ": " << elapsed_ms / repetitions
                    << " ms average (" << repetitions << " runs)\n";
      };
      check("CPU", meep::transparent_sort::Selector::CPU);
      check("GPU", meep::transparent_sort::Selector::GPU);
      if (size > max_size / 2) break;
    }
    if (!csv) std::cout << "All tested transparent sorts match the CPU oracle.\n";
  } catch (const std::exception &error) {
    std::cerr << "sort_test: " << error.what() << '\n';
    return 1;
  }
}
#else
#include <iostream>
int main() {
  std::cerr << "sort_test requires RENDERER=GL\n";
  return 1;
}
#endif
