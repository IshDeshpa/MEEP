#pragma once

namespace meep {
  // Host-side check only: this does not wait for asynchronous GPU work.
  void cudaCheck(int status, const char* call, const char* file, int line);
}

// Evaluate call once and retain the caller's source location.
#define CUDA_CHECK(call) ::meep::cudaCheck((call), #call, __FILE__, __LINE__)

#define KERNEL_CHECK()                                            \
    do {                                                          \
        CUDA_CHECK(cudaGetLastError());                           \
        CUDA_CHECK(cudaDeviceSynchronize());                      \
    } while (0)

#define KERNEL_CHECK_STREAM(stream)                               \
    do {                                                          \
        CUDA_CHECK(cudaGetLastError());                           \
        CUDA_CHECK(cudaStreamSynchronize(stream));                \
    } while (0)
