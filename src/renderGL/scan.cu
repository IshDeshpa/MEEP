#include "extra/device_resources.hpp"
#include "renderGL/scan.hpp"
#include "extra/check.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

template <typename T>
__global__ void scanNaiveInit(T *in, uint32_t *b1, unsigned sz);
__global__ void scanNaiveStep(uint32_t *in, uint32_t *out, uint8_t d, unsigned sz);

template <typename T>
__global__ void scanNaiveImproved(T *in, uint32_t *out, unsigned sz, uint32_t *aux);


template <typename T>
__global__ void scanSweep(T *in, uint32_t *out, unsigned sz, uint32_t *aux);


// Copy the input to the CPU, compute the exclusive scan, and copy it back.
template <meep::scan::ScanInput T>
unsigned meep::scan::naiveCPU(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if (sz == 0) return 0;
  if (sz > gpu_in.size() || sz > gpu_out.size())
    throw std::length_error("scan size exceeds buffer size");
  std::vector<T> input(sz);
  std::vector<uint32_t> output(sz);
  CUDA_CHECK(cudaMemcpyAsync(input.data(), gpu_in.data(), sz * sizeof(T), cudaMemcpyDeviceToHost, render_stream));
  CUDA_CHECK(cudaStreamSynchronize(render_stream));
  uint32_t total = 0;
  for (std::size_t i = 0; i < sz; ++i) {
    output[i] = total;
    total += input[i];
  }
  CUDA_CHECK(cudaMemcpyAsync(gpu_out.data(), output.data(), sz * sizeof(uint32_t), cudaMemcpyHostToDevice, render_stream));
  CUDA_CHECK(cudaStreamSynchronize(render_stream));
  return total;
}

// Scan byte array (prefix-sum) and return total of input array as well
template <meep::scan::ScanInput T>
unsigned meep::scan::naive(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;
  constexpr unsigned threads_per_block = 256;
  if (sz > std::numeric_limits<unsigned>::max() - (threads_per_block - 1))
    throw std::length_error("scan size exceeds unsigned kernel indexing capacity");
  const unsigned kernel_size = static_cast<unsigned>(sz);
  const std::size_t blocks = sz / threads_per_block + (sz % threads_per_block != 0);

  DeviceBuffer<uint32_t> b1(sz);
  DeviceBuffer<uint32_t> b2(sz);
  scanNaiveInit<<<blocks, threads_per_block, threads_per_block * sizeof(uint32_t), render_stream>>>(gpu_in.data(), b1.data(), kernel_size);

  for(uint8_t d=0; d<ceil(log2(sz)); d++){
    scanNaiveStep<<<blocks, threads_per_block, threads_per_block * sizeof(uint32_t), render_stream>>>(b1.data(), b2.data(), d, kernel_size);
    std::swap(b1, b2); // uses move constructor to swap the two
  }

  // The scan runs on render_stream; finish it before synchronous copies on
  // the default stream read the result.
  CUDA_CHECK(cudaStreamSynchronize(render_stream));
  gpu_out = b1;

  unsigned total = b1.get(sz-1) + gpu_in.get(sz-1);

  // b1 and b2 will be cudaFreed automatically (RAII)
  return total;
}

template <typename T>
__global__ void scanNaiveInit(T *in, uint32_t *b1, unsigned sz){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= sz) return;

  b1[ind] = ind==0?0:in[ind-1];
}

__global__ void scanNaiveStep(uint32_t *in, uint32_t *out, uint8_t d, unsigned sz){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= sz) return;

  // we only compute the indices past 2^d, where d is the current step of the algo
  unsigned ofs = 1u << d;
  out[ind] = in[ind] + ((ind >= ofs) ? in[ind - ofs] : 0);
}

// A version of scan byte that will run entirely on the GPU, but only work for smaller arrays (since it runs everything in a single block)
template <meep::scan::ScanInput T>
unsigned meep::scan::naiveImproved(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;
  constexpr unsigned max_threads_per_block = 256;
  if (sz > max_threads_per_block)
    throw std::length_error("naiveImproved scan supports at most 256 elements");

  scanNaiveImproved<<<1, sz, 2 * sz * sizeof(uint32_t), render_stream>>>(
      gpu_in.data(),
      gpu_out.data(),
      sz,
      nullptr
  );
  KERNEL_CHECK_STREAM(render_stream);

  unsigned total = gpu_out.get(sz-1) + gpu_in.get(sz-1);
  return total;
}

template <typename T>
__global__ void scanNaiveImproved(T *in, uint32_t *out, unsigned sz, uint32_t *aux){
  unsigned ind = threadIdx.x;
  unsigned ofs = blockIdx.x * blockDim.x;
  unsigned local_sz = blockDim.x;

  extern __shared__ uint32_t temp[]; // allocated by launch params

  // double buffering logic
  int pin = 0, pout = 1;

  // init shared
  temp[pout * local_sz + ind] = (ind > 0 && ofs + ind - 1 < sz) ? in[ofs + ind - 1] : 0;
  __syncthreads();

  for(unsigned ofs=1; ofs < local_sz; ofs *= 2){
    pout = 1 - pout;
    pin = 1 - pin;

    temp[pout * local_sz + ind] = temp[pin * local_sz + ind] +
                            ((ind >= ofs) ? temp[pin * local_sz + ind - ofs] : 0);

    __syncthreads();
  }

  if (ofs + ind < sz) out[ofs + ind] = temp[pout * local_sz + ind];
  if (aux != nullptr && ind == local_sz - 1)
    aux[blockIdx.x] = temp[pout * local_sz + ind] + ((ofs + ind < sz) ? in[ofs + ind] : 0);
}

template <meep::scan::ScanInput T>
unsigned meep::scan::sweep(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;

  constexpr unsigned max_threads_per_block = 256;
  if (sz > max_threads_per_block)
    throw std::length_error("small scan supports at most 256 elements");

  unsigned padded_sz = std::bit_ceil(sz);
  scanSweep<<<1, padded_sz, padded_sz * sizeof(uint32_t), render_stream>>>(
      gpu_in.data(),
      gpu_out.data(),
      sz,
      nullptr
  );
  KERNEL_CHECK_STREAM(render_stream);

  unsigned total = gpu_out.get(sz-1) + gpu_in.get(sz-1);
  return total;
}

template <typename T>
__global__ void scanSweep(T *in, uint32_t *out, unsigned sz, uint32_t *aux){
  unsigned ind = threadIdx.x;
  unsigned ofs = blockIdx.x; // block offset for partitioned scans
  unsigned padded_sz = blockDim.x;

  extern __shared__ uint32_t temp[]; // allocated by launch params

  // init shared
  temp[ind] = (ofs * blockDim.x + ind < sz) ? in[ofs * blockDim.x + ind] : 0;

  __syncthreads();

  // upsweep
  for(unsigned stride=1; stride < padded_sz; stride *= 2){
    unsigned right = ((ind + 1) // get 1-index
                      * (2 * stride) // move to start of next group
                      - 1); // get last element of group

    if(right < padded_sz){
      temp[right] += temp[right - stride];
    }

    __syncthreads();
  }

  // downsweep
  if(ind == 0){ // have only one thread do this
    if(aux != nullptr){
      // we have an aux array! this means we need to store the total in aux before moving on
      aux[blockIdx.x] = temp[padded_sz - 1];
    }

    temp[padded_sz - 1] = 0; // set end to 0
  }
  __syncthreads();

  for(unsigned stride=padded_sz/2; stride > 0; stride /= 2){
    unsigned right = ((ind + 1) * (2 * stride) - 1);
    
    if(right < padded_sz){
      unsigned left = right - stride;
      unsigned left_sum = temp[left]; // save curr value
      temp[left] = temp[right]; // overwrite
      temp[right] += left_sum; // add
    }

    __syncthreads();
  }

  if(ofs * blockDim.x + ind < sz){
    out[ofs * blockDim.x + ind] = temp[ind];
  }
}

#define NUM_BANKS (32)

__host__ __device__ constexpr unsigned indToPadded(unsigned i){
  return i + (i/NUM_BANKS);
}

template <typename T>
__global__ void scanSweepPadded(T *in, uint32_t *out, unsigned sz, uint32_t *aux){
  unsigned raw_ind = threadIdx.x;
  unsigned ofs = blockIdx.x; // block offset for partitioned scans
  unsigned padded_sz = blockDim.x;

  extern __shared__ uint32_t temp[]; // allocated by launch params

  // init shared
  temp[indToPadded(raw_ind)] = (ofs * blockDim.x + raw_ind < sz) ? in[ofs * blockDim.x + raw_ind] : 0;

  __syncthreads();

  // upsweep
  for(unsigned stride=1; stride < padded_sz; stride *= 2){
    unsigned right = ((raw_ind + 1) // get 1-index
                      * (2 * stride) // move to start of next group
                      - 1); // get last element of group

    if(right < padded_sz){
      temp[indToPadded(right)] += temp[indToPadded(right - stride)];
    }

    __syncthreads();
  }

  // downsweep
  if(raw_ind == 0){ // have only one thread do this
    if(aux != nullptr){
      // we have an aux array! this means we need to store the total in aux before moving on
      aux[blockIdx.x] = temp[indToPadded(padded_sz - 1)];
    }

    temp[indToPadded(padded_sz - 1)] = 0; // set end to 0
  }
  __syncthreads();

  for(unsigned stride=padded_sz/2; stride > 0; stride /= 2){
    unsigned right = (raw_ind + 1) * (2 * stride) - 1;
    
    if(right < padded_sz){
      unsigned left = right - stride;
      unsigned left_sum = temp[indToPadded(left)]; // save curr value
      temp[indToPadded(left)] = temp[indToPadded(right)]; // overwrite
      temp[indToPadded(right)] += left_sum; // add
    }

    __syncthreads();
  }

  if(ofs * blockDim.x + raw_ind < sz){
    out[ofs * blockDim.x + raw_ind] = temp[indToPadded(raw_ind)];
  }
}

template <meep::scan::ScanInput T>
unsigned meep::scan::sweepPadded(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
               std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;

  constexpr unsigned max_threads_per_block = 256;
  if (sz > max_threads_per_block)
    throw std::length_error("small scan supports at most 256 elements");

  unsigned padded_sz = std::bit_ceil(sz);
  scanSweepPadded<<<1, padded_sz, (indToPadded(padded_sz - 1) + 1) * sizeof(uint32_t), render_stream>>>(
      gpu_in.data(),
      gpu_out.data(),
      sz,
      nullptr
  );
  KERNEL_CHECK_STREAM(render_stream);

  unsigned total = gpu_out.get(sz-1) + gpu_in.get(sz-1);
  return total;
}

// Instantiate the supported input types for callers in other translation units.
template unsigned meep::scan::naiveCPU<uint8_t>(DeviceBuffer<uint8_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naiveCPU<uint16_t>(DeviceBuffer<uint16_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naiveCPU<uint32_t>(DeviceBuffer<uint32_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naive<uint8_t>(DeviceBuffer<uint8_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naive<uint16_t>(DeviceBuffer<uint16_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naive<uint32_t>(DeviceBuffer<uint32_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naiveImproved<uint8_t>(DeviceBuffer<uint8_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naiveImproved<uint16_t>(DeviceBuffer<uint16_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::naiveImproved<uint32_t>(DeviceBuffer<uint32_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::sweep<uint8_t>(DeviceBuffer<uint8_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::sweep<uint16_t>(DeviceBuffer<uint16_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::sweep<uint32_t>(DeviceBuffer<uint32_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::sweepPadded<uint8_t>(DeviceBuffer<uint8_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::sweepPadded<uint16_t>(DeviceBuffer<uint16_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);
template unsigned meep::scan::sweepPadded<uint32_t>(DeviceBuffer<uint32_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t);

template <unsigned AddsPerThread>
__global__ void blockSumsPlusScannedBlocks(
  const uint32_t *aux,
  uint32_t *out,
  unsigned out_sz
){
  static_assert(AddsPerThread > 0);
  const unsigned block_start = blockIdx.x * blockDim.x * AddsPerThread;
  const uint32_t increment = aux[blockIdx.x];
  for (unsigned i = 0; i < AddsPerThread; ++i) {
    const unsigned ind = block_start + threadIdx.x + i * blockDim.x;
    if (ind < out_sz) out[ind] += increment;
  }
}

// partition the array, using a version of the small single block kernels
// Recursively scan block totals when they do not fit in one scan block.
template <meep::scan::ScanInput T>
static void largeAsync(
    DeviceBuffer<T> &gpu_in, 
    DeviceBuffer<uint32_t> &gpu_out, 
    std::size_t sz, 
    cudaStream_t render_stream,
    meep::scan::Selector selector,
    std::vector<std::unique_ptr<DeviceBuffer<uint32_t>>> &buffers
){
  if(sz == 0) return;

  unsigned threads_per_block = 256;
  const std::size_t padded_sz = (sz / threads_per_block + (sz % threads_per_block != 0)) * threads_per_block;
  const std::size_t blocks = padded_sz / threads_per_block;
  buffers.push_back(std::make_unique<DeviceBuffer<uint32_t>>(blocks));
  auto &aux = *buffers.back();
  buffers.push_back(std::make_unique<DeviceBuffer<uint32_t>>(blocks));
  auto &aux_scan = *buffers.back();
 
  switch (selector) {
    case meep::scan::Selector::NAIVE:
      scanNaiveImproved<T><<<blocks, threads_per_block, 2 * threads_per_block * sizeof(uint32_t), render_stream>>>(
        gpu_in.data(),
        gpu_out.data(),
        sz,
        aux.data()
      ); 
      break;
    case meep::scan::Selector::SWEEP:
      scanSweep<T><<<blocks, threads_per_block, threads_per_block * sizeof(uint32_t), render_stream>>>(
        gpu_in.data(),
        gpu_out.data(),
        sz,
        aux.data()
      ); 
      break;
    case meep::scan::Selector::SWEEP_PAD:
      scanSweepPadded<T><<<blocks, threads_per_block, (indToPadded(threads_per_block - 1) + 1) * sizeof(uint32_t), render_stream>>>(
        gpu_in.data(),
        gpu_out.data(),
        sz,
        aux.data()
      ); 
      break;
  }
  CUDA_CHECK(cudaGetLastError());

  // now, aux has the totals of each block
  // run a scan across it
  if (blocks > threads_per_block) {
    // recursive call!
    largeAsync(aux, aux_scan, blocks, render_stream, selector, buffers);
  } else {
    switch (selector) {
      case meep::scan::Selector::NAIVE:
        scanNaiveImproved<uint32_t><<<1, blocks, 2 * blocks * sizeof(uint32_t), render_stream>>>(
          aux.data(),
          aux_scan.data(),
          blocks,
          nullptr
        ); 
        break;
      case meep::scan::Selector::SWEEP:
      {
        unsigned padded_blocks = std::bit_ceil(blocks);
        scanSweep<uint32_t><<<1, padded_blocks, padded_blocks * sizeof(uint32_t), render_stream>>>(
          aux.data(),
          aux_scan.data(),
          blocks,
          nullptr
        ); 
      }
        break;
      case meep::scan::Selector::SWEEP_PAD:
      {
        unsigned padded_blocks = std::bit_ceil(blocks);
        scanSweepPadded<uint32_t><<<1, padded_blocks, (indToPadded(padded_blocks - 1) + 1) * sizeof(uint32_t), render_stream>>>(
          aux.data(),
          aux_scan.data(),
          blocks,
          nullptr
        ); 
      }
        break;
    }
    CUDA_CHECK(cudaGetLastError());
  }

  // now we do a uniform add
  constexpr unsigned adds_per_thread = 2;
  static_assert(256 % adds_per_thread == 0);
  blockSumsPlusScannedBlocks<adds_per_thread><<<blocks, threads_per_block / adds_per_thread, 0, render_stream>>>(
      aux_scan.data(), gpu_out.data(), sz);
  CUDA_CHECK(cudaGetLastError());
}

template <meep::scan::ScanInput T>
unsigned meep::scan::large(DeviceBuffer<T> &gpu_in, DeviceBuffer<uint32_t> &gpu_out,
                           std::size_t sz, cudaStream_t render_stream, Selector selector){
  if (sz == 0) return 0;
  // Keep all intermediate buffers alive until their stream work has finished.
  std::vector<std::unique_ptr<DeviceBuffer<uint32_t>>> buffers;
  largeAsync(gpu_in, gpu_out, sz, render_stream, selector, buffers);
  CUDA_CHECK(cudaStreamSynchronize(render_stream));
  return gpu_out.get(sz - 1) + gpu_in.get(sz - 1);
}

// Instantiate the supported input types for callers in other translation units.
template unsigned meep::scan::large<uint8_t>(DeviceBuffer<uint8_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t, Selector);
template unsigned meep::scan::large<uint16_t>(DeviceBuffer<uint16_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t, Selector);
template unsigned meep::scan::large<uint32_t>(DeviceBuffer<uint32_t>&, DeviceBuffer<uint32_t>&, std::size_t, cudaStream_t, Selector);
