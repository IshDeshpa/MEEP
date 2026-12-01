#include "renderGL/scan.hpp"
#include "extra/check.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

__global__ void scanByteNaiveInit(uint8_t *in, uint32_t *out, unsigned sz);
__global__ void scanByteNaiveStep(uint32_t *in, uint32_t *out, uint8_t d, unsigned sz);

__global__ void scanByteSmall(uint8_t *in, uint32_t *out, unsigned sz);

__global__ void scanByteSweep(uint8_t *in, uint32_t *out, unsigned sz);

// Scan byte array (prefix-sum) and return total of input array as well
unsigned meep::scan::naive(DeviceBuffer<uint8_t> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;
  constexpr unsigned threads_per_block = 256;
  if (sz > std::numeric_limits<unsigned>::max() - (threads_per_block - 1))
    throw std::length_error("scan size exceeds unsigned kernel indexing capacity");
  const unsigned kernel_size = static_cast<unsigned>(sz);
  const std::size_t blocks = sz / threads_per_block + (sz % threads_per_block != 0);

  DeviceBuffer<uint32_t> b1(sz);
  DeviceBuffer<uint32_t> b2(sz);
  scanByteNaiveInit<<<blocks, threads_per_block, 0, render_stream>>>(gpu_in.data(), b1.data(), kernel_size);

  for(uint8_t d=0; d<ceil(log2(sz)); d++){
    scanByteNaiveStep<<<blocks, threads_per_block, 0, render_stream>>>(b1.data(), b2.data(), d, kernel_size);
    std::swap(b1, b2); // uses move constructor to swap the two
  }

  // The scan runs on render_stream; finish it before synchronous copies on
  // the default stream read the result.
  CUDA_CHECK(cudaStreamSynchronize(render_stream));
  gpu_out = b1;

  unsigned total = b1.get(sz-1) + (gpu_in.get(sz-1) != 0); // same 0/1 rule as the init kernel

  // b1 and b2 will be cudaFreed automatically (RAII)
  return total;
}

__global__ void scanByteNaiveInit(uint8_t *in, uint32_t *b1, unsigned sz){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= sz) return;

  b1[ind] = ind==0?0:(in[ind-1] != 0); // any nonzero input counts as 1
}

__global__ void scanByteNaiveStep(uint32_t *in, uint32_t *out, uint8_t d, unsigned sz){
  unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
  if(ind >= sz) return;

  // we only compute the indices past 2^d, where d is the current step of the algo
  unsigned ofs = 1u << d;
  out[ind] = in[ind] + ((ind >= ofs) ? in[ind - ofs] : 0);
}

// A version of scan byte that will run entirely on the GPU, but only work for smaller arrays (since it runs everything in a single block)
unsigned meep::scan::small(DeviceBuffer<uint8_t> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;
  constexpr unsigned max_threads_per_block = 256;
  if (sz > max_threads_per_block)
    throw std::length_error("small scan supports at most 256 elements");

  scanByteSmall<<<1, sz, 2 * sz * sizeof(uint32_t), render_stream>>>(
      gpu_in.data(),
      gpu_out.data(),
      sz
  );
  KERNEL_CHECK_STREAM(render_stream);

  unsigned total = gpu_out.get(sz-1) + (gpu_in.get(sz-1) != 0);
  return total;
}

__global__ void scanByteSmall(uint8_t *in, uint32_t *out, unsigned sz){
  unsigned ind = threadIdx.x;
  extern __shared__ uint32_t temp[]; // allocated by launch params

  // double buffering logic
  int pin = 0, pout = 1;

  // init shared
  temp[pout * sz + ind] = ind==0?0:(in[ind-1] != 0);
  __syncthreads();

  for(unsigned ofs=1; ofs < sz; ofs *= 2){
    pout = 1 - pout;
    pin = 1 - pin;

    temp[pout * sz + ind] = temp[pin * sz + ind] +
                            ((ind >= ofs) ? temp[pin * sz + ind - ofs] : 0);

    __syncthreads();
  }

  out[ind] = temp[pout * sz + ind];
}

unsigned meep::scan::sweep(DeviceBuffer<uint8_t> &gpu_in, DeviceBuffer<uint32_t> &gpu_out, std::size_t sz, cudaStream_t render_stream){
  if(sz == 0) return 0;
  constexpr unsigned max_threads_per_block = 256;
  if (sz > max_threads_per_block)
    throw std::length_error("small scan supports at most 256 elements");

  unsigned padded_sz = std::bit_ceil(sz);
  scanByteSweep<<<1, padded_sz, padded_sz * sizeof(uint32_t), render_stream>>>(
      gpu_in.data(),
      gpu_out.data(),
      sz
  );
  KERNEL_CHECK_STREAM(render_stream);

  unsigned total = gpu_out.get(sz-1) + (gpu_in.get(sz-1) != 0);
  return total;
}

__global__ void scanByteSweep(uint8_t *in, uint32_t *out, unsigned sz){
  unsigned ind = threadIdx.x;
  unsigned padded_sz = blockDim.x;

  extern __shared__ uint32_t temp[]; // allocated by launch params

  // init shared
  temp[ind] = (ind < sz) ? (in[ind] != 0) : 0;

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
  if(ind == 0){ // have only one thread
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

  if(ind < sz){
    out[ind] = temp[ind];
  }
}


