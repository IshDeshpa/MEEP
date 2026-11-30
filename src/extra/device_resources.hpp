#pragma once

#ifdef MEEP_ENABLE_GL_INTEROP
#include <GL/glew.h>
#include <cuda_gl_interop.h>
#endif
#include "check.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

template<typename T>
class DeviceBuffer{
  T *ptr = nullptr;
  std::size_t sz;

public:
  DeviceBuffer(std::size_t sz): sz(sz){
    CUDA_CHECK(cudaMalloc(&ptr, sz * sizeof(T)));
  }

  // Allocates a new buffer and copies the contents on the device.
  DeviceBuffer(const DeviceBuffer &buf): sz(buf.sz){
    CUDA_CHECK(cudaMalloc(&ptr, bytes()));
    CUDA_CHECK(cudaMemcpy(ptr, buf.ptr, bytes(), cudaMemcpyDeviceToDevice));
  }

  // Copies the contents into this buffer's existing storage; the pointer does not change.
  DeviceBuffer &operator=(const DeviceBuffer &buf){
    if(this == &buf) return *this;
    if(sz != buf.sz) throw std::logic_error("DeviceBuffer: copy-assign requires equal sizes");
    CUDA_CHECK(cudaMemcpy(ptr, buf.ptr, bytes(), cudaMemcpyDeviceToDevice));
    return *this;
  }

  // Moves transfer ownership and leave the source empty (nullptr, size 0).
  DeviceBuffer(DeviceBuffer &&buf) noexcept
    : ptr(std::exchange(buf.ptr, nullptr)), sz(std::exchange(buf.sz, 0)) {}

  // Only valid into an empty buffer. Overwriting live memory is a usage error;
  // use std::swap to exchange two buffers.
  DeviceBuffer &operator=(DeviceBuffer &&buf) {
    if (this == &buf) return *this;
    if (ptr) throw std::logic_error("DeviceBuffer: move-assign into a non-empty buffer; use std::swap");
    ptr = std::exchange(buf.ptr, nullptr);
    sz = std::exchange(buf.sz, 0);
    return *this;
  }

  ~DeviceBuffer(){
    cudaFree(ptr);
  }

  // Raw device pointer
  T *data() const { return ptr; }

  std::size_t size() const { return sz; }
  std::size_t bytes() const { return sz * sizeof(T); }

  // Copies the element at index from device memory to the host
  T get(std::size_t index) const {
    if (index >= sz) throw std::out_of_range("DeviceBuffer::get: index out of range");
    T value;
    CUDA_CHECK(cudaMemcpy(&value, ptr + index, sizeof(T), cudaMemcpyDeviceToHost));
    return value;
  }

  // Copies value from the host into the element at index on the device.
  void set(std::size_t index, const T &value){
    if (index >= sz) throw std::out_of_range("DeviceBuffer::set: index out of range");
    CUDA_CHECK(cudaMemcpy(ptr + index, &value, sizeof(T), cudaMemcpyHostToDevice));
  }
};

#ifdef MEEP_ENABLE_GL_INTEROP
template<typename T>
class DeviceVector {
  T *ptr = nullptr;
  std::size_t sz;
  std::size_t cap;

  cudaGraphicsResource *cuda_vbo = nullptr;
  GLuint gl_vbo = 0;
  cudaStream_t render_stream;
  bool mapped = false;

public:
  DeviceVector(
    std::size_t initial_capacity,
    cudaStream_t stream
  ) : sz(0), cap(roundCapacity(initial_capacity)), render_stream(stream){
    construct(this->cap);
  }

  DeviceVector(const DeviceVector &) = delete;
  DeviceVector &operator=(const DeviceVector &) = delete;

  ~DeviceVector(){
    try {
      if (mapped) unmap();
      unregister();
      destroy();
    } catch (...) {
      // Destructors must not propagate CUDA errors.
    }
  }

  GLuint buffer() const { return gl_vbo; }
  std::size_t size() const { return sz; }

  // Record elements written directly through data(); does not initialize them.
  void setSize(std::size_t count){
    if (count > cap) throw std::length_error("DeviceVector::setSize: exceeds capacity");
    sz = count;
  }

  T *data() const {
    if (!mapped) throw std::logic_error("DeviceVector::data: buffer is not mapped");
    void *mapped_ptr = nullptr;
    std::size_t mapped_bytes = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&mapped_ptr, &mapped_bytes, cuda_vbo));
    return static_cast<T *>(mapped_ptr);
  }

  void map(){
    CUDA_CHECK(cudaGraphicsMapResources(1, &this->cuda_vbo, this->render_stream));
    mapped = true;
  }

  void unmap(){
    CUDA_CHECK(cudaGraphicsUnmapResources(1, &this->cuda_vbo, this->render_stream));
    mapped = false;
  }

  // Precondition: must be mapped
  void push(const T &value){
    if (!mapped) throw std::logic_error("DeviceVector::push: buffer is not mapped");
    if (sz >= cap) {
      if (sz == std::numeric_limits<std::size_t>::max())
        throw std::length_error("DeviceVector::push: size overflow");
      grow(sz + 1);
    }

    void *mapped = nullptr;
    std::size_t mapped_bytes = 0;

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&mapped, &mapped_bytes, cuda_vbo));
    if (mapped_bytes / sizeof(T) <= sz) throw std::runtime_error("DeviceVector::push: mapped buffer is too small");

    CUDA_CHECK(cudaMemcpyAsync(static_cast<T *>(mapped) + sz, &value, sizeof(T),
                               cudaMemcpyHostToDevice, render_stream));
    CUDA_CHECK(cudaStreamSynchronize(render_stream));

    ++sz;
  }

  // Precondition: must be mapped
  T pop(){
    if (!mapped) throw std::logic_error("DeviceVector::pop: buffer is not mapped");
    if (sz == 0) throw std::out_of_range("DeviceVector::pop: buffer is empty");

    void *mapped_ptr = nullptr;
    std::size_t mapped_bytes = 0;

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&mapped_ptr, &mapped_bytes, cuda_vbo));
    if (mapped_bytes / sizeof(T) < sz) throw std::runtime_error("DeviceVector::pop: mapped buffer is too small");

    T value;
    CUDA_CHECK(cudaMemcpyAsync(&value, static_cast<T *>(mapped_ptr) + sz - 1, sizeof(T),
                               cudaMemcpyDeviceToHost, render_stream));
    CUDA_CHECK(cudaStreamSynchronize(render_stream));
    --sz;

    return value;
  }

  // Precondition: must be mapped
  void grow(std::size_t required_size){
    if (!mapped) throw std::logic_error("DeviceVector::grow: buffer is not mapped");
    if (required_size <= cap) return;

    // Determine new capacity
    const std::size_t new_cap = roundCapacity(required_size);
    std::vector<T> saved(sz);

    void *mapped_ptr = nullptr;
    std::size_t mapped_bytes = 0;

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&mapped_ptr, &mapped_bytes, cuda_vbo));
    if (mapped_bytes / sizeof(T) < sz)
      throw std::runtime_error("DeviceVector::grow: mapped buffer is too small");

    // Copy data to memory
    if (sz != 0) {
      CUDA_CHECK(cudaMemcpyAsync(saved.data(), mapped_ptr, sz * sizeof(T),
                                 cudaMemcpyDeviceToHost, render_stream));
      CUDA_CHECK(cudaStreamSynchronize(render_stream));
    }

    // Keep the GL buffer object so VAO bindings remain valid.
    unmap();
    unregister();

    // Construct new buffer at new capacity
    construct(new_cap);
    map();

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&mapped_ptr, &mapped_bytes, cuda_vbo));
    if (mapped_bytes / sizeof(T) < sz)
      throw std::runtime_error("DeviceVector::grow: new mapped buffer is too small");

    // Copy data from memory to new, bigger vector
    if (sz != 0) {
      CUDA_CHECK(cudaMemcpyAsync(mapped_ptr, saved.data(), sz * sizeof(T),
                                 cudaMemcpyHostToDevice, render_stream));
      CUDA_CHECK(cudaStreamSynchronize(render_stream));
    }

    // Set new capacity
    cap = new_cap;
  }

private:
  static std::size_t roundCapacity(std::size_t requested){
    const std::size_t max_cap =
        static_cast<std::size_t>(std::numeric_limits<GLsizeiptr>::max()) / sizeof(T);
    std::size_t result = 1;
    if (result > max_cap) throw std::length_error("DeviceVector: capacity overflow");
    while (result < requested) {
      if (result > max_cap / 2) throw std::length_error("DeviceVector: capacity overflow");
      result *= 2;
    }
    return result;
  }

  void construct(std::size_t cap){
    if (!this->gl_vbo) glGenBuffers(1, &this->gl_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, this->gl_vbo);

    glBufferData(
      GL_ARRAY_BUFFER,
      cap * sizeof(T),
      nullptr,
      GL_DYNAMIC_DRAW
    );

    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&this->cuda_vbo, this->gl_vbo, cudaGraphicsRegisterFlagsNone));
  }

  void unregister(){
    if (cuda_vbo) {
      CUDA_CHECK(cudaGraphicsUnregisterResource(cuda_vbo));
      cuda_vbo = nullptr;
    }
  }

  void destroy(){
    if (gl_vbo) {
      glDeleteBuffers(1, &gl_vbo);
      gl_vbo = 0;
    }
  }
};
#endif
