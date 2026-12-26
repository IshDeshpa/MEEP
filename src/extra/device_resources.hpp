#pragma once

#ifdef MEEP_ENABLE_GL_INTEROP
#include <GL/glew.h>
#include <cuda_gl_interop.h>
#endif

#include "check.hpp"
#include <cuda_runtime.h>
#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

template<typename T>
class DeviceBuffer {
  T *ptr = nullptr;
  std::size_t sz;

public:
  DeviceBuffer(std::size_t sz) : sz(sz) {
    CUDA_CHECK(cudaMalloc(&ptr, sz * sizeof(T)));
  }

  // Allocates a new buffer and copies its contents on the device.
  DeviceBuffer(const DeviceBuffer &buf) : sz(buf.sz) {
    CUDA_CHECK(cudaMalloc(&ptr, bytes()));
    CUDA_CHECK(cudaMemcpy(
        ptr, buf.ptr, bytes(), cudaMemcpyDeviceToDevice));
  }

  // Copies into existing storage; the pointer does not change.
  DeviceBuffer &operator=(const DeviceBuffer &buf) {
    if (this == &buf)
      return *this;

    if (sz != buf.sz)
      throw std::logic_error(
          "DeviceBuffer: copy-assign requires equal sizes");

    CUDA_CHECK(cudaMemcpy(
        ptr, buf.ptr, bytes(), cudaMemcpyDeviceToDevice));

    return *this;
  }

  // Moves transfer ownership and leave the source empty.
  DeviceBuffer(DeviceBuffer &&buf) noexcept
      : ptr(std::exchange(buf.ptr, nullptr)),
        sz(std::exchange(buf.sz, 0)) {}

  // Only valid into an empty buffer.
  DeviceBuffer &operator=(DeviceBuffer &&buf) {
    if (this == &buf)
      return *this;

    if (ptr)
      throw std::logic_error(
          "DeviceBuffer: move-assign into a non-empty buffer; "
          "use std::swap");

    ptr = std::exchange(buf.ptr, nullptr);
    sz = std::exchange(buf.sz, 0);
    return *this;
  }

  ~DeviceBuffer() {
    cudaFree(ptr);
  }

  T *data() const {
    return ptr;
  }

  std::size_t size() const {
    return sz;
  }

  std::size_t bytes() const {
    return sz * sizeof(T);
  }

  // Makes room for at least count elements. Does not keep the contents.
  void reserve(std::size_t count, cudaStream_t stream) {
    if (count <= sz) return;
    CUDA_CHECK(cudaStreamSynchronize(stream)); // Earlier work may still use the old memory.
    DeviceBuffer larger(std::bit_ceil(count));
    std::swap(*this, larger);
  }

  // Copies one element from device memory to the host.
  T get(std::size_t index) const {
    if (index >= sz)
      throw std::out_of_range(
          "DeviceBuffer::get: index out of range");

    T value;
    CUDA_CHECK(cudaMemcpy(
        &value, ptr + index, sizeof(T), cudaMemcpyDeviceToHost));
    return value;
  }

  void set(std::size_t index, const T &value) {
    if (index >= sz)
      throw std::out_of_range(
          "DeviceBuffer::set: index out of range");

    CUDA_CHECK(cudaMemcpy(
        ptr + index, &value, sizeof(T), cudaMemcpyHostToDevice));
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
  bool interop;
  std::vector<T> staging;

public:
  DeviceVector(
      std::size_t initial_capacity,
      cudaStream_t stream,
      bool use_interop = true)
      : sz(0),
        cap(roundCapacity(initial_capacity)),
        render_stream(stream),
        interop(use_interop) {
    construct(cap);
  }

  DeviceVector(const DeviceVector &) = delete;
  DeviceVector &operator=(const DeviceVector &) = delete;

  ~DeviceVector() {
    try {
      if (mapped)
        unmap();

      unregister();
      destroy();
    } catch (...) {
      // Destructors must not propagate CUDA errors.
    }
  }

  GLuint buffer() const {
    return gl_vbo;
  }

  std::size_t size() const {
    return sz;
  }

  std::size_t capacity() const {
    return cap;
  }

  // Records elements written through data(); does not initialize them.
  void setSize(std::size_t count) {
    if (count > cap)
      throw std::length_error(
          "DeviceVector::setSize: exceeds capacity");

    sz = count;
  }

  T *data() const {
    if (!mapped)
      throw std::logic_error(
          "DeviceVector::data: buffer is not mapped");

    if (!interop)
      return ptr;

    void *mapped_ptr = nullptr;
    std::size_t mapped_bytes = 0;

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(
        &mapped_ptr, &mapped_bytes, cuda_vbo));

    return static_cast<T *>(mapped_ptr);
  }

  void map() {
    if (mapped)
      throw std::logic_error(
          "DeviceVector::map: already mapped");

    if (interop) {
      CUDA_CHECK(cudaGraphicsMapResources(
          1, &cuda_vbo, render_stream));
    }

    mapped = true;
  }

  void unmap() {
    if (!mapped)
      throw std::logic_error(
          "DeviceVector::unmap: buffer is not mapped");

    if (interop) {
      CUDA_CHECK(cudaGraphicsUnmapResources(
          1, &cuda_vbo, render_stream));
    } else if (sz) {
      staging.resize(sz);

      CUDA_CHECK(cudaMemcpyAsync(
          staging.data(),
          ptr,
          sz * sizeof(T),
          cudaMemcpyDeviceToHost,
          render_stream));

      CUDA_CHECK(cudaStreamSynchronize(render_stream));

      glBindBuffer(GL_ARRAY_BUFFER, gl_vbo);
      glBufferSubData(
          GL_ARRAY_BUFFER,
          0,
          static_cast<GLsizeiptr>(sz * sizeof(T)),
          staging.data());
    }

    mapped = false;
  }

  // Precondition: must be mapped.
  void push(const T &value) {
    if (!mapped)
      throw std::logic_error(
          "DeviceVector::push: buffer is not mapped");

    if (sz >= cap) {
      if (sz == std::numeric_limits<std::size_t>::max())
        throw std::length_error(
            "DeviceVector::push: size overflow");

      grow(sz + 1);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        data() + sz,
        &value,
        sizeof(T),
        cudaMemcpyHostToDevice,
        render_stream));

    CUDA_CHECK(cudaStreamSynchronize(render_stream));
    ++sz;
  }

  // Precondition: must be mapped.
  T pop() {
    if (!mapped)
      throw std::logic_error(
          "DeviceVector::pop: buffer is not mapped");

    if (sz == 0)
      throw std::out_of_range(
          "DeviceVector::pop: buffer is empty");

    T value;

    CUDA_CHECK(cudaMemcpyAsync(
        &value,
        data() + sz - 1,
        sizeof(T),
        cudaMemcpyDeviceToHost,
        render_stream));

    CUDA_CHECK(cudaStreamSynchronize(render_stream));
    --sz;

    return value;
  }

  // Precondition: must be mapped.
  void grow(std::size_t required_size) {
    if (!mapped)
      throw std::logic_error(
          "DeviceVector::grow: buffer is not mapped");

    if (required_size <= cap)
      return;

    const std::size_t new_cap = roundCapacity(required_size);
    std::vector<T> saved(sz);

    if (sz != 0) {
      CUDA_CHECK(cudaMemcpyAsync(
          saved.data(),
          data(),
          sz * sizeof(T),
          cudaMemcpyDeviceToHost,
          render_stream));

      CUDA_CHECK(cudaStreamSynchronize(render_stream));
    }

    unmap();
    unregister();

    if (ptr) {
      CUDA_CHECK(cudaFree(ptr));
      ptr = nullptr;
    }

    construct(new_cap);
    map();

    if (sz != 0) {
      CUDA_CHECK(cudaMemcpyAsync(
          data(),
          saved.data(),
          sz * sizeof(T),
          cudaMemcpyHostToDevice,
          render_stream));

      CUDA_CHECK(cudaStreamSynchronize(render_stream));
    }

    cap = new_cap;
  }

private:
  static std::size_t roundCapacity(std::size_t requested) {
    const std::size_t max_cap =
        static_cast<std::size_t>(
            std::numeric_limits<GLsizeiptr>::max()) / sizeof(T);

    std::size_t result = 1;

    if (result > max_cap)
      throw std::length_error(
          "DeviceVector: capacity overflow");

    while (result < requested) {
      if (result > max_cap / 2)
        throw std::length_error(
            "DeviceVector: capacity overflow");

      result *= 2;
    }

    return result;
  }

  void construct(std::size_t capacity) {
    if (!gl_vbo)
      glGenBuffers(1, &gl_vbo);

    glBindBuffer(GL_ARRAY_BUFFER, gl_vbo);

    // roundCapacity() guarantees this byte count fits GLsizeiptr.
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(capacity * sizeof(T)),
        nullptr,
        GL_DYNAMIC_DRAW);

    if (interop) {
      CUDA_CHECK(cudaGraphicsGLRegisterBuffer(
          &cuda_vbo,
          gl_vbo,
          cudaGraphicsRegisterFlagsNone));
    } else {
      CUDA_CHECK(cudaMalloc(&ptr, capacity * sizeof(T)));
    }
  }

  void unregister() {
    if (cuda_vbo) {
      CUDA_CHECK(cudaGraphicsUnregisterResource(cuda_vbo));
      cuda_vbo = nullptr;
    }
  }

  void destroy() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }

    if (gl_vbo) {
      glDeleteBuffers(1, &gl_vbo);
      gl_vbo = 0;
    }
  }
};

#endif