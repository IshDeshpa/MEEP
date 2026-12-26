# The WebGPU backend, built on its own: it needs neither CUDA nor OpenGL.
#   cmake -S src/webgpu -B src/build/webgpu
#   cmake --build src/build/webgpu --config Release
cmake_minimum_required(VERSION 3.22)
project(MEEP_WEBGPU LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
get_filename_component(SRC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# Prebuilt wgpu-native, pinned by hash.
set(WGPU_VERSION v29.0.1.1)
set(HASH_windows-x86_64-msvc 7e67d7445c42aeb85e30f88930fd8d7d83ee769e3390aeb1ada75ebf3cf78132)
set(HASH_windows-aarch64-msvc 4a876421a8c1e5fe72f849b3722214280fe485cb1c56f77f8b0c82414be5b29f)
set(HASH_linux-x86_64 95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a)
set(HASH_linux-aarch64 015fcdf1dbae82e614a783cc38017e5399ae0927a889fe9b69c9b664bc61b47a)
set(HASH_macos-x86_64 8e2f7378548ddd0e2cf21e7d864dda46e953f0af724855a33778b85ead206d41)
set(HASH_macos-aarch64 a5797a37b1adf720bcd5dcffb291edbbd5b7b14be0a3874c28e6393a655a7a3e)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" ARCH)
if(ARCH MATCHES "^(arm64|aarch64)$")
  set(ARCH aarch64)
else()
  set(ARCH x86_64)
endif()
if(WIN32)
  set(PLATFORM windows-${ARCH}-msvc)
elseif(APPLE)
  set(PLATFORM macos-${ARCH})
else()
  set(PLATFORM linux-${ARCH})
endif()

include(FetchContent)
FetchContent_Declare(wgpu
  URL "https://github.com/gfx-rs/wgpu-native/releases/download/${WGPU_VERSION}/wgpu-${PLATFORM}-release.zip"
  URL_HASH SHA256=${HASH_${PLATFORM}})
FetchContent_MakeAvailable(wgpu)

add_library(wgpu_native SHARED IMPORTED)
target_include_directories(wgpu_native INTERFACE "${wgpu_SOURCE_DIR}/include")
if(WIN32)
  set_target_properties(wgpu_native PROPERTIES
    IMPORTED_LOCATION "${wgpu_SOURCE_DIR}/lib/wgpu_native.dll"
    IMPORTED_IMPLIB "${wgpu_SOURCE_DIR}/lib/wgpu_native.dll.lib")
else()
  set_target_properties(wgpu_native PROPERTIES IMPORTED_LOCATION
    "${wgpu_SOURCE_DIR}/lib/libwgpu_native${CMAKE_SHARED_LIBRARY_SUFFIX}")
endif()

add_library(meep_webgpu STATIC gpu.cpp world.cpp)
target_include_directories(meep_webgpu PUBLIC "${SRC_ROOT}" "${SRC_ROOT}/glm")
target_link_libraries(meep_webgpu PUBLIC wgpu_native)
target_compile_definitions(meep_webgpu PUBLIC
  MEEP_FEATURE_AGE=1 MEEP_FEATURE_PROBABILITY=1 "MEEP_SRC_DIR=\"${SRC_ROOT}\"")
if(MSVC)
  target_compile_options(meep_webgpu PUBLIC /W4)
else()
  target_compile_options(meep_webgpu PUBLIC -Wall -Wextra)
endif()

add_executable(tick_bench tick_bench.cpp)
target_link_libraries(tick_bench PRIVATE meep_webgpu)
if(WIN32)
  add_custom_command(TARGET tick_bench POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "$<TARGET_FILE:wgpu_native>" "$<TARGET_FILE_DIR:tick_bench>")
endif()
