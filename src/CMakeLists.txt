cmake_minimum_required(VERSION 3.22)

# Override when configuring for a different GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_LESS 3.24)
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architecture")
  else()
    # Whatever GPU is in this machine.
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architecture")
  endif()
endif()

project(MEEP LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# CMake 3.22 lacks CUDA 20 flag mappings for some NVCC versions.
# NVCC 12+ supports the flag even when that CMake version does not know it.
if(CMAKE_VERSION VERSION_LESS 3.24)
  unset(CMAKE_CUDA_STANDARD CACHE)
  unset(CMAKE_CUDA_STANDARD)
  unset(CMAKE_CUDA_STANDARD_REQUIRED CACHE)
  unset(CMAKE_CUDA_STANDARD_REQUIRED)
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--std=c++20>")
else()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

set(SRC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

# One comma-separated list controls rendering and simulation features.
set(FEATURES
  "LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN,TILEMAJOR,AGE"
  CACHE STRING "Comma-separated features"
)

option(MEEP_FORCE_HOST_COPY "Disable CUDA/OpenGL sharing" OFF)

set(MEEP_SWAP_INTERVAL 1 CACHE STRING "0: uncapped; 1: vsync")

if(NOT MEEP_SWAP_INTERVAL MATCHES "^[01]$")
  message(FATAL_ERROR "MEEP_SWAP_INTERVAL must be 0 or 1")
endif()

# Dependencies.
find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 3.3 CONFIG REQUIRED)
find_package(GLEW REQUIRED)
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Application sources.
file(GLOB APP_CPP CONFIGURE_DEPENDS
  "${SRC_ROOT}/*.cpp"
)

file(GLOB APP_CUDA CONFIGURE_DEPENDS
  "${SRC_ROOT}/*.cu"
)

# GLFW handles window/input on both Windows and Linux.
foreach(module renderGL state extra tick)
  file(GLOB MODULE_CPP CONFIGURE_DEPENDS
    "${SRC_ROOT}/${module}/*.cpp"
  )

  file(GLOB MODULE_CUDA CONFIGURE_DEPENDS
    "${SRC_ROOT}/${module}/*.cu"
  )

  list(APPEND APP_CPP ${MODULE_CPP})
  list(APPEND APP_CUDA ${MODULE_CUDA})
endforeach()

if(NOT EXISTS "${SRC_ROOT}/imgui/imgui.h")
  message(FATAL_ERROR
    "Missing imgui/imgui.h. Initialize the ImGui submodule."
  )
endif()

file(GLOB IMGUI_CPP CONFIGURE_DEPENDS
  "${SRC_ROOT}/imgui/*.cpp"
)

list(REMOVE_ITEM APP_CPP "${SRC_ROOT}/main.cpp")
add_library(meep_core STATIC
  ${APP_CPP}
  ${APP_CUDA}
  ${IMGUI_CPP}
  "${SRC_ROOT}/imgui/backends/imgui_impl_opengl3.cpp"
)
set_target_properties(meep_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_RESOLVE_DEVICE_SYMBOLS ON
  VS_DEBUGGER_WORKING_DIRECTORY "${SRC_ROOT}"
)

target_include_directories(meep_core PUBLIC
  "${SRC_ROOT}"
  "${SRC_ROOT}/glm"
  "${SRC_ROOT}/imgui"
  "${SRC_ROOT}/imgui/backends"
)

target_link_libraries(meep_core PUBLIC
  CUDA::cudart
  OpenGL::GL
  glfw
  GLEW::GLEW
  Threads::Threads
)

target_compile_definitions(meep_core PUBLIC
  GLM_ENABLE_EXPERIMENTAL
  GLM_FORCE_PURE
  MEEP_ENABLE_GL_INTEROP
  GLFW_INCLUDE_NONE
  "MEEP_SRC_DIR=\"${SRC_ROOT}\""
  MEEP_FORCE_GLX=0
  "MEEP_FORCE_HOST_COPY=$<BOOL:${MEEP_FORCE_HOST_COPY}>"
  "MEEP_SWAP_INTERVAL=${MEEP_SWAP_INTERVAL}"
  "$<$<CONFIG:Debug>:MEEP_DEBUG=1>"
)

if(WIN32)
  target_compile_definitions(meep_core PUBLIC
    NOMINMAX
    WIN32_LEAN_AND_MEAN
  )
endif()

# Normalize aliases such as age,sym,prob.
string(REPLACE "," ";" FEATURE_LIST "${FEATURES}")

set(NORMALIZED_FEATURES)

foreach(feature IN LISTS FEATURE_LIST)
  string(STRIP "${feature}" feature)
  string(TOUPPER "${feature}" feature)

  if(feature STREQUAL "SYM")
    set(feature SYMMETRY)
  elseif(feature STREQUAL "PROB")
    set(feature PROBABILITY)
  endif()

  if(NOT feature STREQUAL "")
    if(NOT feature MATCHES "^[A-Z][A-Z0-9_]*$")
      message(FATAL_ERROR "Invalid feature: ${feature}")
    endif()

    list(APPEND NORMALIZED_FEATURES "${feature}")
  endif()
endforeach()

list(REMOVE_DUPLICATES NORMALIZED_FEATURES)

# Compiler definitions and shader definitions.
set(SHADER_DEFINES "")

foreach(feature IN LISTS NORMALIZED_FEATURES)
  target_compile_definitions(meep_core PUBLIC
    "MEEP_FEATURE_${feature}=1"
  )

  # Simulation features do not need shader definitions.
  if(NOT feature MATCHES "^(AGE|PROBABILITY|SYMMETRY)$")
    string(APPEND SHADER_DEFINES
      "#define MEEP_FEATURE_${feature} 1\\n"
    )
  endif()
endforeach()

set(SHADER_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/meep_shader_defines.hpp"
)

file(CONFIGURE
  OUTPUT "${SHADER_HEADER}"
  CONTENT
    "#pragma once\n#define MEEP_SHADER_DEFINES \"@SHADER_DEFINES@\"\n"
  @ONLY
)

# CUDA options shared across Windows and Linux.
target_compile_options(meep_core PUBLIC
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${SHADER_HEADER}>"
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-lineinfo>"
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>"
)

if(MSVC)
  # Preserve the Windows compiler fixes.
  target_compile_options(meep_core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
    "$<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>"
    "$<$<COMPILE_LANGUAGE:CXX>:/FI${SHADER_HEADER}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
  )
else()
  # GCC/Clang options, including the generated shader header.
  target_compile_options(meep_core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
    "$<$<COMPILE_LANGUAGE:CXX>:-include>"
    "$<$<COMPILE_LANGUAGE:CXX>:${SHADER_HEADER}>"
  )
endif()

add_executable(meep "${SRC_ROOT}/main.cpp")
target_link_libraries(meep PRIVATE meep_core)
set_target_properties(meep PROPERTIES CUDA_SEPARABLE_COMPILATION ON VS_DEBUGGER_WORKING_DIRECTORY "${SRC_ROOT}")

# Generate a LUT matching this build's simulation features.
set(LUT_AGE 0)
set(LUT_PROB 0)
set(LUT_SYM 0)
set(LUT_FLAGS)

if("AGE" IN_LIST NORMALIZED_FEATURES)
  set(LUT_AGE 1)
  list(APPEND LUT_FLAGS --age)
endif()

if("PROBABILITY" IN_LIST NORMALIZED_FEATURES)
  set(LUT_PROB 1)
  list(APPEND LUT_FLAGS --prob)
endif()

if("SYMMETRY" IN_LIST NORMALIZED_FEATURES)
  set(LUT_SYM 1)
  list(APPEND LUT_FLAGS --sym)
endif()

set(LUT_OUTPUT
  "${CMAKE_CURRENT_BINARY_DIR}/lut_a${LUT_AGE}_p${LUT_PROB}_s${LUT_SYM}.bin"
)

# Explicit target: regenerate whenever this target is requested.
add_custom_target(lut
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND "${Python3_EXECUTABLE}"
          "${SRC_ROOT}/state/lut_gen.py"
          "${LUT_OUTPUT}"
          ${LUT_FLAGS}
  DEPENDS "${SRC_ROOT}/state/lut_gen.py"
  WORKING_DIRECTORY "${SRC_ROOT}"
  VERBATIM
  USES_TERMINAL
)

message(STATUS "MEEP features: ${NORMALIZED_FEATURES}")
message(STATUS "LUT output: ${LUT_OUTPUT}")
# Select a runner at configure time. Arguments use native shell quoting.
set(RUNNER "" CACHE STRING "Runner: valgrind, compute-sanitizer, ncu, nsys, profile, gdb, address, thread")
set(ARGS "" CACHE STRING "Arguments for run and run-<test> targets")
set(SANITIZER "" CACHE STRING "Host sanitizer: address or thread")
set_property(CACHE SANITIZER PROPERTY STRINGS "" address thread)
set_property(CACHE RUNNER PROPERTY STRINGS "" valgrind compute-sanitizer ncu nsys profile gdb address thread)
if(SANITIZER AND NOT SANITIZER MATCHES "^(address|thread)$")
  message(FATAL_ERROR "SANITIZER must be empty, address, or thread")
endif()
if(SANITIZER)
  if(MSVC)
    message(FATAL_ERROR "SANITIZER currently requires a GCC or Clang host compiler")
  endif()
  target_compile_options(meep_core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${SANITIZER}>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsanitize=${SANITIZER},-fno-omit-frame-pointer>"
  )
  target_link_options(meep_core PUBLIC "-fsanitize=${SANITIZER}")
endif()
set(VALGRIND_FLAGS "--tool=memcheck --leak-check=full --track-origins=yes" CACHE STRING "Valgrind options")
set(COMPUTE_SANITIZER_FLAGS "--tool memcheck" CACHE STRING "Compute Sanitizer options")
set(NCU_FLAGS "--export=report --kernel-name=regex:.* --launch-skip=10 --set=basic --section=PmSampling" CACHE STRING "Nsight Compute options")
set(NSYS_FLAGS "profile --trace=cuda" CACHE STRING "Nsight Systems options")
set(PERF_FLAGS "record -e cpu-clock -F 99 --call-graph dwarf -o perf.data --" CACHE STRING "perf options")
set(GDB_FLAGS "--args" CACHE STRING "GDB options")
set(RUN_COMMAND)
if(RUNNER STREQUAL "address" OR RUNNER STREQUAL "thread")
  if(NOT SANITIZER STREQUAL RUNNER)
    message(FATAL_ERROR "RUNNER=${RUNNER} requires SANITIZER=${RUNNER}")
  endif()
  if(RUNNER STREQUAL "thread")
    # ThreadSanitizer aborts on randomized mappings ("unexpected memory mapping");
    # disable ASLR for the run only.
    set(RUN_COMMAND setarch ${CMAKE_HOST_SYSTEM_PROCESSOR} -R)
  endif()
elseif(RUNNER)
  if(RUNNER STREQUAL "valgrind")
    set(RUN_PROGRAM valgrind)
    set(RUN_FLAGS "${VALGRIND_FLAGS}")
  elseif(RUNNER STREQUAL "compute-sanitizer")
    set(RUN_PROGRAM compute-sanitizer)
    set(RUN_FLAGS "${COMPUTE_SANITIZER_FLAGS}")
  elseif(RUNNER STREQUAL "ncu")
    set(RUN_PROGRAM ncu)
    set(RUN_FLAGS "${NCU_FLAGS}")
  elseif(RUNNER STREQUAL "nsys")
    set(RUN_PROGRAM nsys)
    set(RUN_FLAGS "${NSYS_FLAGS}")
  elseif(RUNNER STREQUAL "profile")
    set(RUN_PROGRAM perf)
    set(RUN_FLAGS "${PERF_FLAGS}")
  elseif(RUNNER STREQUAL "gdb")
    set(RUN_PROGRAM gdb)
    set(RUN_FLAGS "${GDB_FLAGS}")
  else()
    message(FATAL_ERROR "Unknown RUNNER: ${RUNNER}")
  endif()
  separate_arguments(RUN_FLAGS NATIVE_COMMAND "${RUN_FLAGS}")
  set(RUN_COMMAND "${RUN_PROGRAM}" ${RUN_FLAGS})
endif()
separate_arguments(RUN_ARGS NATIVE_COMMAND "${ARGS}")

add_custom_target(run
  COMMAND ${RUN_COMMAND} $<TARGET_FILE:meep> --lut "${LUT_OUTPUT}" ${RUN_ARGS}
  DEPENDS meep lut WORKING_DIRECTORY "${SRC_ROOT}" USES_TERMINAL VERBATIM)

include(CTest)
if(BUILD_TESTING)
  # The old render/ tests require the retired backend; world_padding is stale.
  foreach(test scan_test sort_test visible_test placement_test world_blank world_dirty world_age bw_test tick_bench render_bench headless)
    if(EXISTS "${SRC_ROOT}/tests/${test}.cu")
      set(test_source "${SRC_ROOT}/tests/${test}.cu")
    else()
      set(test_source "${SRC_ROOT}/tests/${test}.cpp")
    endif()
    add_executable(${test} EXCLUDE_FROM_ALL "${test_source}")
    if(MSVC AND (test STREQUAL "world_age" OR test STREQUAL "world_dirty"))
      # These use device functions from state.cu. Visual Studio device-links meep_core
      # itself, which hides them (and any second copy of the same sources) from
      # another device link, so build these tests without the library.
      target_sources(${test} PRIVATE "${SRC_ROOT}/state/state.cu"
        "${SRC_ROOT}/state/lut.cu" "${SRC_ROOT}/extra/check.cu")
      target_link_libraries(${test} PRIVATE $<COMPILE_ONLY:meep_core> CUDA::cudart)
    else()
      target_link_libraries(${test} PRIVATE meep_core)
    endif()
    # The offscreen benches use EGL on Linux and a hidden GLFW window on Windows.
    if(NOT WIN32 AND (test STREQUAL "render_bench" OR test STREQUAL "headless"))
      target_link_libraries(${test} PRIVATE OpenGL::EGL)
    endif()
    set_target_properties(${test} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set(test_args ${RUN_ARGS})
    if((test STREQUAL "world_blank" OR test STREQUAL "world_age") AND NOT ARGS)
      set(test_args "${LUT_OUTPUT}")
    endif()
    # Benchmarks run the default world; ARGS come last so they override it.
    if(test STREQUAL "render_bench" OR test STREQUAL "headless" OR test STREQUAL "tick_bench")
      set(test_args --world "${SRC_ROOT}/worlds/elem_spheres.bin" --lut "${LUT_OUTPUT}" ${RUN_ARGS})
    endif()
    add_custom_target(run-${test}
      COMMAND ${RUN_COMMAND} $<TARGET_FILE:${test}> ${test_args}
      DEPENDS ${test} WORKING_DIRECTORY "${SRC_ROOT}" USES_TERMINAL VERBATIM)
    if(test STREQUAL "world_blank" OR test STREQUAL "world_age" OR test STREQUAL "render_bench" OR test STREQUAL "headless" OR test STREQUAL "tick_bench")
      add_dependencies(run-${test} lut)
    endif()
  endforeach()
  # Build registered tests explicitly with the check target; benchmarks are opt-in.
  foreach(test scan_test sort_test visible_test placement_test world_blank world_dirty world_age)
    set(test_args)
    if(test STREQUAL "world_blank" OR test STREQUAL "world_age")
      set(test_args "${LUT_OUTPUT}")
    endif()
    add_test(NAME ${test} COMMAND ${RUN_COMMAND} $<TARGET_FILE:${test}> ${test_args})
    set_tests_properties(${test} PROPERTIES WORKING_DIRECTORY "${SRC_ROOT}")
    if(test STREQUAL "world_dirty" OR test STREQUAL "world_blank" OR test STREQUAL "world_age")
      set_tests_properties(${test} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP:")
    endif()
  endforeach()
  add_custom_target(check
    COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure -C $<CONFIG>
    DEPENDS scan_test sort_test visible_test placement_test world_blank world_dirty world_age lut
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" USES_TERMINAL VERBATIM)
endif()

# Format project sources without passing NVCC's flags to clang-tidy.
find_program(CLANG_FORMAT_EXECUTABLE NAMES clang-format)
file(GLOB FORMAT_FILES CONFIGURE_DEPENDS
  "${SRC_ROOT}/*.cpp" "${SRC_ROOT}/*.hpp"
  "${SRC_ROOT}/renderGL/*.cpp" "${SRC_ROOT}/renderGL/*.hpp" "${SRC_ROOT}/renderGL/*.cu"
  "${SRC_ROOT}/state/*.cpp" "${SRC_ROOT}/state/*.hpp" "${SRC_ROOT}/state/*.cu"
  "${SRC_ROOT}/extra/*.cpp" "${SRC_ROOT}/extra/*.hpp" "${SRC_ROOT}/extra/*.cu"
  "${SRC_ROOT}/tick/*.cpp" "${SRC_ROOT}/tick/*.hpp" "${SRC_ROOT}/tick/*.cu"
  "${SRC_ROOT}/tests/*.cpp" "${SRC_ROOT}/tests/*.cu")
if(CLANG_FORMAT_EXECUTABLE)
  add_custom_target(format
    COMMAND "${CLANG_FORMAT_EXECUTABLE}" -i ${FORMAT_FILES}
    WORKING_DIRECTORY "${SRC_ROOT}" USES_TERMINAL VERBATIM)
endif()
