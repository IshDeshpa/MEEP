cmake_minimum_required(VERSION 3.24)

# Override when configuring for a different GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architecture")
endif()

project(MEEP LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(SRC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

# One comma-separated list controls rendering and simulation features.
set(FEATURES
  "LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN"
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

add_executable(meep
  ${APP_CPP}
  ${APP_CUDA}
  ${IMGUI_CPP}
  "${SRC_ROOT}/imgui/backends/imgui_impl_opengl3.cpp"
)

set_target_properties(meep PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  VS_DEBUGGER_WORKING_DIRECTORY "${SRC_ROOT}"
)

target_include_directories(meep PRIVATE
  "${SRC_ROOT}"
  "${SRC_ROOT}/glm"
  "${SRC_ROOT}/imgui"
  "${SRC_ROOT}/imgui/backends"
)

target_link_libraries(meep PRIVATE
  CUDA::cudart
  OpenGL::GL
  glfw
  GLEW::GLEW
  Threads::Threads
)

target_compile_definitions(meep PRIVATE
  GLM_ENABLE_EXPERIMENTAL
  GLM_FORCE_PURE
  MEEP_ENABLE_GL_INTEROP
  GLFW_INCLUDE_NONE
  "MEEP_SRC_DIR=\"${SRC_ROOT}\""
  MEEP_MOUSE_MODE=0
  MEEP_FORCE_GLX=0
  "MEEP_FORCE_HOST_COPY=$<BOOL:${MEEP_FORCE_HOST_COPY}>"
  "MEEP_SWAP_INTERVAL=${MEEP_SWAP_INTERVAL}"
  "$<$<CONFIG:Debug>:MEEP_DEBUG=1>"
)

if(WIN32)
  target_compile_definitions(meep PRIVATE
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
  target_compile_definitions(meep PRIVATE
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
target_compile_options(meep PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${SHADER_HEADER}>"
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-lineinfo>"
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>"
)

if(MSVC)
  # Preserve the Windows compiler fixes.
  target_compile_options(meep PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
    "$<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>"
    "$<$<COMPILE_LANGUAGE:CXX>:/FI${SHADER_HEADER}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
  )
else()
  # GCC/Clang options, including the generated shader header.
  target_compile_options(meep PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
    "$<$<COMPILE_LANGUAGE:CXX>:-include>"
    "$<$<COMPILE_LANGUAGE:CXX>:${SHADER_HEADER}>"
  )
endif()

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
  "${SRC_ROOT}/build/lut_a${LUT_AGE}_p${LUT_PROB}_s${LUT_SYM}.bin"
)

# Explicit target: regenerate whenever this target is requested.
add_custom_target(lut
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${SRC_ROOT}/build"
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