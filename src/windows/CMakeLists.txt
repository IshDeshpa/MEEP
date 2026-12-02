cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architecture")
endif()

project(MEEPWindows LANGUAGES CXX CUDA)

if(NOT WIN32 OR NOT MSVC)
  message(FATAL_ERROR
    "This build requires native Windows, MSVC, and Windows CUDA.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

get_filename_component(
  SRC_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

set(FEATURES
  "LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN"
  CACHE STRING "Comma-separated features")

option(MEEP_FORCE_HOST_COPY "Disable CUDA/OpenGL sharing" OFF)

set(MEEP_SWAP_INTERVAL 1 CACHE STRING "0: uncapped; 1: vsync")

if(NOT MEEP_SWAP_INTERVAL MATCHES "^[01]$")
  message(FATAL_ERROR "MEEP_SWAP_INTERVAL must be 0 or 1")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 3.3 CONFIG REQUIRED)
find_package(GLEW REQUIRED)

file(GLOB APP_CPP CONFIGURE_DEPENDS
  "${SRC_ROOT}/*.cpp")

file(GLOB APP_CUDA CONFIGURE_DEPENDS
  "${SRC_ROOT}/*.cu")

# GLFW replaces the Linux mouse module on Windows.
foreach(module renderGL state extra tick)
  file(GLOB MODULE_CPP CONFIGURE_DEPENDS
    "${SRC_ROOT}/${module}/*.cpp")

  file(GLOB MODULE_CUDA CONFIGURE_DEPENDS
    "${SRC_ROOT}/${module}/*.cu")

  list(APPEND APP_CPP ${MODULE_CPP})
  list(APPEND APP_CUDA ${MODULE_CUDA})
endforeach()

if(NOT EXISTS "${SRC_ROOT}/imgui/imgui.h")
  message(FATAL_ERROR
    "Missing imgui/imgui.h. Initialize the ImGui submodule.")
endif()

file(GLOB IMGUI_CPP CONFIGURE_DEPENDS
  "${SRC_ROOT}/imgui/*.cpp")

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
)

target_compile_definitions(meep PRIVATE
  GLM_ENABLE_EXPERIMENTAL
  GLM_FORCE_PURE
  MEEP_ENABLE_GL_INTEROP
  GLFW_INCLUDE_NONE
  NOMINMAX
  WIN32_LEAN_AND_MEAN
  "MEEP_SRC_DIR=\"${SRC_ROOT}\""
  MEEP_MOUSE_MODE=0
  MEEP_FORCE_GLX=0
  "MEEP_FORCE_HOST_COPY=$<BOOL:${MEEP_FORCE_HOST_COPY}>"
  "MEEP_SWAP_INTERVAL=${MEEP_SWAP_INTERVAL}"
  "$<$<CONFIG:Debug>:MEEP_DEBUG=1>"
)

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

set(SHADER_DEFINES "")

foreach(feature IN LISTS NORMALIZED_FEATURES)
  target_compile_definitions(meep PRIVATE
    "MEEP_FEATURE_${feature}=1")

  if(NOT feature MATCHES "^(AGE|PROBABILITY|SYMMETRY)$")
    string(APPEND SHADER_DEFINES
      "#define MEEP_FEATURE_${feature} 1\\n")
  endif()
endforeach()

set(SHADER_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/meep_shader_defines.hpp")

file(CONFIGURE
  OUTPUT "${SHADER_HEADER}"
  CONTENT
    "#pragma once\n#define MEEP_SHADER_DEFINES \"@SHADER_DEFINES@\"\n"
  @ONLY
)

target_compile_options(meep PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
  "$<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>"
  "$<$<COMPILE_LANGUAGE:CXX>:/FI${SHADER_HEADER}>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${SHADER_HEADER}>"
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-lineinfo>"
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>"
)

message(STATUS "MEEP features: ${NORMALIZED_FEATURES}")