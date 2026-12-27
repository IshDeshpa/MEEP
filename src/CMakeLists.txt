#   cmake -S src -B src/build/webgpu
#   cmake --build src/build/webgpu --config Release --target run
cmake_minimum_required(VERSION 3.22)
project(MEEP LANGUAGES C CXX)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW) # Downloads get their extraction time.
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(SRC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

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
FetchContent_Declare(glfw
  URL https://github.com/glfw/glfw/releases/download/3.5.1/glfw-3.5.1.zip
  URL_HASH SHA256=ea79bc5feffc254c87291980c2d0bce9acebb68c4983b79f961dcd2cb8a611a0)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(wgpu glfw)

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

add_library(meep_webgpu STATIC webgpu/gpu.cpp webgpu/world.cpp webgpu/renderer.cpp)
target_include_directories(meep_webgpu PUBLIC "${SRC_ROOT}" "${SRC_ROOT}/glm")
target_link_libraries(meep_webgpu PUBLIC wgpu_native)
target_compile_definitions(meep_webgpu PUBLIC
  "MEEP_SRC_DIR=\"${SRC_ROOT}\"" GLM_ENABLE_EXPERIMENTAL GLM_FORCE_PURE)
if(MSVC)
  target_compile_options(meep_webgpu PUBLIC /W4)
  target_compile_definitions(meep_webgpu PUBLIC _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(meep_webgpu PUBLIC -Wall -Wextra)
endif()

set(IMGUI "${SRC_ROOT}/imgui")
add_library(imgui STATIC
  "${IMGUI}/imgui.cpp" "${IMGUI}/imgui_draw.cpp" "${IMGUI}/imgui_tables.cpp" "${IMGUI}/imgui_widgets.cpp"
  "${IMGUI}/backends/imgui_impl_glfw.cpp" "${IMGUI}/backends/imgui_impl_wgpu.cpp")
target_include_directories(imgui SYSTEM PUBLIC "${IMGUI}")
target_compile_definitions(imgui PUBLIC IMGUI_IMPL_WEBGPU_BACKEND_WGPU)
target_link_libraries(imgui PUBLIC glfw wgpu_native)
if(APPLE)
  enable_language(OBJCXX)
  set_source_files_properties("${IMGUI}/backends/imgui_impl_wgpu.cpp" PROPERTIES LANGUAGE OBJCXX)
  target_link_libraries(imgui PUBLIC "-framework Cocoa" "-framework QuartzCore")
endif()

# The rule table.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(LUT "${CMAKE_CURRENT_BINARY_DIR}/lut.bin")
add_custom_command(OUTPUT "${LUT}"
  COMMAND "${Python3_EXECUTABLE}" "${SRC_ROOT}/state/lut_gen.py" "${LUT}" --age --prob
  DEPENDS "${SRC_ROOT}/state/lut_gen.py" VERBATIM)
add_custom_target(lut DEPENDS "${LUT}")

add_executable(meep webgpu/main.cpp webgpu/menu.cpp webgpu/window.cpp)
target_link_libraries(meep PRIVATE meep_webgpu imgui)
target_compile_definitions(meep PRIVATE "MEEP_LUT_PATH=\"${LUT}\"")
add_dependencies(meep lut)
add_custom_target(run COMMAND meep USES_TERMINAL)

foreach(bench tick_bench render_bench)
  add_executable(${bench} webgpu/${bench}.cpp)
  target_link_libraries(${bench} PRIVATE meep_webgpu)
endforeach()

enable_testing()
foreach(test world_test visible_test)
  add_executable(${test} tests/${test}.cpp)
  target_link_libraries(${test} PRIVATE meep_webgpu)
  add_dependencies(${test} lut)
  add_test(NAME ${test} COMMAND ${test} "${LUT}")
endforeach()
if(WIN32)
  add_custom_command(TARGET meep_webgpu POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "$<TARGET_FILE:wgpu_native>" "$<TARGET_FILE_DIR:meep_webgpu>")
endif()
