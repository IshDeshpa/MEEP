# CMake build and test

Install Ninja (`ninja-build` on Ubuntu). From the repository root:

```sh
cmake --preset default -S src -DCMAKE_BUILD_TYPE=Release
cmake --build src/build -j 4
cmake --build src/build --target run
```

Run `cmake --build src/build --target help` to list targets and `cmake -LA -N src/build` to list cached options. The options below are set when configuring; rerun `cmake -S src -B src/build ...` to change them. The Xpra launcher also uses `src/build`; set `CMAKE_GENERATOR` when invoking it to override Ninja. A separate build directory per configuration is useful for sanitizers. CMake cannot change generators in an existing build directory: move or remove the old build directory first, or use a different directory.

- `FEATURES`: comma-separated features; default `LIGHTING,TRANSPARENCY,FACEMASK,DYNAMIC_SCAN,TILEMAJOR,AGE`. `AGE`, `PROBABILITY` (`PROB`), `SYMMETRY` (`SYM`), and `DIRTY` are available.
- `MEEP_FORCE_HOST_COPY=ON` disables CUDA/OpenGL sharing; `MEEP_SWAP_INTERVAL=0` disables vsync.
- `CMAKE_CUDA_ARCHITECTURES` selects GPU architectures (default: this machine's GPU, or 89 before CMake 3.24); `CMAKE_BUILD_TYPE=Debug` enables debug compilation.
- `SANITIZER=address` or `thread` instruments host code, including CUDA host code, on GCC/Clang.
- `RUNNER` is empty for direct execution, or `valgrind`, `compute-sanitizer`, `ncu`, `nsys`, `profile` (perf), `gdb`, `address`, or `thread`. The last two require the corresponding `SANITIZER`.
- `ARGS` is a shell-quoted argument string passed to run targets. `VALGRIND_FLAGS`, `COMPUTE_SANITIZER_FLAGS`, `NCU_FLAGS`, `NSYS_FLAGS`, `PERF_FLAGS`, and `GDB_FLAGS` override runner arguments.
- `BUILD_TESTING=OFF` disables test targets.

For example:

```sh
cmake -S src -B src/build -DRUNNER=ncu '-DNCU_FLAGS=--set=basic --kernel-name=regex:.*' '-DARGS=--runs 5'
cmake --build src/build --target run-scan_test
cmake -S src -B src/build -DRUNNER= -DARGS=
cmake --build src/build --target check
```

`run` builds and runs the application with a generated feature-matched LUT. `scan_test`, `sort_test`, `visible_test`, `placement_test`, `world_blank`, `world_dirty`, `world_age`, `bw_test`, `tick_bench` (headless world-tick loop, `--world FILE`), and `render_bench` (render loop on an offscreen context: EGL with no X or GLFW on Linux, a hidden GLFW window on Windows; `--world FILE [--width W] [--height H] [--frames N] [--warmup N]`) build the named test or benchmark; `run-<name>` builds and runs it with the selected runner. `check` builds the registered tests, generates the LUT, and runs CTest. After building them, `ctest --test-dir src/build --output-on-failure` can run them again; use `-R` to filter tests. `bw_test` is a benchmark and is not registered in CTest. `world_age` skips when `AGE` is disabled; `world_blank` and `world_dirty` skip in AGE builds. The old `render/` tests require the retired renderer, and `world_padding` has outdated call sites, so those are not included.

The `format` target runs `clang-format -i` and modifies source files. It is available when clang-format is installed. GPU tests require a working CUDA driver and device. Runner tools must be installed separately.

The `default` preset selects Ninja. A plain `cmake -S src -B src/build` uses CMake’s platform default unless you supply `-G` or `CMAKE_GENERATOR`.

On Windows, run these commands from a Visual Studio developer terminal with the CUDA toolkit and dependencies configured. Override Ninja with a suitable generator, for example `cmake -S src -B src/build -G "Visual Studio 17 2022"`; use `cmake --build src/build --config Release` for multi-configuration generators. The generator is chosen when a build directory is first configured.
