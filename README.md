# MEEP

A 3D falling-sand game inspired by Powder Game. The simulation and the drawing both run on
the GPU through WebGPU ([wgpu-native](https://github.com/gfx-rs/wgpu-native)), which uses
Vulkan, D3D12 or Metal. So far it has only been run on Windows with an NVIDIA GPU.

The original CUDA and OpenGL version is on the `roy-live-cuda` branch.

## Build and run

Needs CMake 3.22, a C++20 compiler and Python 3. CMake downloads wgpu-native and GLFW.

```sh
git submodule update --init
cmake -S src -B src/build/webgpu
cmake --build src/build/webgpu --config Release --target run
```

The game starts with an empty 100x100x100 world, paused. To start with something else:

```sh
src/build/webgpu/Release/meep --world src/worlds/demo_reactions.bin
src/build/webgpu/Release/meep -x 200 -y 100 -z 200
```

(On Linux and Mac the programs are directly in `src/build/webgpu`.) `--help` lists every option.

## Controls

| Input | Action |
|---|---|
| Click outside the menu | Capture the mouse; Escape frees it |
| Mouse, WASD | Look, move |
| Space / Shift+Space or Ctrl | Up / down |
| Scroll | Pick an element |
| Shift+scroll | Change the sphere's radius |
| Left click | Place a sphere |

## How it works

- The world is updated in place in 2x2x2 tiles, cut in two ways that take turns every two ticks.
  A tile looks up its vertical 2x2 faces in a rule table with 65,536 entries.
- `src/state/lut_gen.py` holds the material rules and generates that table.
  `src/state/lifecycle.hpp` says what each material turns into with age.
- Each frame, the GPU lists the cells that can be seen, sorts the transparent ones, and draws them.
- `--dirty` skips tiles that cannot change. Results are the same. It pays off in large, mostly
  still worlds and costs time in small or busy ones, so it is off by default.

## Tests, benchmarks and worlds

```sh
ctest --test-dir src/build/webgpu -C Release --output-on-failure
src/build/webgpu/Release/tick_bench --world FILE --lut src/build/webgpu/lut.bin
src/build/webgpu/Release/render_bench --world FILE --lut src/build/webgpu/lut.bin
python src/tests/gen_world.py scene.json my_world.bin
```

`gen_world.py` builds a world from a JSON scene and saves it in `src/worlds/`; see
`src/worlds/demo_reactions.json` for an example. `gen_random_world.py` builds random ones.

`experiments/`, `graphs/` and `docs/` date from the CUDA version and its course project.
