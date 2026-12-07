// Headless benchmark: the world-tick loop and the render loop run at the same
// time, as in main.cpp, but with no window, presentation, or input. The world
// ticks on its own thread through TickSource, paced at WORLD_TICK_RATE unless
// --world-tps says otherwise. The render thread owns an offscreen EGL context and
// renders frames. Both take world_mutex, so their costs interact the way they do
// in the app.
//
// Usage: headless --world FILE [--lut FILE] [--width W] [--height H]
//                 [--frames N] [--warmup N] [--world-tps R] [--label S]
//   --world-tps R  world ticks per second; 0 runs the world unpaced (default: WORLD_TICK_RATE)

#include "config.hpp"
#include "state/state.hpp"
#include "state/lut.hpp"
#include "tick/tick.hpp"
#include "renderGL/camera.hpp"
#include "renderGL/renderGL.hpp"
#include "egl_surface.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double pos = p * double(v.size() - 1);
    const std::size_t lo = std::size_t(pos);
    const std::size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

// Runs RendererGL::shutdown before the surface is destroyed.
struct RendererShutdownGuard {
    ~RendererShutdownGuard() { RendererGL::shutdown(); }
};

struct RenderResult {
    std::vector<double> frame_ms;
    double window_seconds = 0.0;
    std::size_t world_ticks_in_window = 0;
};
} // namespace

int main(int argc, char *argv[]) {
    try {
        std::string world_path, lut_path = DEFAULT_LUT_PATH, label = "headless";
        std::size_t frames = 300, warmup = 30;
        int width = SCREEN_WIDTH, height = SCREEN_HEIGHT;
        TickRate world_tps = WORLD_TICK_RATE;
        for (int i = 1; i < argc; ++i) {
            const std::string_view opt = argv[i];
            auto value = [&]() -> std::string {
                if (++i == argc) throw std::runtime_error("missing value for " + std::string(opt));
                return argv[i];
            };
            if (opt == "--world") world_path = value();
            else if (opt == "--lut") lut_path = value();
            else if (opt == "--width") width = std::stoi(value());
            else if (opt == "--height") height = std::stoi(value());
            else if (opt == "--frames") frames = std::stoul(value());
            else if (opt == "--warmup") warmup = std::stoul(value());
            else if (opt == "--world-tps") world_tps = std::stof(value());
            else if (opt == "--label") label = value();
            else throw std::runtime_error("unknown option: " + std::string(opt));
        }
        if (world_path.empty()) throw std::runtime_error("--world FILE is required");
        if (frames == 0) throw std::runtime_error("--frames must be at least 1");
        if (width <= 0 || height <= 0) throw std::runtime_error("--width and --height must be positive");
        if (world_tps < 0.0F) throw std::runtime_error("--world-tps must not be negative");

        std::unique_ptr<LUT> lut = std::make_unique<LUT>(lut_path.c_str());
        std::unique_ptr<WorldState> world = std::make_unique<WorldState>(world_path.c_str());
        std::printf("Loaded world %s (%zux%zux%zu)\n", world_path.c_str(),
                    world->n, world->m, world->k);

        // Same camera placement as main.cpp. The camera is process-wide, so it is
        // set here before either thread starts.
        CameraGL &camera = CameraGL::instance();
        const glm::dvec3 center((world->n - 1) * 0.5, (world->m - 1) * 0.5,
                                (world->k - 1) * 0.5);
        const double offset = std::clamp(0.75 * double(std::max(world->n, world->k)),
                                         10.0, 0.75 * RENDER_DISTANCE);
        const double height_offset = std::max(offset, 0.5 * double(world->m) + 5.0);
        const glm::dvec3 position = center + glm::dvec3(0.0, height_offset, -offset);
        camera.setPose(position, center - position);

        std::mutex world_mutex;
        std::atomic<bool> stop{false};
        std::atomic<std::size_t> world_ticks{0};
        std::exception_ptr world_error;

        // World thread: the same per-tick sequence as main.cpp's worldTick.
        std::thread world_thread([&] {
            try {
                TickSource world_tick{world_tps, "world"};
                while (!stop.load()) {
                    const Clock::time_point start = Clock::now();
                    {
                        std::lock_guard<std::mutex> lock(world_mutex);
#ifdef MEEP_FEATURE_DIRTY
                        if ((world_tick.counter & 1) == 0)
                            world->updateActiveTiles(world_tick.counter);
#endif
                        world->updateWorld(world_tick.counter, *lut);
                        world->waitForTick();
#ifdef MEEP_FEATURE_TILEMAJOR
                        world->swapBuffers();
#endif
                    }
                    world_tick.incAndWait(start);
                    world_ticks.fetch_add(1);
                }
            } catch (...) {
                world_error = std::current_exception();
                stop = true;
            }
        });

        // Render thread: creates and owns its EGL context, then renders the frames.
        RenderResult result;
        std::exception_ptr render_error;
        std::thread render_thread([&] {
            try {
                EglSurface surface(width, height);
                RendererGL::setSurface(surface);
                RendererShutdownGuard shutdown_guard;
                RendererGL &renderer = RendererGL::instance();

                auto render_frame = [&] {
                    surface.bindFramebuffer();
                    glClearColor(25 / 255.0F, 25 / 255.0F, 25 / 255.0F, 1.0F);
                    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                    renderer.render(*world, world_mutex);
                    glFinish();
                };

                for (std::size_t i = 0; i < warmup; ++i) render_frame();

                result.frame_ms.reserve(frames);
                const std::size_t ticks_before = world_ticks.load();
                const Clock::time_point window_start = Clock::now();
                for (std::size_t i = 0; i < frames; ++i) {
                    const Clock::time_point start = Clock::now();
                    render_frame();
                    result.frame_ms.push_back(
                        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                }
                result.window_seconds =
                    std::chrono::duration<double>(Clock::now() - window_start).count();
                result.world_ticks_in_window = world_ticks.load() - ticks_before;
            } catch (...) {
                render_error = std::current_exception();
            }
        });

        render_thread.join();
        stop = true;
        world_thread.join();

        if (render_error) std::rethrow_exception(render_error);
        if (world_error) std::rethrow_exception(world_error);

        const std::vector<double> &ms = result.frame_ms;
        const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / double(ms.size());
        const double world_tps_measured =
            double(result.world_ticks_in_window) / result.window_seconds;

        std::printf("%s: %dx%d, %zu frames, world %s\n", label.c_str(), width, height, frames,
                    world_tps > 0.0F ? "paced" : "unpaced");
        std::printf("  render: mean %.3f ms (%.1f FPS), p50 %.3f ms, p95 %.3f ms, min %.3f ms, max %.3f ms\n",
                    mean, 1000.0 / mean, percentile(ms, 0.50), percentile(ms, 0.95),
                    *std::min_element(ms.begin(), ms.end()),
                    *std::max_element(ms.begin(), ms.end()));
        std::printf("  world:  %zu ticks in the render window, %.2f TPS (target %.2f)\n",
                    result.world_ticks_in_window, world_tps_measured, double(world_tps));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "headless: %s\n", e.what());
        return 1;
    }
}
