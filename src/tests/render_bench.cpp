// Headless render benchmark: RendererGL::render() into an offscreen framebuffer
// on an EGL context created on the NVIDIA device. No window, no X server, and no
// presentation or input threads. Each frame is synchronized with glFinish(), so
// the timings cover the full render path.
//
// Usage: render_bench --world FILE [--lut FILE] [--width W] [--height H]
//                     [--frames N] [--warmup N] [--label S]

#include "config.hpp"
#include "state/state.hpp"
#include "state/lut.hpp"
#include "renderGL/camera.hpp"
#include "renderGL/render_surface.hpp"
#include "renderGL/renderGL.hpp"
#include "egl_surface.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double pos = p * double(v.size() - 1);
    const std::size_t lo = std::size_t(pos);
    const std::size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

// Runs RendererGL::shutdown before the surface is destroyed, so the renderer's GL
// objects are released while their context still exists.
struct RendererShutdownGuard {
    ~RendererShutdownGuard() { RendererGL::shutdown(); }
};
} // namespace

int main(int argc, char *argv[]) {
    try {
        std::string world_path, lut_path = DEFAULT_LUT_PATH, label = "run";
        std::size_t frames = 300, warmup = 30;
        int width = SCREEN_WIDTH, height = SCREEN_HEIGHT;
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
            else if (opt == "--label") label = value();
            else throw std::runtime_error("unknown option: " + std::string(opt));
        }
        if (world_path.empty()) throw std::runtime_error("--world FILE is required");
        if (frames == 0) throw std::runtime_error("--frames must be at least 1");
        if (width <= 0 || height <= 0) throw std::runtime_error("--width and --height must be positive");

        std::unique_ptr<LUT> lut = std::make_unique<LUT>(lut_path.c_str());
        std::unique_ptr<WorldState> world = std::make_unique<WorldState>(world_path.c_str());
        std::printf("Loaded world %s (%zux%zux%zu)\n", world_path.c_str(),
                    world->n, world->m, world->k);

        EglSurface surface(width, height);
        RendererGL::setSurface(surface);
        RendererShutdownGuard shutdown_guard;
        RendererGL &renderer = RendererGL::instance();

        // Same camera placement as main.cpp.
        CameraGL &camera = CameraGL::instance();
        const glm::dvec3 center((world->n - 1) * 0.5, (world->m - 1) * 0.5,
                                (world->k - 1) * 0.5);
        const double offset = std::clamp(0.75 * double(std::max(world->n, world->k)),
                                         10.0, 0.75 * RENDER_DISTANCE);
        const double height_offset = std::max(offset, 0.5 * double(world->m) + 5.0);
        const glm::dvec3 position = center + glm::dvec3(0.0, height_offset, -offset);
        camera.setPose(position, center - position);

        std::mutex world_mutex;
        auto render_frame = [&] {
            surface.bindFramebuffer();
            glClearColor(25 / 255.0F, 25 / 255.0F, 25 / 255.0F, 1.0F);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            renderer.render(*world, world_mutex);
            glFinish();
        };

        for (std::size_t i = 0; i < warmup; ++i) render_frame();

        std::vector<double> ms;
        ms.reserve(frames);
        for (std::size_t i = 0; i < frames; ++i) {
            const auto start = Clock::now();
            render_frame();
            ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }

        const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / double(ms.size());
        std::printf("%s: %zu frames at %dx%d, mean %.3f ms (%.1f FPS), p50 %.3f ms, p95 %.3f ms, min %.3f ms, max %.3f ms\n",
                    label.c_str(), frames, width, height, mean, 1000.0 / mean,
                    percentile(ms, 0.50), percentile(ms, 0.95),
                    *std::min_element(ms.begin(), ms.end()),
                    *std::max_element(ms.begin(), ms.end()));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "render_bench: %s\n", e.what());
        return 1;
    }
}
