// Headless world-tick benchmark: the worldTick() loop from main.cpp without a
// window, renderer, input thread, or pacing (tick rate 0 = unlimited).
//
// Per tick, exactly as main.cpp does under world_mutex:
//   [DIRTY, even tick] updateActiveTiles -> updateWorld -> waitForTick
//   [-> swapBuffers in TILEMAJOR]
// Host wall time covers that whole sequence (launch + GPU + sync); GPU time is
// cudaEvent elapsed time on world_tick_stream around the kernel launches.
//
// Usage: tick_bench --world FILE [--lut FILE] [--ticks N] [--label S]
//                   [--per-tick CSV] [--profile-ticks START:COUNT] [--dump FILE]
// --profile-ticks wraps those ticks in cudaProfilerStart/Stop so
// `ncu --profile-from-start off` captures only steady-state launches.
// --dump writes the final padded world, to compare with webgpu/tick_bench.

#include "state/state.hpp"
#include "state/lut.hpp"
#include "extra/check.hpp"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
#ifdef MEEP_FEATURE_DIRTY
constexpr bool DIRTY = true;
// Fraction of tiles marked active in the frozen activity map (after gather).
double activeFraction(const WorldState& world, std::size_t tick) {
    const std::size_t phase = (tick >> 1) & 1;
    const std::size_t tiles = ((world.n_pad - phase) / 2) *
                              ((world.m_pad - phase) / 2) *
                              ((world.k_pad - phase) / 2);
    std::vector<uint32_t> words((tiles + 31) / 32);
    CUDA_CHECK(cudaMemcpy(words.data(), world.d_active, words.size() * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    std::size_t active = 0;
    for (std::size_t i = 0; i < words.size(); ++i) {
        uint32_t w = words[i];
        if (i + 1 == words.size() && tiles % 32) w &= (1u << (tiles % 32)) - 1u;
        active += std::popcount(w);
    }
    return tiles ? double(active) / double(tiles) : 0.0;
}
#else
constexpr bool DIRTY = false;
#endif

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double pos = p * double(v.size() - 1);
    const std::size_t lo = std::size_t(pos);
    const std::size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / double(v.size());
}
} // namespace

int main(int argc, char* argv[]) {
    try {
        std::string world_path, lut_path = DEFAULT_LUT_PATH, label = "run", per_tick_path, dump_path;
        std::size_t ticks = 300, profile_start = 0, profile_count = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view opt = argv[i];
            auto value = [&]() -> std::string {
                if (++i == argc) throw std::runtime_error("Missing value for " + std::string(opt));
                return argv[i];
            };
            if (opt == "--world") world_path = value();
            else if (opt == "--lut") lut_path = value();
            else if (opt == "--ticks") ticks = std::stoul(value());
            else if (opt == "--label") label = value();
            else if (opt == "--per-tick") per_tick_path = value();
            else if (opt == "--dump") dump_path = value();
            else if (opt == "--profile-ticks") {
                const std::string v = value();
                const auto colon = v.find(':');
                if (colon == std::string::npos) throw std::runtime_error("--profile-ticks wants START:COUNT");
                profile_start = std::stoul(v.substr(0, colon));
                profile_count = std::stoul(v.substr(colon + 1));
            } else throw std::runtime_error("Unknown option: " + std::string(opt));
        }
        if (world_path.empty()) throw std::runtime_error("--world FILE is required");
        if (ticks < 4) throw std::runtime_error("--ticks must be >= 4");

        LUT lut(lut_path.c_str());
        WorldState world(world_path.c_str());
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev_start, ev_stop;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        std::vector<double> host_ms(ticks), gpu_ms(ticks), active(ticks, -1.0);
        using Clock = std::chrono::steady_clock;
        const auto run_start = Clock::now();
        for (std::size_t tick = 0; tick < ticks; ++tick) {
            if (profile_count && tick == profile_start) CUDA_CHECK(cudaProfilerStart());

            const auto t0 = Clock::now();
            CUDA_CHECK(cudaEventRecord(ev_start, world.world_tick_stream));
#ifdef MEEP_FEATURE_DIRTY
            if ((tick & 1) == 0) world.updateActiveTiles(tick);
#endif
            world.updateWorld(tick, lut);
            CUDA_CHECK(cudaEventRecord(ev_stop, world.world_tick_stream));
            world.waitForTick();
#ifdef MEEP_FEATURE_TILEMAJOR
            world.swapBuffers();
#endif
            const auto t1 = Clock::now();

            if (profile_count && tick + 1 == profile_start + profile_count)
                CUDA_CHECK(cudaProfilerStop());

            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            gpu_ms[tick] = ms;
            host_ms[tick] = std::chrono::duration<double, std::milli>(t1 - t0).count();
#ifdef MEEP_FEATURE_DIRTY
            // Sampled outside the timed window (d_active is frozen until the next gather).
            if ((tick & 1) == 0 && (tick % 20 == 0 || tick + 2 >= ticks))
                active[tick] = activeFraction(world, tick);
#endif
        }
        const double total_s = std::chrono::duration<double>(Clock::now() - run_start).count();
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));

        // Steady state: drop the first 4 ticks (one full x/z * partition cycle).
        const std::vector<double> host_ss(host_ms.begin() + 4, host_ms.end());
        const std::vector<double> gpu_ss(gpu_ms.begin() + 4, gpu_ms.end());
        const double host_mean = mean(host_ss);
        const double host_p50 = percentile(host_ss, 0.50);
        const double host_p99 = percentile(host_ss, 0.99);
        const double host_max = *std::max_element(host_ss.begin(), host_ss.end());
        const double gpu_mean = mean(gpu_ss);
        const double tps = 1000.0 / host_mean;
        double last_active = -1.0;
        for (double a : active) if (a >= 0) last_active = a;

        // Machine-readable summary (one line, prefixed for grep).
        std::printf("SUMMARY,%s,%s,%zux%zux%zu,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%s,%.4f,%.2f\n",
                    label.c_str(), DIRTY ? "dirty" : "full",
                    world.n, world.m, world.k, world.n * world.m * world.k, ticks,
                    host_mean, host_p50, host_p99, host_max, gpu_mean, tps,
                    (host_p99 <= 1000.0 / 30.0) ? "yes" : "no", last_active, total_s);

        if (!dump_path.empty()) {
            std::vector<Cell> cells;
            world.downloadWorld(cells);
            std::ofstream(dump_path, std::ios::binary)
                .write(reinterpret_cast<const char*>(cells.data()), cells.size());
        }

        if (!per_tick_path.empty()) {
            std::ofstream out(per_tick_path);
            out << "tick,host_ms,gpu_ms,active_fraction\n";
            for (std::size_t t = 0; t < ticks; ++t) {
                out << t << ',' << host_ms[t] << ',' << gpu_ms[t] << ',';
                if (active[t] >= 0) out << active[t];
                out << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
