#pragma once

#include <cstddef>
#include <chrono>
#include <thread>
#include <string>
#include <cstdio>
#include <atomic>

#include <algorithm>
#include <iterator>
#include <mutex>

using namespace std::chrono;

static constexpr unsigned TICK_HIST = 6000;

// Ticks per second. A zero rate leaves the ticker unpaced.
using TickRate = float;

using Clock = std::chrono::steady_clock;

namespace TickRates {
inline constexpr TickRate ONE_TPS = 1.0F;
inline constexpr TickRate TWO_TPS = 2.0F;
inline constexpr TickRate FIVE_TPS = 5.0F;
inline constexpr TickRate TEN_TPS = 10.0F;
inline constexpr TickRate THIRTY_TPS = 30.0F;
inline constexpr TickRate SIXTY_TPS = 60.0F;
inline constexpr TickRate UNLIMITED = 0.0F;
} // namespace TickRates

// Sleeps until deadline, accurate to about a millisecond on every platform.
void sleepUntil(Clock::time_point deadline);

class TickSource {
public:
  explicit TickSource(TickRate ticks_per_second) : ticks_per_second(ticks_per_second) {}
  explicit TickSource(TickRate ticks_per_second, std::string name) : name(name), ticks_per_second(ticks_per_second) {}
  void setRate(TickRate rate) { ticks_per_second.store(rate); }

  void incAndWait(Clock::time_point start) {
    counter++;
#ifdef MEEP_DEBUG
    const auto work_time = Clock::now() - start;
#endif
    const TickRate rate = ticks_per_second.load();
    if (rate > 0.0F) {
      const auto period = duration_cast<Clock::duration>(
          duration<float>(1.0F / rate));
    
      // Pace against a running schedule, not this tick's start, so that small
      // delays even out. Time lost beyond MAX_CATCH_UP is dropped.
      const Clock::time_point now = Clock::now();
      next_tick = std::max(next_tick + period, now - duration_cast<Clock::duration>(MAX_CATCH_UP));
      if(now < next_tick) sleepUntil(next_tick);
#ifdef MEEP_DEBUG
      else {
        // printf("%s tick overrun: %0.2f\n", this->name.c_str(),
        //           std::chrono::duration<double>(now - next_tick).count());
      }
#endif
    }
    {
      std::lock_guard lock(history_mutex);
      recent_tick_times[history_count % TICK_HIST] = Clock::now() - start;
#ifdef MEEP_DEBUG
      recent_work_times[history_count % TICK_HIST] = work_time;
#endif
      ++history_count;
    }
  }

  double averageTPS(size_t interval) {
    std::lock_guard lock(history_mutex);
    Clock::duration total = Clock::duration::zero();
    interval = std::min(interval, std::min(history_count, std::size(recent_tick_times)));
    if (interval == 0) return 0.0;
    for (size_t i = 0; i < interval; i++) {
      total += recent_tick_times[(history_count - 1 - i) % std::size(recent_tick_times)];
    }
    const double seconds = std::chrono::duration<double>(total).count();
    return seconds > 0.0 ? static_cast<double>(interval) / seconds : 0.0;
  }

#ifdef MEEP_DEBUG
  // Estimate the achievable TPS from tick work time, excluding pacing sleep.
  // Returns zero when there are no samples or their measured duration is zero.
  double maxTPS(size_t interval) {
    std::lock_guard lock(history_mutex);
    Clock::duration total = Clock::duration::zero();
    interval = std::min(interval, std::min(history_count, std::size(recent_work_times)));
    if (interval == 0) return 0.0;
    for (size_t i = 0; i < interval; i++) {
      total += recent_work_times[(history_count - 1 - i) % std::size(recent_work_times)];
    }
    const double seconds = std::chrono::duration<double>(total).count();
    return seconds > 0.0 ? static_cast<double>(interval) / seconds : 0.0;
  }
#endif

  std::size_t counter = 0;
  std::string name{"anonymous"};

private:
  static constexpr milliseconds MAX_CATCH_UP{50};

  std::atomic<TickRate> ticks_per_second{TickRates::SIXTY_TPS};
  Clock::time_point next_tick{}; // Ticking thread only.

  std::mutex history_mutex;
  std::size_t history_count = 0;
  Clock::duration recent_tick_times[TICK_HIST]{};
#ifdef MEEP_DEBUG
  Clock::duration recent_work_times[TICK_HIST]{};
#endif
};
