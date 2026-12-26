#include "tick/tick.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

void sleepUntil(Clock::time_point deadline) {
#ifdef _WIN32
  // The standard sleep on Windows wakes on a 15.6 ms clock, too coarse for pacing.
  struct Timer {
    HANDLE handle = CreateWaitableTimerExW(
        nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    ~Timer() {
      if (handle) CloseHandle(handle);
    }
  };
  thread_local const Timer timer;

  const auto remaining = deadline - Clock::now();
  if (remaining <= Clock::duration::zero()) return;

  if (timer.handle) {
    LARGE_INTEGER due; // Negative: relative, in 100 ns units.
    due.QuadPart = -(duration_cast<nanoseconds>(remaining).count() / 100);
    if (SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) &&
        WaitForSingleObject(timer.handle, INFINITE) == WAIT_OBJECT_0)
      return;
  }
#endif
  std::this_thread::sleep_until(deadline); // Also for Windows before 10 version 1803.
}
