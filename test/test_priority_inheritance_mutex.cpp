#include "task_priority_kinematic_control/core/priority_inheritance_mutex.hpp"

#include <gtest/gtest.h>

#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <thread>

using namespace task_priority_kinematic_control;
using Clock = std::chrono::steady_clock;

namespace
{

// Keeps the CPU busy for this much CPU time of the calling thread.
void work(double milliseconds)
{
  timespec start, now;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start);
  do {
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
  } while ((now.tv_sec - start.tv_sec) * 1e3 + (now.tv_nsec - start.tv_nsec) * 1e-6 < milliseconds);
}

bool real_time(int priority)
{
  sched_param parameters{};
  parameters.sched_priority = priority;
  return pthread_setschedparam(pthread_self(), SCHED_FIFO, &parameters) == 0;
}

// A low priority thread takes the mutex for 5 ms of work, and a thread of intermediate priority
// uses the same CPU for 100 ms. Returns how long a high priority thread waits for the mutex, or
// a negative value without permission for real-time priorities.
template<class Mutex>
double wait_under_inversion()
{
  Mutex mutex;
  std::atomic<bool> held{false}, permitted{true};
  std::atomic<double> waited{-1.0};
  std::thread starter([&]() {
      cpu_set_t cpu;
      CPU_ZERO(&cpu);
      CPU_SET(sched_getcpu(), &cpu);
      if (!real_time(40) || pthread_setaffinity_np(pthread_self(), sizeof(cpu), &cpu)) {
        permitted = false;
        return;
      }
      // The children inherit the CPU and start in the order of their priorities.
      std::thread low([&]() {
        real_time(10);
        std::scoped_lock lock(mutex);
        held = true;
        work(5.0);
      });
      while (!held) {std::this_thread::sleep_for(std::chrono::microseconds(200));}
      std::thread high([&]() {
        real_time(30);
        const auto start = Clock::now();
        std::scoped_lock lock(mutex);
        waited = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      });
      std::thread middle([&]() {real_time(20); work(100.0);});
      low.join();
      high.join();
      middle.join();
    });
  starter.join();
  return permitted ? waited.load() : -1.0;
}

}  // namespace

TEST(PriorityInheritanceMutex, WorksAsAStandardMutex)
{
  PriorityInheritanceMutex mutex;
  std::mutex & standard = mutex;
  std::unique_lock<std::mutex> lock(standard);
  std::thread other([&]() {EXPECT_FALSE(mutex.try_lock());});
  other.join();

  std::condition_variable condition;
  bool ready = false;
  std::thread notifier([&]() {
      std::scoped_lock notifier_lock(mutex);
      ready = true;
      condition.notify_one();
    });
  EXPECT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&]() {return ready;}));
  lock.unlock();
  notifier.join();
  EXPECT_TRUE(mutex.try_lock());
  mutex.unlock();
}

TEST(PriorityInheritanceMutex, IntermediatePrioritiesDoNotDelayTheWaitingThread)
{
  const double standard = wait_under_inversion<std::mutex>();
  if (standard < 0.0) {GTEST_SKIP() << "no permission for real-time priorities";}
  const double inheriting = wait_under_inversion<PriorityInheritanceMutex>();
  RecordProperty("std_mutex_us", static_cast<int>(1e3 * standard));
  RecordProperty("priority_inheritance_us", static_cast<int>(1e3 * inheriting));
  std::printf("wait with std::mutex %.2f ms, with priority inheritance %.2f ms\n", standard, inheriting);
  EXPECT_LT(inheriting, 50.0);
}
