#pragma once

#include <pthread.h>

#include <mutex>
#include <system_error>

namespace task_priority_kinematic_control
{

// A std::mutex that lends the priority of the waiting thread to its owner. Without it, a service
// or a subscription that holds the mutex can be kept off the CPU by any thread of intermediate
// priority while the real-time control cycle waits for it.
class PriorityInheritanceMutex : public std::mutex
{
public:
  PriorityInheritanceMutex()
  {
    pthread_mutexattr_t attributes;
    int error = pthread_mutexattr_init(&attributes);
    if (!error) {
      error = pthread_mutexattr_setprotocol(&attributes, PTHREAD_PRIO_INHERIT);
      if (!error) {
        pthread_mutex_destroy(native_handle());
        error = pthread_mutex_init(native_handle(), &attributes);
      }
      pthread_mutexattr_destroy(&attributes);
    }
    if (error) {
      throw std::system_error(error, std::generic_category(), "priority inheritance mutex");
    }
  }
};

}  // namespace task_priority_kinematic_control
