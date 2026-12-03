#pragma once

#include "task_priority_kinematic_control/core/snapshot_buffer.hpp"
#include "task_priority_kinematic_control/core/task_manager.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"

#include <rclcpp/rclcpp.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace task_priority_kinematic_control
{

class FacingReferenceMailbox
{
public:
  using Message = sura_manipulation_actions::msg::FacingReference;
  using Clock = std::chrono::steady_clock;
  struct Sample
  {
    FacingTaskCommon::ReferenceCommand command;
    Clock::time_point received;
  };

  // Called only by the subscription's mutually exclusive callback group.
  bool receive(const Message & message, Clock::time_point received, std::string & reason)
  {
    auto & sample = buffer_.writable();
    if (!FacingTaskCommon::validate_facing_reference(
      message, sample.command, reason, positive_distance_))
    {
      return false;
    }
    if (received.time_since_epoch().count() > active_since_.load(std::memory_order_acquire)) {
      sample.received = received;
      buffer_.publish();
    }
    return true;
  }

  // Distances <= 0 are rejected unless the task measures a signed distance.
  void set_positive_distance(bool positive) {positive_distance_ = positive;}

  // Only the host consumes or changes activation, under its task mutex.
  void set_active(bool active, Clock::time_point now = Clock::now())
  {
    active_since_.store(
      (active ? now : Clock::time_point::max()).time_since_epoch().count(),
      std::memory_order_release);
    if (!active) {buffer_.consume();}
  }

  const Sample * consume()
  {
    const auto * sample = buffer_.consume();
    // A callback already in flight can still publish after deactivation drained the buffer.
    if (sample && sample->received.time_since_epoch().count() >
      active_since_.load(std::memory_order_acquire))
    {
      return sample;
    }
    return nullptr;
  }

private:
  static_assert(std::atomic<Clock::rep>::is_always_lock_free, "Facing reference cutoff must be lock-free");
  std::atomic<Clock::rep> active_since_{Clock::duration::max().count()};
  SnapshotBuffer<Sample> buffer_;
  bool positive_distance_ = true;
};

class FacingReferenceIO
{
public:
  template<class NodeT>
  void configure(NodeT * node, const std::vector<std::shared_ptr<TaskBase>> & tasks)
  {
    subscriptions_.clear();
    if (!callback_group_) {
      callback_group_ = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    }
    rclcpp::SubscriptionOptions options;
    options.callback_group = callback_group_;
    for (const auto & task : tasks) {
      const auto facing = std::dynamic_pointer_cast<FacingTaskCommon>(task);
      if (!facing) {continue;}
      auto receiver = std::make_shared<Receiver>(task->id(), node->get_logger(), node->get_clock());
      receiver->mailbox.set_positive_distance(facing->requires_positive_distance());
      auto subscription = node->template create_subscription<FacingReferenceMailbox::Message>(
        "task_priority/tasks/" + receiver->task_id + "/facing_reference", rclcpp::QoS(1).reliable(),
        [receiver](FacingReferenceMailbox::Message::ConstSharedPtr message) {
          const auto received = FacingReferenceMailbox::Clock::now();
          if (!message) {return;}
          std::string reason;
          if (!receiver->mailbox.receive(*message, received, reason)) {receiver->warn(reason);}
        }, options);
      subscriptions_.push_back({facing, receiver, subscription});
    }
  }

  void set_active(bool active)
  {
    const auto now = FacingReferenceMailbox::Clock::now();
    for (const auto & entry : subscriptions_) {entry.receiver->mailbox.set_active(active, now);}
  }

  // Called once per host cycle under the existing task mutex.
  void apply_pending(const TaskManager & manager)
  {
    for (const auto & entry : subscriptions_) {
      const auto * sample = entry.receiver->mailbox.consume();
      if (!sample) {continue;}
      const auto task = entry.task.lock();
      // A stale message must not ask the mutation guard to release a coordinated hold.
      if (!task || !task->accepts_facing_reference(sample->received)) {continue;}
      std::string reason;
      if (!manager.allow_mutation(entry.receiver->task_id, reason)) {
        entry.receiver->warn(reason);
        continue;
      }
      // Releasing a coordinated hold can itself reset and re-enable the task.
      if (task->accepts_facing_reference(sample->received)) {
        task->apply_facing_reference(sample->command, sample->received);
      }
    }
  }

private:
  struct Receiver
  {
    Receiver(const std::string & id, const rclcpp::Logger & logger, const rclcpp::Clock::SharedPtr & clock)
    : task_id(id), logger(logger), clock(clock) {}

    void warn(const std::string & reason)
    {
      // Invalid messages and mutation refusals share the throttle across both threads.
      const auto now = clock->now().nanoseconds();
      auto last = last_warning_ns.load(std::memory_order_relaxed);
      if (now - last >= 1'000'000'000 &&
        last_warning_ns.compare_exchange_strong(last, now, std::memory_order_relaxed))
      {
        RCLCPP_WARN(logger, "Rejected facing reference for task '%s': %s", task_id.c_str(), reason.c_str());
      }
    }

    const std::string task_id;
    const rclcpp::Logger logger;
    const rclcpp::Clock::SharedPtr clock;
    FacingReferenceMailbox mailbox;
    std::atomic<int64_t> last_warning_ns{0};
  };

  struct Subscription
  {
    std::weak_ptr<FacingTaskCommon> task;
    std::shared_ptr<Receiver> receiver;
    rclcpp::Subscription<FacingReferenceMailbox::Message>::SharedPtr subscription;
  };
  rclcpp::CallbackGroup::SharedPtr callback_group_;
  std::vector<Subscription> subscriptions_;
};

}  // namespace task_priority_kinematic_control
