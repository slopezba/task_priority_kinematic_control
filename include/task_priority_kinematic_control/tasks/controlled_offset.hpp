#pragma once

#include "task_priority_kinematic_control/core/priority_inheritance_mutex.hpp"
#include "task_priority_kinematic_control/core/common.hpp"

#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <string>

namespace task_priority_kinematic_control
{
namespace pose_math
{
// Moves a frame state to the controlled point `frame * offset` (rigid offset in the frame's own
// axes): pose becomes pose * offset, J_lin -= skew(R * t_offset) * J_ang and J_ang is unchanged.
void apply_tool_offset(FrameState & frame, const Eigen::Isometry3d & offset);
}  // namespace pose_math

// A rigid transform from a task frame to its controlled point. Subscribers may refresh it
// concurrently with the controller. Offline copies freeze its value and freshness at capture.
class ControlledOffset
{
public:
  using Clock = std::chrono::steady_clock;
  ControlledOffset() = default;
  ControlledOffset(const ControlledOffset & other);
  void configure(const std::string & frame, bool supported, bool use, double timeout,
    const std::function<Clock::time_point()> & now);
  bool use() const;
  bool ready() const;
  std::string frame() const;
  bool set(const Eigen::Isometry3d & offset);
  bool set_use(bool use, std::string & message, bool * changed = nullptr);
  bool set_timeout(double timeout);
  std::optional<Eigen::Isometry3d> active() const;
  bool apply(FrameState & frame, std::string & message) const;
  bool take_capture_request();

private:
  friend class StpikTaskAccess;
  void freeze_from(const ControlledOffset & other, std::optional<Clock::time_point> reference);
  bool fresh_locked(std::optional<Clock::time_point> reference = std::nullopt) const;
  Clock::time_point now() const {return clock_ ? clock_() : Clock::now();}
  mutable PriorityInheritanceMutex mutex_;
  std::function<Clock::time_point()> clock_;
  bool supported_ = false;
  bool use_ = false;
  bool valid_ = false;
  bool frozen_stale_ = false;
  Eigen::Isometry3d offset_ = Eigen::Isometry3d::Identity();
  Clock::time_point received_;
  double timeout_ = 0.5;
  std::string frame_;
  bool capture_pending_ = false;
};
}  // namespace task_priority_kinematic_control
