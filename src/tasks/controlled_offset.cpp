#include "task_priority_kinematic_control/tasks/controlled_offset.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace task_priority_kinematic_control
{
namespace pose_math
{
void apply_tool_offset(FrameState & frame, const Eigen::Isometry3d & offset)
{
  const Eigen::Vector3d p = frame.pose.rotation() * offset.translation();
  Eigen::Matrix3d skew;
  skew << 0.0, -p.z(), p.y(),
    p.z(), 0.0, -p.x(),
    -p.y(), p.x(), 0.0;
  if (frame.jacobian.rows() >= 6) {
    frame.jacobian.topRows<3>().noalias() -= skew * frame.jacobian.middleRows<3>(3);
  }
  frame.pose = frame.pose * offset;
}
}  // namespace pose_math

ControlledOffset::ControlledOffset(const ControlledOffset & other)
{
  freeze_from(other, std::nullopt);
}

void ControlledOffset::freeze_from(const ControlledOffset & other,
  std::optional<Clock::time_point> reference)
{
  std::scoped_lock lock(other.mutex_);
  supported_ = other.supported_;
  use_ = other.use_;
  valid_ = other.valid_;
  frozen_stale_ = valid_ && !other.fresh_locked(reference);
  received_ = other.received_;
  clock_ = other.clock_;
  offset_ = other.offset_;
  frame_ = other.frame_;
  capture_pending_ = other.capture_pending_;
  timeout_ = 0.0;
}

void ControlledOffset::configure(const std::string & frame, bool supported, bool use,
  double timeout, const std::function<Clock::time_point()> & now)
{
  if (!std::isfinite(timeout) || timeout < 0.0) {
    throw std::invalid_argument("offset_timeout must be finite and non-negative");
  }
  if (use && !supported) {
    throw std::invalid_argument("use_offset is not supported for the base frame");
  }
  std::scoped_lock lock(mutex_);
  frame_ = frame;
  supported_ = supported;
  use_ = use;
  timeout_ = timeout;
  clock_ = now;
  valid_ = false;
  frozen_stale_ = false;
  capture_pending_ = false;
}

bool ControlledOffset::fresh_locked(std::optional<Clock::time_point> reference) const
{
  return valid_ && !frozen_stale_ && (timeout_ == 0.0 ||
    std::chrono::duration<double>((reference ? *reference : now()) - received_).count() <= timeout_);
}

bool ControlledOffset::use() const
{
  std::scoped_lock lock(mutex_);
  return use_;
}

bool ControlledOffset::ready() const
{
  std::scoped_lock lock(mutex_);
  return fresh_locked();
}

std::string ControlledOffset::frame() const
{
  std::scoped_lock lock(mutex_);
  return frame_;
}

bool ControlledOffset::set(const Eigen::Isometry3d & offset)
{
  if (!offset.matrix().allFinite()) {return false;}
  std::scoped_lock lock(mutex_);
  offset_ = offset;
  received_ = now();
  valid_ = true;
  frozen_stale_ = false;
  return true;
}

bool ControlledOffset::set_use(bool use, std::string & message, bool * changed)
{
  std::scoped_lock lock(mutex_);
  if (changed) {*changed = false;}
  if (!supported_) {
    message = "This task cannot control an offset point";
    return false;
  }
  if (use == use_) {
    message = "Offset use unchanged";
    return true;
  }
  if (use && !fresh_locked()) {
    message = "No fresh offset received; cannot enable use_offset";
    return false;
  }
  use_ = use;
  capture_pending_ = true;
  if (changed) {*changed = true;}
  message = use ? "Controlling the offset point" : "Controlling the task frame";
  return true;
}

bool ControlledOffset::set_timeout(double timeout)
{
  if (!std::isfinite(timeout) || timeout < 0.0) {return false;}
  std::scoped_lock lock(mutex_);
  timeout_ = timeout;
  return true;
}

std::optional<Eigen::Isometry3d> ControlledOffset::active() const
{
  std::scoped_lock lock(mutex_);
  if (!use_ || !fresh_locked()) {return std::nullopt;}
  return offset_;
}

bool ControlledOffset::apply(FrameState & frame, std::string & message) const
{
  Eigen::Isometry3d offset;
  {
    std::scoped_lock lock(mutex_);
    if (!use_) {return true;}
    if (!fresh_locked()) {
      message = valid_ ? "offset stale" : "waiting for offset";
      return false;
    }
    offset = offset_;
  }
  pose_math::apply_tool_offset(frame, offset);
  return true;
}

bool ControlledOffset::take_capture_request()
{
  std::scoped_lock lock(mutex_);
  return std::exchange(capture_pending_, false);
}
}  // namespace task_priority_kinematic_control
