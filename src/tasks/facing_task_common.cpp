#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace task_priority_kinematic_control
{

namespace
{

namespace facing = sura_manipulation_actions::facing;
using facing::wrapAngle;

bool has_parameter(
  const std::map<std::string, rclcpp::Parameter> & parameters,
  const std::string & name)
{
  const auto it = parameters.find(name);
  return it != parameters.end() &&
         it->second.get_type() != rclcpp::ParameterType::PARAMETER_NOT_SET;
}

Eigen::Vector3d vector_from_values(const std::vector<double> & values)
{
  if (values.size() != 3) {
    return Eigen::Vector3d::Zero();
  }
  return Eigen::Vector3d(values[0], values[1], values[2]);
}

}  // namespace

bool FacingTaskCommon::pure_axis_index(
  const Eigen::Vector3d & axis, int & index, double & sign, std::string & message)
{
  facing::PureAxis out;
  if (!facing::pureAxis(axis, out, message)) {return false;}
  index = out.index;
  sign = out.sign;
  return true;
}

Eigen::VectorXd FacingTaskCommon::gain_values(
  const std::vector<double> & values, size_t size, double fallback)
{
  Eigen::VectorXd out = Eigen::VectorXd::Constant(static_cast<Eigen::Index>(size), fallback);
  for (size_t i = 0; i < size && i < values.size(); ++i) {
    out(static_cast<Eigen::Index>(i)) = values[i];
  }
  return out;
}

void FacingTaskCommon::restore_goal_reference()
{
  left_reference_axis_ = left_goal_.vector();
  right_reference_axis_ = right_goal_.vector();
  feedforward_.setZero();
}

facing::Reference FacingTaskCommon::reference() const
{
  facing::Reference out;
  out.left_axis = left_reference_axis_;
  out.right_axis = right_reference_axis_;
  out.roll = target_roll_;
  out.distance = target_distance_;
  return out;
}

bool FacingTaskCommon::set_enabled(bool enabled)
{
  feedforward_.setZero();
  const bool activating = enabled && !enabled_;
  const bool result = TaskBaseCommon::set_enabled(enabled);
  clear_latches();
  clear_computation_status();
  // A target received before this activation must not move the arms.
  if (activating) {
    awaiting_target_ = true;
    reference_cutoff_ = steady_now();
  }
  return result;
}

void FacingTaskCommon::reset()
{
  restore_goal_reference();
  clear_latches();
  clear_computation_status();
  awaiting_target_ = true;
  reference_cutoff_ = steady_now();
}

void FacingTaskCommon::configure(
  const std::string & id,
  const std::string & plugin_name,
  const std::map<std::string, rclcpp::Parameter> & parameters,
  const TaskContext & context)
{
  configure_common(id, plugin_name, parameters, context);
  require_right_arm();
  left_frame_ = get_string_param(parameters, "left_frame", context.model->left_tip_frame());
  right_frame_ = get_string_param(parameters, "right_frame", context.model->right_tip_frame());
  const double timeout = get_double_param(parameters, "offset_timeout", 0.5);
  left_offset_.configure(left_frame_, true, get_bool_param(parameters, "use_left_offset", false),
    timeout, context.steady_now);
  right_offset_.configure(right_frame_, true, get_bool_param(parameters, "use_right_offset", false),
    timeout, context.steady_now);
  min_distance_ = get_double_param(parameters, "min_distance", 0.02);

  std::string message;
  const Eigen::Vector3d left_axis = vector_from_values(
    get_double_array_param(parameters, "left_pointing_axis", {0.0, 0.0, 1.0}));
  const Eigen::Vector3d right_axis = vector_from_values(
    get_double_array_param(parameters, "right_pointing_axis", {0.0, 0.0, 1.0}));
  if (!facing::pureAxis(left_axis, left_goal_, message)) {
    throw std::invalid_argument("Task '" + id + "': left_pointing_axis: " + message);
  }
  if (!facing::pureAxis(right_axis, right_goal_, message)) {
    throw std::invalid_argument("Task '" + id + "': right_pointing_axis: " + message);
  }
  restore_goal_reference();
  // The hosts declare feedforward_timeout = 0 for every task. A streamed facing
  // feedforward always expires, so zero selects the default.
  feedforward_timeout_ = get_double_param(parameters, "feedforward_timeout", 0.0);
  if (!std::isfinite(feedforward_timeout_) || feedforward_timeout_ < 0.0) {
    throw std::invalid_argument(
            "Task '" + id + "': feedforward_timeout must be finite and non-negative");
  }
  if (feedforward_timeout_ == 0.0) {feedforward_timeout_ = 0.5;}

  configure_rows(parameters);

  awaiting_target_ = true;
  capture_roll_pending_ = true;
  if (has_parameter(parameters, "roll_angle")) {
    const double roll = get_double_param(parameters, "roll_angle", 0.0);
    if (std::isfinite(roll)) {
      target_roll_ = wrapAngle(roll);
      capture_roll_pending_ = false;
    }
  }
  capture_distance_pending_ = true;
  if (has_parameter(parameters, "distance")) {
    const double distance = get_double_param(parameters, "distance", 0.0);
    if (std::isfinite(distance) && (distance > 0.0 || !requires_positive_distance())) {
      target_distance_ = distance;
      capture_distance_pending_ = false;
    }
  }
  clear_latches();
  clear_computation_status();
  reference_cutoff_ = steady_now();
}

bool FacingTaskCommon::set_offset_option(const std::string & field,
  const rclcpp::Parameter & parameter, std::string & message)
{
  if ((field == "use_left_offset" || field == "use_right_offset") &&
    parameter.get_type() == rclcpp::ParameterType::PARAMETER_BOOL)
  {
    return offset(field == "use_left_offset" ? Side::Left : Side::Right).set_use(
      parameter.as_bool(), message);
  }
  if (field == "offset_timeout" && parameter.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE &&
    left_offset_.set_timeout(parameter.as_double()))
  {
    right_offset_.set_timeout(parameter.as_double());
    message = "Offset timeout changed";
    return true;
  }
  message = "Expected a boolean side switch or a finite non-negative offset_timeout";
  return false;
}

bool FacingTaskCommon::side_state(const KinematicsBackend & backend, Side side,
  FrameState & state, std::string & message) const
{
  if (!backend.read_frame_state(side == Side::Left ? left_frame_ : right_frame_, state)) {
    message = side == Side::Left ? "Left facing frame unavailable" : "Right facing frame unavailable";
    return false;
  }
  if (offset(side).apply(state, message)) {return true;}
  message = (side == Side::Left ? "left: " : "right: ") + message;
  return false;
}

FrameState FacingTaskCommon::side_state(const KinematicsBackend & backend, Side side) const
{
  FrameState state;
  std::string message;
  if (!side_state(backend, side, state, message)) {throw std::runtime_error(message);}
  return state;
}

bool FacingTaskCommon::measured_distance(
  const FrameState & left, const FrameState & right, double & distance) const
{
  distance = (right.pose.translation() - left.pose.translation()).norm();
  return distance >= min_distance_ && distance > 0.0;
}

FacingTaskCommon::Measurement FacingTaskCommon::measure(const KinematicsBackend & backend) const
{
  FrameState left, right;
  std::string message;
  if (!side_state(backend, Side::Left, left, message) ||
    !side_state(backend, Side::Right, right, message)) {return {};}
  return measure(left, right);
}

FacingTaskCommon::Measurement FacingTaskCommon::measure(
  const FrameState & left, const FrameState & right) const
{
  Measurement out;
  out.valid = measured_distance(left, right, out.distance);
  const Eigen::Vector3d delta = right.pose.translation() - left.pose.translation();
  const double r = delta.norm();
  if (r < min_distance_ || r <= 0.0) {
    return out;
  }
  const Eigen::Vector3d d = delta / r;
  const auto roll = facing::rollGeometry(
    d,
    facing::rollReferenceAxis(left.pose.rotation(), left_goal_),
    facing::rollReferenceAxis(right.pose.rotation(), right_goal_));
  out.roll_valid = roll.valid;
  out.roll = roll.roll;
  return out;
}

TaskComputation FacingTaskCommon::update(
  const WholeBodyState &,
  const KinematicsBackend & backend)
{
  auto computation = compute_update(backend);
  last_active_ = computation.active;
  last_status_message_ = computation.status_message;
  const auto copy = [](const Eigen::VectorXd & values, std::vector<double> & target) {
    target.resize(static_cast<size_t>(values.size()));
    if (values.size() > 0) {
      std::copy_n(values.data(), values.size(), target.begin());
    }
  };
  copy(computation.error, last_error_);
  copy(computation.desired_velocity, last_command_);
  return computation;
}

TaskComputation FacingTaskCommon::compute_update(const KinematicsBackend & backend)
{
  TaskComputation computation;
  computation.active = enabled_;
  if (!enabled_) {
    computation.status_message = "disabled";
    return computation;
  }

  auto & left = left_state_;
  auto & right = right_state_;
  if (!side_state(backend, Side::Left, left, computation.status_message) ||
    !side_state(backend, Side::Right, right, computation.status_message))
  {
    clear_latches();
    computation.active = false;
    return computation;
  }
  computation.has_frame_pose = true;
  computation.frame_id = right_frame_;
  computation.frame_pose = left.pose.inverse() * right.pose;
  const Eigen::Vector3d delta = right.pose.translation() - left.pose.translation();
  const double r = delta.norm();
  if (r >= min_distance_ && r > 0.0) {
    const bool left_changed = left_offset_.take_capture_request();
    const bool right_changed = right_offset_.take_capture_request();
    if (left_changed || right_changed) {
      // Capture even when awaiting the first command: a subsequent target must take effect.
      const Eigen::Vector3d direction = delta / r;
      left_reference_axis_ = (left.pose.rotation().transpose() * direction).normalized();
      right_reference_axis_ = (right.pose.rotation().transpose() * -direction).normalized();
      capture_roll_distance(measure(left, right));
      feedforward_.setZero();
      reference_cutoff_ = steady_now();
    }
  }
  if (awaiting_target_ && needs_target()) {
    computation.active = false;
    computation.status_message = "waiting for first target";
    return computation;
  }

  const Eigen::Index cols = left.jacobian.cols();
  if (right.jacobian.cols() != cols || left.jacobian.rows() < 6 || right.jacobian.rows() < 6) {
    clear_latches();
    computation.active = false;
    computation.status_message = "invalid jacobians";
    return computation;
  }
  compute(left, right, computation);
  return computation;
}

facing::Rows FacingTaskCommon::evaluate_rows(const FrameState & left, const FrameState & right)
{
  auto rows = facing::evaluate(
    left.pose, right.pose, left.jacobian, right.jacobian, left_goal_, right_goal_,
    reference(), min_distance_);
  measured_distance_ = rows.distance;
  if (!rows.valid) {return rows;}
  if (rows.roll_valid) {
    measured_roll_ = rows.roll;
    if (capture_roll_pending_) {
      target_roll_ = rows.roll;
      capture_roll_pending_ = false;
      rows.error(4) = 0.0;
    } else {
      rows.error(4) = wrapAngle(target_roll_ - rows.roll);
    }
  } else {
    rows.error(4) = 0.0;
  }
  return rows;
}

bool FacingTaskCommon::resolve_distance_capture(double measured)
{
  if (!capture_distance_pending_) {return false;}
  target_distance_ = measured;
  capture_distance_pending_ = false;
  return true;
}

Eigen::Matrix<double, 6, 1> FacingTaskCommon::feedforward(bool roll_valid)
{
  if (std::chrono::duration<double>(steady_now() - feedforward_time_).count() > feedforward_timeout_) {
    feedforward_.setZero();
  }
  Eigen::Matrix<double, 6, 1> out = feedforward_;
  // An undefined roll is held, so it cannot take a feedforward either.
  if (!roll_valid) {out(4) = 0.0;}
  return out;
}

bool FacingTaskCommon::set_facing_target(
  const msg::FacingTarget & target, std::string & message)
{
  const Eigen::Vector3d left_axis(
    target.left_pointing_axis.x, target.left_pointing_axis.y, target.left_pointing_axis.z);
  const Eigen::Vector3d right_axis(
    target.right_pointing_axis.x, target.right_pointing_axis.y, target.right_pointing_axis.z);
  facing::PureAxis left_goal, right_goal;
  if (!facing::pureAxis(left_axis, left_goal, message)) {
    message = "left_pointing_axis: " + message;
    return false;
  }
  if (!facing::pureAxis(right_axis, right_goal, message)) {
    message = "right_pointing_axis: " + message;
    return false;
  }
  if (!std::isfinite(target.distance) ||
    (requires_positive_distance() && target.distance <= 0.0))
  {
    message = requires_positive_distance() ?
      "distance must be finite and > 0" : "distance must be finite";
    return false;
  }
  if (std::isinf(target.roll_angle)) {
    message = "roll_angle must be finite or NaN (keep current roll)";
    return false;
  }

  left_goal_ = left_goal;
  right_goal_ = right_goal;
  restore_goal_reference();
  target_distance_ = target.distance;
  capture_distance_pending_ = false;
  if (std::isnan(target.roll_angle)) {
    capture_roll_pending_ = true;
  } else {
    target_roll_ = wrapAngle(target.roll_angle);
    capture_roll_pending_ = false;
  }
  awaiting_target_ = false;
  reference_cutoff_ = steady_now();
  message = "Facing target updated";
  return true;
}

bool FacingTaskCommon::set_facing_reference(
  const sura_manipulation_actions::msg::FacingReference & message_in, std::string & message)
{
  ReferenceCommand command;
  if (!validate_facing_reference(message_in, command, message, requires_positive_distance())) {
    return false;
  }
  reference_cutoff_ = steady_now();
  apply_facing_reference(command, reference_cutoff_);
  message = "Facing reference updated";
  return true;
}

bool FacingTaskCommon::validate_facing_reference(
  const sura_manipulation_actions::msg::FacingReference & message_in,
  ReferenceCommand & command, std::string & message, bool positive_distance)
{
  const auto vector = [](const geometry_msgs::msg::Vector3 & value) {
      return Eigen::Vector3d(value.x, value.y, value.z);
    };
  if (!facing::pureAxis(vector(message_in.left_goal_axis), command.left_goal, message) ||
    !facing::pureAxis(vector(message_in.right_goal_axis), command.right_goal, message))
  {return false;}
  auto & next = command.reference;
  next.left_axis = vector(message_in.left_pointing_axis);
  next.right_axis = vector(message_in.right_pointing_axis);
  next.roll = message_in.roll_angle;
  next.distance = message_in.distance;
  auto & rate = command.rate;
  rate.left_axis = vector(message_in.left_pointing_rate);
  rate.right_axis = vector(message_in.right_pointing_rate);
  rate.roll = message_in.roll_rate;
  rate.distance = message_in.distance_rate;
  if (!next.left_axis.allFinite() || !next.right_axis.allFinite() ||
    std::abs(next.left_axis.norm() - 1.0) > 1e-3 || std::abs(next.right_axis.norm() - 1.0) > 1e-3)
  {
    message = "reference pointing axes must be unit vectors";
    return false;
  }
  if (!std::isfinite(next.roll) || !std::isfinite(next.distance) ||
    (positive_distance && next.distance <= 0.0) ||
    !rate.left_axis.allFinite() || !rate.right_axis.allFinite() ||
    !std::isfinite(rate.roll) || !std::isfinite(rate.distance))
  {
    message = positive_distance ?
      "reference roll, distance and rates must be finite, with distance > 0" :
      "reference roll, distance and rates must be finite";
    return false;
  }
  next.left_axis.normalize();
  next.right_axis.normalize();
  return true;
}

void FacingTaskCommon::apply_facing_reference(
  const ReferenceCommand & command, std::chrono::steady_clock::time_point received)
{
  const auto & next = command.reference;
  left_goal_ = command.left_goal;
  right_goal_ = command.right_goal;
  left_reference_axis_ = next.left_axis;
  right_reference_axis_ = next.right_axis;
  target_roll_ = wrapAngle(next.roll);
  target_distance_ = next.distance;
  capture_roll_pending_ = false;
  capture_distance_pending_ = false;
  feedforward_ = enabled_ ?
    facing::feedforwardRows(next, command.rate) : Eigen::Matrix<double, 6, 1>::Zero();
  feedforward_time_ = received;
  awaiting_target_ = false;
}

void FacingTaskCommon::capture_measured_target(const KinematicsBackend & backend)
{
  restore_goal_reference();
  capture_roll_distance(measure(backend));
  reference_cutoff_ = steady_now();
}

void FacingTaskCommon::capture_roll_distance(const Measurement & measured)
{
  if (measured.valid) {
    target_distance_ = measured.distance;
    capture_distance_pending_ = false;
  } else {
    capture_distance_pending_ = true;
  }
  if (measured.roll_valid) {
    target_roll_ = measured.roll;
    capture_roll_pending_ = false;
  } else {
    capture_roll_pending_ = true;
  }
}

void FacingTaskCommon::fill_status(msg::TaskStatus & status) const
{
  TaskBaseCommon::fill_status(status);
  status.target_type = "facing";
  status.active = last_active_;
  if (!last_status_message_.empty()) {
    status.status_message = last_status_message_;
  }
  status.error = last_error_;
  status.command = last_command_;
}

void FacingTaskCommon::clear_computation_status()
{
  last_active_ = false;
  last_status_message_.clear();
  last_error_.clear();
  last_command_.clear();
}

void FacingTaskCommon::fill_target(std::vector<double> & target) const
{
  target.assign({
    left_reference_axis_.x(), left_reference_axis_.y(), left_reference_axis_.z(),
    right_reference_axis_.x(), right_reference_axis_.y(), right_reference_axis_.z(),
    target_roll_, target_distance_});
}

void FacingTaskCommon::append_state(std::ostream & out, bool streamed) const
{
  const auto put = [&out](const auto & value) {out << value << ';';};
  out << left_frame_.size() << ':' << left_frame_ << ';';
  out << right_frame_.size() << ':' << right_frame_ << ';';
  if (!streamed) {
    put(left_goal_.vector().transpose());
    put(right_goal_.vector().transpose());
    put(left_reference_axis_.transpose());
    put(right_reference_axis_.transpose());
  }
  put(feedforward_timeout_);
  if (!streamed) {
    put(target_roll_);
    put(target_distance_);
    put(capture_roll_pending_);
    put(capture_distance_pending_);
    put(awaiting_target_);
  }
  put(min_distance_);
}

}  // namespace task_priority_kinematic_control
