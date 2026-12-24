#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"

#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace task_priority_kinematic_control
{

namespace
{

constexpr double kDeg = 3.14159265358979323846 / 180.0;

FacingMode parse_mode(const std::string & value, const std::string & id)
{
  if (value.empty() || value == "equality") {return FacingMode::Equality;}
  if (value == "set_based") {return FacingMode::SetBased;}
  throw std::invalid_argument("Task '" + id + "': mode must be 'equality' or 'set_based'");
}

const char * mode_name(FacingMode mode)
{
  return mode == FacingMode::Equality ? "equality" : "set_based";
}

double clamp_abs(double value, double limit)
{
  return limit > 0.0 ? std::clamp(value, -limit, limit) : value;
}

double positive_or(double value, double fallback)
{
  return std::isfinite(value) && value > 0.0 ? value : fallback;
}

bool check_gain(const std::vector<double> & gain, size_t size, std::string & message)
{
  if (gain.size() != size) {
    message = "Gain must contain " + std::to_string(size) + " value(s)";
    return false;
  }
  for (const double value : gain) {
    if (!std::isfinite(value) || value < 0.0) {
      message = "Gain values must be finite and non-negative";
      return false;
    }
  }
  message = "Gain updated";
  return true;
}

std::string fixed(double value)
{
  char text[32];
  const int length = std::snprintf(text, sizeof(text), "%.3f", value);
  return length > 0 && length < static_cast<int>(sizeof(text)) ? std::string(text) : std::to_string(value);
}

std::string & append(std::string & text, const char * label, double value)
{
  return text.append(label).append(fixed(value));
}

// Sizes the rows of a set-based task: fixed, zero while inactive.
void zero_rows(TaskComputation & out, Eigen::Index rows, Eigen::Index cols)
{
  out.structural_zero_rows = true;
  out.error.setZero(rows);
  out.feedforward.setZero(rows);
  out.desired_velocity.setZero(rows);
  out.jacobian.setZero(rows, cols);
}

}  // namespace

// ---------------------------------------------------------------- pointing

void FacingPointingTask::configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters)
{
  mode_ = parse_mode(get_string_param(parameters, "mode", "equality"), id_);
  gains_ = gain_values(get_double_array_param(parameters, "gain", {}), 4, 0.5);
  max_velocity_ = positive_or(get_double_param(parameters, "max_repulsive_velocity", 0.3), 0.3);
  if (mode_ == FacingMode::SetBased) {
    left_band_ = SetBand::from_parameters(
      parameters, SetBand::Sides::Upper, 25.0 * kDeg, 20.0 * kDeg, "Task '" + id_ + "'");
    right_band_ = left_band_;
    angle_jacobian_.setZero(2, context_.model->total_dofs());
  }
}

void FacingPointingTask::compute(
  const FrameState & left, const FrameState & right, TaskComputation & out)
{
  const auto rows = evaluate_rows(left, right);
  if (!rows.valid) {
    clear_latches();
    inactive(out, "ee too close");
    return;
  }
  const Eigen::Index cols = left.jacobian.cols();
  if (mode_ == FacingMode::Equality) {
    const auto ff = feedforward(rows.roll_valid);
    out.error = rows.error.head<4>();
    out.feedforward = ff.head<4>();
    out.desired_velocity = ff.head<4>() + gains_.cwiseProduct(rows.error.head<4>());
    out.jacobian = rows.jacobian.topRows(4);
    append(out.status_message, "tracking left=", rows.left_angle);
    append(out.status_message, " right=", rows.right_angle).append(" rad");
    return;
  }

  zero_rows(out, 4, cols);
  if (angle_jacobian_.cols() != cols) {angle_jacobian_.setZero(2, cols);}
  angles_valid_ = true;
  angles_ << rows.left_angle, rows.right_angle;
  bool any = false;
  const auto side = [&](SetBand & band, Eigen::Index index) {
      const auto row = 2 * index;
      const double angle = angles_(index);
      angle_jacobian_.row(index).setZero();
      if (angle > band.hold_at() && angle > 0.0) {
        angle_jacobian_.row(index).noalias() =
          (-rows.error.segment<2>(row) / angle).transpose() * rows.jacobian.middleRows<2>(row);
      }
      if (!band.update(angle) || angle <= 0.0) {return;}
      any = true;
      // The two rows are the rotation vector (norm = angle) that aligns the axis; scale it so
      // the command brings the angle back to hold_at.
      const double scale = -band.error(angle) / angle;
      for (Eigen::Index i = row; i < row + 2; ++i) {
        out.error(i) = scale * rows.error(i);
        out.desired_velocity(i) = clamp_abs(gains_(i) * out.error(i), max_velocity_);
        out.jacobian.row(i) = rows.jacobian.row(i);
      }
    };
  side(left_band_, 0);
  side(right_band_, 1);
  out.active = any;
  out.status_message = any ? "holding" : "inside_band";
  append(out.status_message, " left=", rows.left_angle);
  append(out.status_message, " right=", rows.right_angle).append(" rad");
}

bool FacingPointingTask::set_gain(const std::vector<double> & gain, std::string & message)
{
  if (!check_gain(gain, 4, message)) {return false;}
  gains_ = Eigen::Vector4d(gain[0], gain[1], gain[2], gain[3]);
  return true;
}

void FacingPointingTask::append_state(std::ostream & out, bool streamed) const
{
  FacingTaskCommon::append_state(out, streamed);
  out << mode_name(mode_) << ';' << gains_.transpose() << ';' << max_velocity_ << ';'
      << left_band_.activate_at() << ';' << left_band_.hold_at() << ';'
      << left_band_.active() << ';' << right_band_.active() << ';';
}

// ---------------------------------------------------------------- roll

void FacingRollTask::configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters)
{
  mode_ = parse_mode(get_string_param(parameters, "mode", "equality"), id_);
  gain_ = gain_values(get_double_array_param(parameters, "gain", {}), 1, 0.5)(0);
  max_velocity_ = positive_or(get_double_param(parameters, "max_repulsive_velocity", 0.3), 0.3);
  const auto read = [&parameters](const std::string & name, double fallback) {
      const auto it = parameters.find(name);
      return it == parameters.end() ? fallback : it->second.as_double();
    };
  align_activate_ = read("align_activate", 20.0 * kDeg);
  align_release_ = read("align_release", 25.0 * kDeg);
  if (!std::isfinite(align_activate_) || !std::isfinite(align_release_) ||
    align_activate_ <= 0.0 || align_release_ < align_activate_)
  {
    throw std::invalid_argument(
            "Task '" + id_ + "': needs 0 < align_activate <= align_release");
  }
  if (mode_ == FacingMode::SetBased) {
    band_ = SetBand::from_parameters(
      parameters, SetBand::Sides::Two, 25.0 * kDeg, 20.0 * kDeg, "Task '" + id_ + "'");
  }
}

void FacingRollTask::compute(
  const FrameState & left, const FrameState & right, TaskComputation & out)
{
  const auto rows = evaluate_rows(left, right);
  if (!rows.valid) {
    clear_latches();
    inactive(out, "ee too close");
    return;
  }
  // The roll is only meaningful while both axes point along the line.
  const double misalignment = std::max(rows.left_angle, rows.right_angle);
  if (!rows.roll_valid || misalignment > align_release_) {
    aligned_ = false;
  } else if (misalignment < align_activate_) {
    aligned_ = true;
  }
  const Eigen::Index cols = left.jacobian.cols();
  if (!aligned_) {
    band_.clear();
    out.active = false;
    append(out.status_message, "waiting for alignment (", misalignment).append(" rad)");
    if (mode_ == FacingMode::SetBased) {
      zero_rows(out, 1, cols);
    } else {
      out.clear_rows();
    }
    return;
  }
  const double error = last_roll_error_ = rows.error(4);
  if (mode_ == FacingMode::Equality) {
    const double ff = feedforward(true)(4);
    out.error.setConstant(1, error);
    out.feedforward.setConstant(1, ff);
    out.desired_velocity.setConstant(1, ff + gain_ * error);
    out.jacobian = rows.jacobian.row(4);
    append(out.status_message, "tracking roll=", rows.roll);
    return;
  }

  zero_rows(out, 1, cols);
  // Deviation from the target, measured - reference.
  const double deviation = -error;
  out.active = band_.update(deviation);
  if (out.active) {
    out.error(0) = band_.error(deviation);
    out.desired_velocity(0) = clamp_abs(gain_ * out.error(0), max_velocity_);
    out.jacobian.row(0) = rows.jacobian.row(4);
  }
  out.status_message = out.active ? "holding" : "inside_band";
  append(out.status_message, " roll=", rows.roll);
  append(out.status_message, " deviation=", deviation);
}

bool FacingRollTask::set_gain(const std::vector<double> & gain, std::string & message)
{
  if (!check_gain(gain, 1, message)) {return false;}
  gain_ = gain[0];
  return true;
}

void FacingRollTask::append_state(std::ostream & out, bool streamed) const
{
  FacingTaskCommon::append_state(out, streamed);
  out << mode_name(mode_) << ';' << gain_ << ';' << max_velocity_ << ';' << align_activate_ << ';'
      << align_release_ << ';' << aligned_ << ';' << band_.activate_at() << ';'
      << band_.hold_at() << ';' << band_.active() << ';' << band_.side() << ';';
}

// ---------------------------------------------------------------- distance

void FacingDistanceTask::configure_rows(
  const std::map<std::string, rclcpp::Parameter> & parameters)
{
  mode_ = parse_mode(get_string_param(parameters, "mode", "equality"), id_);
  const auto measure = get_string_param(parameters, "measure", "");
  if (measure.empty()) {
    measure_ = mode_ == FacingMode::Equality ? Measure::Signed : Measure::Euclidean;
  } else if (measure == "signed") {
    measure_ = Measure::Signed;
  } else if (measure == "euclidean") {
    measure_ = Measure::Euclidean;
  } else {
    throw std::invalid_argument("Task '" + id_ + "': measure must be 'signed' or 'euclidean'");
  }
  gain_ = gain_values(get_double_array_param(parameters, "gain", {}), 1, 0.5)(0);
  max_velocity_ = positive_or(get_double_param(parameters, "max_repulsive_velocity", 0.1), 0.1);
  if (mode_ == FacingMode::SetBased) {
    band_ = SetBand::from_parameters(
      parameters, SetBand::Sides::Upper, 0.40, 0.38, "Task '" + id_ + "'");
  }
}

bool FacingDistanceTask::value(
  const FrameState & left, const FrameState & right, double & out,
  Eigen::RowVectorXd * jacobian) const
{
  const Eigen::Vector3d delta = right.pose.translation() - left.pose.translation();
  const bool jacobians = jacobian && left.jacobian.rows() >= 6 &&
    right.jacobian.rows() >= 6 && left.jacobian.cols() == right.jacobian.cols();
  if (measure_ == Measure::Signed) {
    const Eigen::Vector3d axis = left_axis_world(left);
    out = delta.dot(axis);
    if (jacobians) {
      // d/dt (delta . a) = a^T (v_right - v_left) + (a x delta)^T omega_left.
      const Eigen::Vector3d lever = axis.cross(delta);
      jacobian->resize(left.jacobian.cols());
      for (Eigen::Index i = 0; i < jacobian->size(); ++i) {
        (*jacobian)(i) = axis.dot(right.jacobian.col(i).head<3>() - left.jacobian.col(i).head<3>()) +
          lever.dot(left.jacobian.col(i).segment<3>(3));
      }
    }
    return std::isfinite(out);
  }
  out = delta.norm();
  if (out < min_distance_ || out <= 0.0) {return false;}
  if (jacobians) {
    const Eigen::Vector3d direction = delta / out;
    jacobian->resize(left.jacobian.cols());
    for (Eigen::Index i = 0; i < jacobian->size(); ++i) {
      (*jacobian)(i) =
        direction.dot(right.jacobian.col(i).head<3>() - left.jacobian.col(i).head<3>());
    }
  }
  return true;
}

void FacingDistanceTask::compute(
  const FrameState & left, const FrameState & right, TaskComputation & out)
{
  double distance = 0.0;
  auto & row = row_;
  const Eigen::Index cols = left.jacobian.cols();
  if (!value(left, right, distance, &row)) {
    clear_latches();
    inactive(out, "ee too close");
    if (mode_ == FacingMode::SetBased) {zero_rows(out, 1, cols);}
    return;
  }
  measured_distance_ = distance;
  if (mode_ == FacingMode::Equality) {
    const double error = resolve_distance_capture(distance) ? 0.0 : target_distance_ - distance;
    const double ff = feedforward(true)(5);
    out.error.setConstant(1, error);
    out.feedforward.setConstant(1, ff);
    out.desired_velocity.setConstant(1, ff + gain_ * error);
    out.jacobian = row;
    append(out.status_message, "tracking distance=", distance);
    return;
  }

  zero_rows(out, 1, cols);
  out.active = band_.update(distance);
  if (out.active) {
    out.error(0) = band_.error(distance);
    out.desired_velocity(0) = clamp_abs(gain_ * out.error(0), max_velocity_);
    out.jacobian.row(0) = row;
  }
  out.status_message = band_.beyond_limit(distance) ? "beyond_limit" :
    (out.active ? "holding" : "inside_band");
  append(out.status_message, " distance=", distance);
}

bool FacingDistanceTask::set_gain(const std::vector<double> & gain, std::string & message)
{
  if (!check_gain(gain, 1, message)) {return false;}
  gain_ = gain[0];
  return true;
}

void FacingDistanceTask::append_state(std::ostream & out, bool streamed) const
{
  FacingTaskCommon::append_state(out, streamed);
  out << mode_name(mode_) << ';' << (measure_ == Measure::Signed ? "signed" : "euclidean") << ';'
      << gain_ << ';' << max_velocity_ << ';' << band_.activate_at() << ';' << band_.hold_at()
      << ';' << band_.limit() << ';' << band_.active() << ';';
}

}  // namespace task_priority_kinematic_control

PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::FacingPointingTask,
  task_priority_kinematic_control::TaskBase)
PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::FacingRollTask,
  task_priority_kinematic_control::TaskBase)
PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::FacingDistanceTask,
  task_priority_kinematic_control::TaskBase)
