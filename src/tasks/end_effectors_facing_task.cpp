#include "task_priority_kinematic_control/tasks/end_effectors_facing_task.hpp"

#include <pluginlib/class_list_macros.hpp>

#include <sstream>

namespace task_priority_kinematic_control
{

namespace
{

std::vector<double> activation_values_from_parameters(
  const std::map<std::string, rclcpp::Parameter> & parameters)
{
  const auto it = parameters.find("activation");
  if (it == parameters.end()) {
    return {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  }
  if (it->second.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY) {
    const auto values = it->second.as_integer_array();
    return std::vector<double>(values.begin(), values.end());
  }
  if (it->second.get_type() == rclcpp::ParameterType::PARAMETER_BOOL_ARRAY) {
    const auto values = it->second.as_bool_array();
    std::vector<double> out;
    out.reserve(values.size());
    for (const bool value : values) {
      out.push_back(value ? 1.0 : 0.0);
    }
    return out;
  }
  return it->second.as_double_array();
}

}  // namespace

void EndEffectorsFacingTask::configure_rows(
  const std::map<std::string, rclcpp::Parameter> & parameters)
{
  gains_ = gain_values(
    get_double_array_param(parameters, "gain", {0.5, 0.5, 0.5, 0.5, 0.5, 0.5}), 6, 1.0);
  const auto activation = activation_values_from_parameters(parameters);
  for (size_t i = 0; i < 6 && i < activation.size(); ++i) {
    activation_(static_cast<Eigen::Index>(i)) = activation[i] != 0.0;
  }
}

void EndEffectorsFacingTask::compute(
  const FrameState & left, const FrameState & right, TaskComputation & computation)
{
  const double r = (right.pose.translation() - left.pose.translation()).norm();
  measured_distance_ = r;
  if (r < min_distance_ || r <= 0.0) {
    computation.active = false;
    computation.status_message = "ee too close";
    return;
  }
  auto rows_now = evaluate_rows(left, right);
  if (resolve_distance_capture(r)) {rows_now.error(5) = 0.0;}
  const Eigen::Matrix<double, 6, 1> full_error = rows_now.error;
  const Eigen::MatrixXd & full_jacobian = rows_now.jacobian;
  const Eigen::Matrix<double, 6, 1> ff = feedforward(rows_now.roll_valid);

  std::vector<Eigen::Index> active_indices;
  active_indices.reserve(6);
  for (Eigen::Index i = 0; i < 6; ++i) {
    if (activation_(i)) {
      active_indices.push_back(i);
    }
  }
  if (active_indices.empty()) {
    computation.active = false;
    computation.status_message = "no active axes";
    return;
  }

  const auto rows = static_cast<Eigen::Index>(active_indices.size());
  const Eigen::Index cols = left.jacobian.cols();
  computation.error = Eigen::VectorXd::Zero(rows);
  computation.feedforward = Eigen::VectorXd::Zero(rows);
  computation.desired_velocity = Eigen::VectorXd::Zero(rows);
  computation.jacobian = Eigen::MatrixXd::Zero(rows, cols);
  for (Eigen::Index row = 0; row < rows; ++row) {
    const Eigen::Index source_row = active_indices[static_cast<size_t>(row)];
    computation.error(row) = full_error(source_row);
    computation.feedforward(row) = ff(source_row);
    computation.desired_velocity(row) = ff(source_row) + gains_(source_row) * full_error(source_row);
    computation.jacobian.row(row) = full_jacobian.row(source_row);
  }

  std::ostringstream status;
  status.setf(std::ios::fixed);
  status.precision(3);
  status << "tracking roll=" << measured_roll_ << (rows_now.roll_valid ? "" : "(undefined)")
         << " distance=" << r;
  computation.status_message = status.str();
}

bool EndEffectorsFacingTask::set_gain(const std::vector<double> & gain, std::string & message)
{
  if (gain.size() != 6) {
    message = "Facing gain must contain 6 values";
    return false;
  }
  for (size_t i = 0; i < gain.size(); ++i) {
    if (gain[i] < 0.0) {
      message = "Facing gain values must be non-negative";
      return false;
    }
  }
  for (size_t i = 0; i < gain.size(); ++i) {
    gains_(static_cast<Eigen::Index>(i)) = gain[i];
  }
  message = "Facing gain updated";
  return true;
}

void EndEffectorsFacingTask::append_state(std::ostream & out, bool streamed) const
{
  FacingTaskCommon::append_state(out, streamed);
  out << gains_.transpose() << ';' << activation_.transpose() << ';';
}

}  // namespace task_priority_kinematic_control

PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::EndEffectorsFacingTask,
  task_priority_kinematic_control::TaskBase)
