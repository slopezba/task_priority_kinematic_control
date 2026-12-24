#include "task_priority_kinematic_control/tasks/end_effector_position_task.hpp"

#include <pluginlib/class_list_macros.hpp>

namespace task_priority_kinematic_control
{

void EndEffectorPositionTask::configure(
  const std::string & id,
  const std::string & plugin_name,
  const std::map<std::string, rclcpp::Parameter> & parameters,
  const TaskContext & context)
{
  configure_common(id, plugin_name, parameters, context);
  configure_pose_feedforward(parameters);
  frame_id_ = get_string_param(parameters, "frame_id", context.model->left_tip_frame());
  if (frame_id_.empty()) {frame_id_ = context.model->left_tip_frame();}
  validate_single_arm_frame(frame_id_);
  configure_offset(parameters, frame_id_, true);
  const auto gains = get_double_array_param(parameters, "gain", {1.0, 1.0, 1.0});
  for (size_t i = 0; i < 3 && i < gains.size(); ++i) {
    gains_(static_cast<Eigen::Index>(i)) = gains[i];
  }
  const auto goal = get_double_array_param(parameters, "default_goal", {0.0, 0.0, 0.0});
  for (size_t i = 0; i < 3 && i < goal.size(); ++i) {
    default_goal_(static_cast<Eigen::Index>(i)) = goal[i];
  }
}

void EndEffectorPositionTask::update_into(
  const WholeBodyState &,
  const KinematicsBackend & backend, TaskComputation & computation)
{
  computation.restart();
  computation.active = enabled_;
  if (!enabled_) {
    computation.status_message = "disabled";
    computation.clear_rows();
    return;
  }

  auto & frame = frame_;
  if (!backend.read_frame_state(frame_id_, frame)) {
    throw std::runtime_error("Requested frame is not available: " + frame_id_);
  }
  std::string offset_message;
  if (!apply_controlled_offset(frame, offset_message)) {
    computation.active = false;
    computation.status_message = offset_message;
    computation.clear_rows();
    return;
  }
  if (!frame.pose.matrix().allFinite()) {
    computation.active = false;
    computation.status_message = "frame pose unavailable";
    computation.clear_rows();
    return;
  }
  computation.has_frame_pose = true;
  computation.frame_id = frame_id_;
  computation.frame_pose = frame.pose;
  PoseVelocity activation = PoseVelocity::Zero();
  activation.head<3>().setOnes();
  update_pose_target(frame.pose, computation, activation);
  const Eigen::Vector3d target = has_pose_goal_ ?
    Eigen::Vector3d(
      pose_goal_.pose.position.x,
      pose_goal_.pose.position.y,
      pose_goal_.pose.position.z) :
    default_goal_;
  const Eigen::Vector3d current = frame.pose.translation();
  computation.error = target - current;
  computation.desired_velocity =
    computation.feedforward.head<3>() + gains_.asDiagonal() * computation.error;
  computation.jacobian = frame.jacobian.topRows(3);
  computation.status_message = "tracking";
}

bool EndEffectorPositionTask::set_gain(const std::vector<double> & gain, std::string & message)
{
  if (gain.size() != 3) {
    message = "Position gain must contain 3 values";
    return false;
  }
  for (size_t i = 0; i < gain.size(); ++i) {
    if (gain[i] < 0.0) {
      message = "Position gain values must be non-negative";
      return false;
    }
    gains_(static_cast<Eigen::Index>(i)) = gain[i];
  }
  message = "Position gain updated";
  return true;
}

}  // namespace task_priority_kinematic_control

PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::EndEffectorPositionTask,
  task_priority_kinematic_control::TaskBase)
