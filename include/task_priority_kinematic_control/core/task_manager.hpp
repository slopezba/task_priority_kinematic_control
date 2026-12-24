#pragma once

#include "task_priority_kinematic_control/core/common.hpp"
#include "task_priority_kinematic_control/tasks/task_base.hpp"

#include "task_priority_kinematic_control/msg/task_status.hpp"
#include "sura_manipulation_actions/msg/facing_reference.hpp"
#include "task_priority_kinematic_control/msg/facing_target.hpp"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/logger.hpp>
#include <rclcpp/node_interfaces/node_parameters_interface.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <map>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace task_priority_kinematic_control
{

class TaskManager
{
public:
  TaskManager(
    const rclcpp::node_interfaces::NodeParametersInterface::SharedPtr & parameters_interface,
    const rclcpp::Logger & logger);

  void configure(const TaskContext & context);
  using MutationGuard = std::function<bool(const std::string &, std::string &)>;
  void set_mutation_guard(MutationGuard guard) {mutation_guard_ = std::move(guard);}
  bool allow_mutation(const std::string & id, std::string & message) const
  {return !mutation_guard_ || mutation_guard_(id, message);}

  std::vector<TaskComputation> update_all(
    const WholeBodyState & state,
    const KinematicsBackend & backend);

  const std::vector<TaskComputation> & update_all_into(
    const WholeBodyState & state, const KinematicsBackend & backend);
  void finalize_command(WholeBodyCommand & command, int64_t timestamp_ns);
  // The real host and offline checker share these task update/finalization steps.
  static void update_tasks_into(const std::vector<std::shared_ptr<TaskBase>> & tasks,
    std::vector<TaskComputation> & computations, const WholeBodyState & state,
    const KinematicsBackend & backend);
  static void finalize_tasks_command(const std::vector<std::shared_ptr<TaskBase>> & tasks,
    const std::vector<TaskComputation> & computations, const WholeBodyModel & model,
    WholeBodyCommand & command, int64_t timestamp_ns);
  bool arm_motion_stopped() const;
  bool collision_clearance_safe() const;
  const std::vector<TaskComputation> & computations() const {return computations_;}

  bool set_task_pose_feedforward_option(const std::string & task_id, const std::string & field,
    const rclcpp::Parameter & parameter, std::string & message);
  bool set_task_tracking_option(const std::string & task_id, const std::string & field,
    const rclcpp::Parameter & parameter, std::string & message);
  bool set_task_enabled(const std::string & task_id, bool enabled, std::string & message);
  bool set_task_pose_goal(
    const std::string & task_id,
    const geometry_msgs::msg::PoseStamped & goal,
    std::string & message);
  bool set_task_joint_target(
    const std::string & task_id,
    const std::vector<double> & target,
    std::string & message);
  bool set_task_facing_reference(
    const std::string & task_id,
    const sura_manipulation_actions::msg::FacingReference & reference,
    std::string & message);
  bool set_task_facing_target(
    const std::string & task_id,
    const msg::FacingTarget & target,
    std::string & message);
  bool set_task_joint_trajectory(
    const std::string & task_id,
    const trajectory_msgs::msg::JointTrajectory & trajectory,
    std::string & message);
  bool cancel_task_joint_trajectory(const std::string & task_id, std::string & message);
  JointTrajectoryTaskStatus get_task_joint_trajectory_status(const std::string & task_id) const;
  bool set_task_gain(
    const std::string & task_id,
    const std::vector<double> & gain,
    std::string & message);
  bool set_task_gain_scalar(
    const std::string & task_id,
    double gain,
    std::string & message);
  bool set_task_joint_activation(
    const std::string & task_id,
    const std::vector<bool> & activation,
    std::string & message);
  void disable_all_tasks();
  bool reorder_tasks(const std::vector<std::string> & ordered_ids, std::string & message);

  std::vector<msg::TaskStatus> get_task_statuses() const;
  // Writes over the statuses of an earlier cycle, without requesting memory again.
  void fill_task_statuses(std::vector<msg::TaskStatus> & statuses) const;
  const std::vector<std::shared_ptr<TaskBase>> & tasks() const;
  void reset();

private:
  std::map<std::string, rclcpp::Parameter> parameters_for_task(const std::string & task_id) const;

  rclcpp::node_interfaces::NodeParametersInterface::SharedPtr parameters_interface_;
  rclcpp::Logger logger_;
  pluginlib::ClassLoader<TaskBase> loader_;
  std::vector<std::shared_ptr<TaskBase>> tasks_;
  std::map<std::string, std::string> unavailable_tasks_;
  std::vector<TaskComputation> computations_;
  std::shared_ptr<WholeBodyModel> model_;
  MutationGuard mutation_guard_;
};

}  // namespace task_priority_kinematic_control
