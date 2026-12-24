#pragma once

#include "task_priority_kinematic_control/core/common.hpp"
#include "task_priority_kinematic_control/core/whole_body_model.hpp"
#include "task_priority_kinematic_control/kinematics/kinematics_backend.hpp"
#include "task_priority_kinematic_control/msg/task_status.hpp"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/parameter.hpp>
#include <rclcpp/clock.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <map>
#include <chrono>
#include <functional>
#include <memory>
#include <string>

namespace task_priority_kinematic_control
{

struct TaskContext
{
  std::shared_ptr<WholeBodyModel> model;
  // Initialization access only; never keep a plugin alive beyond its host loader.
  std::weak_ptr<KinematicsBackend> backend = {};
  rclcpp::Clock::SharedPtr clock = {};
  // Offline snapshots replace wall time with the simulated monotonic clock.
  std::function<std::chrono::steady_clock::time_point()> steady_now = {};
};

class UnavailableTaskResource : public std::invalid_argument
{
public:
  using std::invalid_argument::invalid_argument;
};

class TaskBase
{
public:
  virtual ~TaskBase() = default;

  virtual void configure(
    const std::string & id,
    const std::string & plugin_name,
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const TaskContext & context) = 0;

  virtual TaskComputation update(
    const WholeBodyState & state,
    const KinematicsBackend & backend) = 0;

  // Compatibility adapters preserve plugins using the original by-value update API.
  virtual void prepare_computation(TaskComputation &) const {}
  virtual void update_into(
    const WholeBodyState & state, const KinematicsBackend & backend, TaskComputation & out)
  {out = update(state, backend);}
  virtual void observe_command(const WholeBodyCommand &, int64_t) {}

  virtual bool set_pose_goal(const geometry_msgs::msg::PoseStamped & goal);
  virtual bool set_joint_target(const std::vector<double> & target, std::string & message);
  virtual bool set_joint_trajectory(
    const trajectory_msgs::msg::JointTrajectory & trajectory,
    std::string & message);
  virtual bool cancel_joint_trajectory(std::string & message);
  virtual JointTrajectoryTaskStatus joint_trajectory_status() const;
  virtual bool set_gain(const std::vector<double> & gain, std::string & message);
  virtual bool set_gain_scalar(double gain, std::string & message);
  virtual bool set_joint_activation(const std::vector<bool> & activation, std::string & message);
  virtual bool set_enabled(bool enabled);
  virtual void reset();
  // The control cycle reports through these. They write over the message of an earlier cycle
  // of the same task, so that its strings and vectors do not request memory again.
  virtual void fill_status(msg::TaskStatus & status) const = 0;
  virtual void fill_target(std::vector<double> & target) const;
  msg::TaskStatus build_status() const
  {
    msg::TaskStatus status;
    fill_status(status);
    return status;
  }
  std::vector<double> current_target() const
  {
    std::vector<double> target;
    fill_target(target);
    return target;
  }

  virtual std::string id() const = 0;
  virtual std::string plugin_name() const = 0;
  virtual std::string group() const = 0;
  virtual uint32_t priority() const = 0;
  virtual void set_priority(uint32_t priority) = 0;
  virtual bool enabled() const = 0;
};

class TaskBaseCommon : public TaskBase
{
  friend class StpikTaskAccess;
public:
  bool set_pose_goal(const geometry_msgs::msg::PoseStamped & goal) override;
  bool set_joint_target(const std::vector<double> & target, std::string & message) override;
  bool set_joint_trajectory(
    const trajectory_msgs::msg::JointTrajectory & trajectory,
    std::string & message) override;
  bool cancel_joint_trajectory(std::string & message) override;
  JointTrajectoryTaskStatus joint_trajectory_status() const override;
  bool set_gain(const std::vector<double> & gain, std::string & message) override;
  bool set_gain_scalar(double gain, std::string & message) override;
  bool set_joint_activation(const std::vector<bool> & activation, std::string & message) override;
  bool set_enabled(bool enabled) override;
  void reset() override;
  void fill_status(msg::TaskStatus & status) const override;

  std::string id() const override;
  std::string plugin_name() const override;
  std::string group() const override;
  uint32_t priority() const override;
  void set_priority(uint32_t priority) override;
  bool enabled() const override;

protected:
  std::chrono::steady_clock::time_point steady_now() const
  {return context_.steady_now ? context_.steady_now() : std::chrono::steady_clock::now();}

  void configure_common(
    const std::string & id,
    const std::string & plugin_name,
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const TaskContext & context);

  void require_right_arm() const;
  void validate_single_arm_frame(const std::string & frame) const;
  void validate_single_arm_joints(const std::vector<std::string> & joints) const;

  Eigen::VectorXd gain_vector(size_t expected_size, double default_gain) const;
  std::string get_string_param(
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const std::string & name,
    const std::string & default_value) const;
  double get_double_param(
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const std::string & name,
    double default_value) const;
  bool get_bool_param(
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const std::string & name,
    bool default_value) const;
  std::vector<double> get_double_array_param(
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const std::string & name,
    const std::vector<double> & default_value) const;
  std::vector<std::string> get_string_array_param(
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const std::string & name,
    const std::vector<std::string> & default_value) const;

  std::string id_;
  std::string plugin_name_;
  std::string group_ = "default";
  uint32_t priority_ = 0;
  bool enabled_ = true;
  geometry_msgs::msg::PoseStamped pose_goal_;
  bool has_pose_goal_ = false;
  TaskContext context_;
};

}  // namespace task_priority_kinematic_control
