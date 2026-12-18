#include "task_priority_kinematic_control/core/task_priority_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "pluginlib/class_list_macros.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"
#include "lifecycle_msgs/msg/state.hpp"

namespace task_priority_kinematic_control
{

namespace
{

const char * base_dof_name(int dof)
{
  switch (dof) {
    case 0:
      return "base.linear.x";
    case 1:
      return "base.linear.y";
    case 2:
      return "base.linear.z";
    case 3:
      return "base.angular.x";
    case 4:
      return "base.angular.y";
    case 5:
      return "base.angular.z";
    default:
      return "base.unknown";
  }
}

template<typename T>
void auto_declare_if_missing(controller_interface::ControllerInterface * controller,
  const std::string & name, const T & default_value)
{
  if (!controller->get_node()->has_parameter(name)) {
    controller->get_node()->declare_parameter<T>(name, default_value);
  }
}

SolverMethod parse_solver_method(const std::string & name)
{
  if (name == "pinv") {
    return SolverMethod::kPinv;
  }
  if (name == "svd") {
    return SolverMethod::kSvd;
  }
  return SolverMethod::kDls;
}

bool is_known_solver_method(const std::string & name)
{
  return name == "dls" || name == "pinv" || name == "svd";
}

std::string solver_method_name(SolverMethod method)
{
  switch (method) {
    case SolverMethod::kPinv:
      return "pinv";
    case SolverMethod::kSvd:
      return "svd";
    case SolverMethod::kDls:
    default:
      return "dls";
  }
}

geometry_msgs::msg::Pose pose_msg_from_isometry(const Eigen::Isometry3d & pose)
{
  geometry_msgs::msg::Pose msg;
  msg.position.x = pose.translation().x();
  msg.position.y = pose.translation().y();
  msg.position.z = pose.translation().z();
  const Eigen::Quaterniond q(pose.rotation());
  msg.orientation.x = q.x();
  msg.orientation.y = q.y();
  msg.orientation.z = q.z();
  msg.orientation.w = q.w();
  return msg;
}

std::vector<double> vector_from_eigen(const Eigen::VectorXd & vector)
{
  std::vector<double> out(static_cast<size_t>(vector.size()), 0.0);
  for (Eigen::Index i = 0; i < vector.size(); ++i) {
    out[static_cast<size_t>(i)] = vector(i);
  }
  return out;
}

bool split_task_parameter_name(
  const std::string & name,
  std::string & task_id,
  std::string & field)
{
  const std::string prefix = "tasks.";
  if (name.rfind(prefix, 0) != 0) {
    return false;
  }

  const auto field_separator = name.rfind('.');
  if (field_separator == std::string::npos || field_separator <= prefix.size()) {
    return false;
  }

  task_id = name.substr(prefix.size(), field_separator - prefix.size());
  field = name.substr(field_separator + 1);
  return !task_id.empty() && !field.empty();
}

bool values_are_non_negative(const std::vector<double> & values)
{
  return std::all_of(values.begin(), values.end(), [](double value) {
    return value >= 0.0;
  });
}

class ParameterUpdateGuard
{
public:
  explicit ParameterUpdateGuard(std::atomic_bool & pending)
  : pending_(pending)
  {
    pending_.store(true, std::memory_order_release);
  }

  ~ParameterUpdateGuard()
  {
    pending_.store(false, std::memory_order_release);
  }

private:
  std::atomic_bool & pending_;
};

std::vector<int> parse_active_base_dofs(
  const std::vector<int64_t> & param_values,
  const rclcpp::Logger & logger)
{
  std::ostringstream values_stream;
  values_stream << "[";

  std::vector<int> parsed_values;
  parsed_values.reserve(param_values.size());
  for (size_t i = 0; i < param_values.size(); ++i) {
    const auto value = param_values[i];
    if (i > 0) {
      values_stream << ", ";
    }
    values_stream << value;

    if (value < 0 || value > 5) {
      throw std::runtime_error(
        "Invalid active_base_dofs parameter. Expected values in [0, 5], got " +
        std::to_string(value) + " at index " + std::to_string(i));
    }
    parsed_values.push_back(static_cast<int>(value));
  }

  values_stream << "]";
  RCLCPP_INFO(
    logger,
    "Raw active_base_dofs parameter: %s",
    values_stream.str().c_str());

  return parsed_values;
}

bool validate_positive_vector_parameter(
  const std::string & name,
  const std::vector<double> & values,
  size_t expected_size,
  std::string & reason)
{
  if (values.size() != expected_size) {
    reason = name + " must contain " + std::to_string(expected_size) +
      " values, got " + std::to_string(values.size());
    return false;
  }
  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i] <= 0.0 || !std::isfinite(values[i])) {
      reason = name + " values must be finite and positive; invalid value at index " +
        std::to_string(i);
      return false;
    }
  }
  return true;
}

Eigen::VectorXd eigen_vector_from_std(const std::vector<double> & values)
{
  Eigen::VectorXd vector(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    vector(static_cast<Eigen::Index>(i)) = values[i];
  }
  return vector;
}

void append_joint_velocity_interfaces(
  const controller_interface::ControllerInterface * controller,
  const std::string & parameter_name,
  std::vector<std::string> & interface_names)
{
  if (!controller->get_node()->has_parameter(parameter_name)) {
    return;
  }

  std::vector<std::string> joints;
  if (!controller->get_node()->get_parameter(parameter_name, joints)) {
    return;
  }

  for (const auto & joint : joints) {
    if (joint.empty()) {
      RCLCPP_WARN(
        controller->get_node()->get_logger(),
        "Ignoring empty joint name in '%s'",
        parameter_name.c_str());
      continue;
    }

    std::string interface_name;
    interface_name.reserve(joint.size() + std::string("/velocity").size());
    interface_name = joint;
    interface_name += "/velocity";
    interface_names.push_back(interface_name);
  }
}

void append_joint_state_interfaces(
  const controller_interface::ControllerInterface * controller,
  const std::string & parameter_name,
  const std::string & interface_type,
  std::vector<std::string> & interface_names)
{
  if (!controller->get_node()->has_parameter(parameter_name)) {
    return;
  }

  std::vector<std::string> joints;
  if (!controller->get_node()->get_parameter(parameter_name, joints)) {
    return;
  }

  for (const auto & joint : joints) {
    if (joint.empty()) {
      RCLCPP_WARN(
        controller->get_node()->get_logger(),
        "Ignoring empty joint name in '%s'",
        parameter_name.c_str());
      continue;
    }

    interface_names.push_back(joint + "/" + interface_type);
  }
}

}  // namespace

controller_interface::CallbackReturn TaskPriorityController::on_init()
{
  try {
    auto_declare_if_missing(this, "backend_plugin",
      std::string("task_priority_kinematic_control/KDLKinematicsBackend"));
    auto_declare_if_missing(this, "robot_description", std::string(""));
    auto_declare_if_missing(this, "robot_description_source_node",
      std::string("/robot_state_publisher"));
    auto_declare_if_missing(this, "robot_description_wait_timeout_sec", 3.0);
    auto_declare_if_missing(this, "world_frame", std::string("world_ned"));
    auto_declare_if_missing(this, "base_frame", std::string("cirtesub/base_link"));
    auto_declare_if_missing(this, "left_tip_frame", std::string("cirtesub/alpha_left/ee_base_link"));
    auto_declare_if_missing(this, "right_tip_frame", std::string("cirtesub/alpha_right/ee_base_link"));
    auto_declare_if_missing(this, "left_arm_joints", std::vector<std::string>{});
    auto_declare_if_missing(this, "right_arm_joints", std::vector<std::string>{});
    auto_declare_if_missing(this, "active_base_dofs", std::vector<int64_t>{0, 1, 2, 3, 4, 5});
    auto_declare_if_missing(this, "solver_method", std::string("dls"));
    auto_declare_if_missing(this, "dls_lambda", 0.05);
    auto_declare_if_missing(this, "dof_weights", std::vector<double>{});
    auto_declare_if_missing(this, "velocity_limits", std::vector<double>{});
    auto_declare_if_missing(this, "navigator_topic", std::string("/cirtesub/navigator/navigation"));
    auto_declare_if_missing(this, "body_velocity_controller_name", std::string("body_velocity"));
    auto_declare_if_missing(this, "base_command_mode", std::string("interfaces"));
    auto_declare_if_missing(this, "base_command_topic", std::string("/cirtesub/controller/body_velocity/setpoint"));
    auto_declare_if_missing(this, "navigator_timeout", 0.0);
    auto_declare_if_missing(this, "task_ids", std::vector<std::string>{});
    CartesianExecutionIO::declare_parameters(get_node().get());
    StpikCheckIO::declare_parameters(get_node().get());
    declare_task_parameters();
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(get_node()->get_logger(), "Exception in on_init: %s", ex.what());
    return controller_interface::CallbackReturn::ERROR;
  }

  return controller_interface::CallbackReturn::SUCCESS;
}

void TaskPriorityController::declare_task_parameters()
{
  const auto task_ids = get_node()->get_parameter("task_ids").as_string_array();
  for (const auto & task_id : task_ids) {
    const std::string prefix = "tasks." + task_id + ".";
    auto_declare_if_missing(this, prefix + "plugin", std::string(""));
    const bool stabilize_limits = get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/StabilizeLimitsTask";
    auto_declare_if_missing(this, prefix + "enabled", true);
    auto_declare_if_missing(this, prefix + "auto_update_target_pose", true);
    auto_declare_if_missing(this, prefix + "use_offset", false);
    if (is_facing_plugin(get_node()->get_parameter(prefix + "plugin").as_string())) {
      auto_declare_if_missing(this, prefix + "use_left_offset", false);
      auto_declare_if_missing(this, prefix + "use_right_offset", false);
    }
    auto_declare_if_missing(this, prefix + "offset_timeout", 0.5);
    auto_declare_if_missing(this, prefix + "roll_pitch_control", false);
    auto_declare_if_missing(this, prefix + "allow_roll_pitch", false);
    auto_declare_if_missing(this, prefix + "feedforward_timeout", 0.0);
    auto_declare_if_missing(this, prefix + "joint_command_timeout", 0.5);
    auto_declare_if_missing(this, prefix + "feedforward_velocity_threshold", 0.001);
    auto_declare_if_missing(this, prefix + "priority", 0.0);
    auto_declare_if_missing(this, prefix + "group", std::string("default"));
    auto_declare_if_missing(this, prefix + "frame_id", std::string(""));
    auto_declare_if_missing(this, prefix + "gain", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "lower_limits", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "upper_limits", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "margin", 0.1);
    auto_declare_if_missing(this, prefix + "alpha", stabilize_limits ? 0.06981317 : 0.1);
    auto_declare_if_missing(this, prefix + "delta", stabilize_limits ? 0.13962634 : 0.15);
    auto_declare_if_missing(this, prefix + "eps", 1e-4);
    auto_declare_if_missing(this, prefix + "gain_scalar",
      stabilize_limits ? 2.0 :
      (get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/SelfCollisionAvoidanceTask" ? 1.0 : 0.5));
    auto_declare_if_missing(this, prefix + "safe_distance", 0.05);
    auto_declare_if_missing(this, prefix + "activation_distance", 0.12);
    auto_declare_if_missing(this, prefix + "max_repulsive_velocity", stabilize_limits ? 0.3 : 0.08);
    if (get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/SelfCollisionAvoidanceTask") {
      declare_collision_parameters(get_node()->get_node_parameters_interface(), prefix);
    } else if (get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/JointLimitsTask") {
      declare_joint_limits_marker_parameters(get_node()->get_node_parameters_interface(), prefix);
    } else if (stabilize_limits || get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/FramePoseLimitsTask") {
      // Same debug/publish_marker_rate parameters for the frame pose limits markers.
      declare_stabilize_limits_debug_parameters(get_node()->get_node_parameters_interface(), prefix);
    } else if (get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/FramePositionNormLimitsTask" ||
      get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/FrameOrientationNormLimitsTask")
    {
      declare_stabilize_limits_debug_parameters(get_node()->get_node_parameters_interface(), prefix);
      auto_declare_if_missing(this, prefix + "always_active", false);
    } else if (get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/ArmManipulabilityTask")
    {
      declare_stabilize_limits_debug_parameters(get_node()->get_node_parameters_interface(), prefix);
    }
    auto_declare_if_missing(this, prefix + "joint_names", std::vector<std::string>{});
    auto_declare_if_missing(this, prefix + "sync_tasks", std::vector<std::string>{});
    auto_declare_if_missing(this, prefix + "target", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "activation", std::vector<int64_t>{});
    // FramePoseLimitsTask: 6-DoF axis mask and per-axis set-based bounds.
    auto_declare_if_missing(this, prefix + "axes", std::vector<bool>{});
    auto_declare_if_missing(this, prefix + "threshold", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "activation_margin", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "release_margin", std::vector<double>{});
    if (get_node()->get_parameter(prefix + "plugin").as_string() ==
      "task_priority_kinematic_control/FramePositionNormLimitsTask")
    {
      auto_declare_if_missing(this, prefix + "hold_margin", std::vector<double>{});
    }
    auto_declare_if_missing(this, prefix + "target_yaw", 0.0);
    auto_declare_if_missing(this, prefix + "goal_tolerance", std::vector<double>{});
    auto_declare_if_missing(this, prefix + "trajectory_timeout", 0.5);
    auto_declare_if_missing(this, prefix + "hold_last_point", true);
    auto_declare_if_missing(this, prefix + "interpolation_method", std::string("linear"));
    auto_declare_if_missing(this, prefix + "relative_pose_tolerance", 1.0e-4);
    auto_declare_if_missing(this, prefix + "planning_timeout", 5.0);
    auto_declare_if_missing(this, prefix + "move_gain", 0.8);
    auto_declare_if_missing(this, prefix + "move_goal_tolerance", 0.04);
    auto_declare_if_missing(this, prefix + "blend_duration", 2.0);
    auto_declare_if_missing(this, prefix + "max_joint_velocity", 0.25);
    auto_declare_if_missing(this, prefix + "min_sigma", 0.03);
    auto_declare_if_missing(this, prefix + "min_joint_margin", 0.02);
    auto_declare_if_missing(this, prefix + "min_collision_margin", 0.04);
    auto_declare_if_missing(this, prefix + "nullspace_probe_radius", 0.12);
    auto_declare_if_missing(this, prefix + "nullspace_probe_steps", 5.0);
    auto_declare_if_missing(this, prefix + "reprojection_iterations", 20.0);
    auto_declare_if_missing(this, prefix + "reprojection_tolerance", 1.0e-4);
    auto_declare_if_missing(this, prefix + "preferred_joint_margin", 0.08);
    auto_declare_if_missing(this, prefix + "debug", false);
    auto_declare_if_missing(this, prefix + "fallback_to_servo_on_plan_failure", true);
    auto_declare_if_missing(this, prefix + "global_search.enabled", false);
    auto_declare_if_missing(this, prefix + "global_search.random_starts", 128.0);
    auto_declare_if_missing(this, prefix + "global_search.local_perturbation_starts", 12.0);
    auto_declare_if_missing(this, prefix + "global_search.seed", 7.0);
    auto_declare_if_missing(this, prefix + "global_search.projection_iterations", 20.0);
    auto_declare_if_missing(this, prefix + "global_search.projection_tolerance", 1.0e-4);
    auto_declare_if_missing(this, prefix + "global_search.solution_tolerance", 5.0e-4);
    auto_declare_if_missing(this, prefix + "global_search.explore_threshold", 1.0e-4);
    auto_declare_if_missing(this, prefix + "global_search.deduplicate_radius", 0.004);
    auto_declare_if_missing(this, prefix + "global_search.connect_radius", 1.25);
    auto_declare_if_missing(this, prefix + "global_search.max_edge_projection_distance", 0.08);
    auto_declare_if_missing(this, prefix + "global_search.max_edge_neighbors", 2.0);
    auto_declare_if_missing(this, prefix + "global_search.path_check_steps", 2.0);
    auto_declare_if_missing(this, prefix + "global_search.max_components_to_plan", 2.0);
    auto_declare_if_missing(this, prefix + "global_search.polar_angular_samples", 8.0);
    auto_declare_if_missing(this, prefix + "global_search.polar_radial_step", 0.06);
    auto_declare_if_missing(this, prefix + "global_search.polar_max_radius", 0.36);
    auto_declare_if_missing(this, prefix + "global_search.max_charts_per_component", 3.0);
    auto_declare_if_missing(this, prefix + "global_search.max_projector_change", 0.35);
    auto_declare_if_missing(this, prefix + "global_search.atlas_max_charts_per_seed", 3.0);
    auto_declare_if_missing(this, prefix + "global_search.atlas_max_total_charts", 160.0);
    auto_declare_if_missing(this, prefix + "global_search.atlas_step", 0.08);
    auto_declare_if_missing(this, prefix + "global_search.atlas_neighbor_radius", 0.12);
    auto_declare_if_missing(this, prefix + "global_search.projection_trace.enabled", true);
    auto_declare_if_missing(this, prefix + "global_search.projection_trace.seed_index", 0.0);
    auto_declare_if_missing(
      this,
      prefix + "global_search.debug_dump_path",
      std::string("/tmp/end_effector_plan_relative_pose_manifold_debug.txt"));
    auto_declare_if_missing(this, prefix + "external_planner.enabled", false);
    auto_declare_if_missing(
      this,
      prefix + "external_planner.action_name",
      std::string("/cirtesub/manipulation/plan_bimanual_joint_trajectory"));
    auto_declare_if_missing(this, prefix + "external_planner.wait_timeout", 1.0);
    auto_declare_if_missing(this, prefix + "external_planner.result_timeout", 5.0);
    auto_declare_if_missing(this, prefix + "external_planner.goal_tolerance", 0.02);
  }
}

controller_interface::InterfaceConfiguration
TaskPriorityController::command_interface_configuration() const
{
  const std::string body_velocity_name = get_node()->has_parameter("body_velocity_controller_name") ?
    get_node()->get_parameter("body_velocity_controller_name").as_string() :
    std::string("body_velocity");
  std::vector<std::string> names;
  if (get_node()->get_parameter("base_command_mode").as_string() == "interfaces") {
    names = {
    body_velocity_name + "/linear.x",
    body_velocity_name + "/linear.y",
    body_velocity_name + "/linear.z",
    body_velocity_name + "/angular.x",
    body_velocity_name + "/angular.y",
    body_velocity_name + "/angular.z"
    };
  }

  try {
    append_joint_velocity_interfaces(this, "left_arm_joints", names);
    append_joint_velocity_interfaces(this, "right_arm_joints", names);
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(
      get_node()->get_logger(),
      "Failed to build TaskPriorityController command interface list: %s",
      ex.what());
  }

  return {
    controller_interface::interface_configuration_type::INDIVIDUAL,
    names
  };
}

controller_interface::InterfaceConfiguration
TaskPriorityController::state_interface_configuration() const
{
  std::vector<std::string> names;
  append_joint_state_interfaces(this, "left_arm_joints", "position", names);
  append_joint_state_interfaces(this, "right_arm_joints", "position", names);
  append_joint_state_interfaces(this, "left_arm_joints", "velocity", names);
  append_joint_state_interfaces(this, "right_arm_joints", "velocity", names);

  return {
    controller_interface::interface_configuration_type::INDIVIDUAL,
    names
  };
}

controller_interface::CallbackReturn TaskPriorityController::on_configure(
  const rclcpp_lifecycle::State &)
{
  {
    std::scoped_lock lock(task_mutex_);
    pose_task_io_.set_active(false);
    facing_reference_io_.set_active(false);
    manual_task_io_.set_active(false);
  }
  const auto base_mode = get_node()->get_parameter("base_command_mode").as_string();
  if (base_mode != "interfaces" && base_mode != "topic") {
    RCLCPP_ERROR(get_node()->get_logger(), "base_command_mode must be interfaces or topic");
    return controller_interface::CallbackReturn::ERROR;
  }
  base_command_via_topic_ = base_mode == "topic";
  navigator_timeout_ = get_node()->get_parameter("navigator_timeout").as_double();
  if (!std::isfinite(navigator_timeout_) || navigator_timeout_ < 0.0) {
    return controller_interface::CallbackReturn::ERROR;
  }
  base_command_rt_pub_.reset();
  base_command_pub_.reset();
  if (base_command_via_topic_) {
    base_command_pub_ = get_node()->create_publisher<geometry_msgs::msg::Twist>(
      get_node()->get_parameter("base_command_topic").as_string(), rclcpp::QoS(1));
    base_command_rt_pub_ = std::make_shared<realtime_tools::RealtimePublisher<geometry_msgs::msg::Twist>>(
      base_command_pub_);
  }
  active_pub_ = get_node()->create_publisher<std_msgs::msg::Bool>("~/active", rclcpp::QoS(1).transient_local());
  active_pub_->publish(std_msgs::msg::Bool{});
  navigation_sample_ = NavigationSample{};
  navigator_buffer_.writeFromNonRT(navigation_sample_);
  model_ = std::make_shared<WholeBodyModel>();
  task_manager_ = std::make_unique<TaskManager>(
    get_node()->get_node_parameters_interface(), get_node()->get_logger());
  backend_plugin_name_ = get_node()->get_parameter("backend_plugin").as_string();
  body_velocity_controller_name_ =
    get_node()->get_parameter("body_velocity_controller_name").as_string();
  left_arm_joints_ = get_node()->get_parameter("left_arm_joints").as_string_array();
  right_arm_joints_ = get_node()->get_parameter("right_arm_joints").as_string_array();
  task_ids_ = get_node()->get_parameter("task_ids").as_string_array();

  active_base_dofs_ = parse_active_base_dofs(
    get_node()->get_parameter("active_base_dofs").as_integer_array(),
    get_node()->get_logger());

  configure_model();
  backend_loader_ = std::make_unique<pluginlib::ClassLoader<KinematicsBackend>>(
    "task_priority_kinematic_control", "task_priority_kinematic_control::KinematicsBackend");
  rebuild_backend();
  configure_solver();
  param_callback_handle_ = get_node()->add_on_set_parameters_callback(
    std::bind(&TaskPriorityController::on_parameters_set, this, std::placeholders::_1));
  try {
    refresh_task_manager();
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to configure task hierarchy: %s", ex.what());
    capsule_observer_.reset();
    return controller_interface::CallbackReturn::ERROR;
  }
  RCLCPP_INFO(
    get_node()->get_logger(),
    "TaskPriorityController frames: world='%s' base='%s' left_tip='%s' right_tip='%s'",
    get_node()->get_parameter("world_frame").as_string().c_str(),
    get_node()->get_parameter("base_frame").as_string().c_str(),
    get_node()->get_parameter("left_tip_frame").as_string().c_str(),
    get_node()->get_parameter("right_tip_frame").as_string().c_str());
  {
    std::ostringstream joints_stream;
    joints_stream << "\n  Base DOFs:";
    for (size_t i = 0; i < active_base_dofs_.size(); ++i) {
      joints_stream << "\n    [" << i << "] " << base_dof_name(active_base_dofs_[i]) <<
        " (index " << active_base_dofs_[i] << ")";
    }
    joints_stream << "\n  Arm joints:";
    const auto all_joints = model_->all_joint_names();
    for (size_t i = 0; i < all_joints.size(); ++i) {
      joints_stream << "\n    [" << (active_base_dofs_.size() + i) << "] " << all_joints[i];
    }
    RCLCPP_INFO(
      get_node()->get_logger(),
      "TaskPriorityController generalized velocity order:%s",
      joints_stream.str().c_str());
  }

  const auto navigator_topic = get_node()->get_parameter("navigator_topic").as_string();
  navigator_sub_ = get_node()->create_subscription<NavigatorMsg>(
    navigator_topic,
    rclcpp::SystemDefaultsQoS(),
    [this](const NavigatorMsg::SharedPtr msg)
    {
      navigator_buffer_.writeFromNonRT(NavigationSample{msg, NavigationSample::Clock::now()});
    });
  configure_external_interfaces();

  RCLCPP_INFO(get_node()->get_logger(), "Configured TaskPriorityController");
  return controller_interface::CallbackReturn::SUCCESS;
}

void TaskPriorityController::configure_model()
{
  model_->configure(
    get_node()->get_parameter("world_frame").as_string(),
    get_node()->get_parameter("base_frame").as_string(),
    get_node()->get_parameter("left_tip_frame").as_string(),
    get_node()->get_parameter("right_tip_frame").as_string(),
    left_arm_joints_,
    right_arm_joints_,
    active_base_dofs_);
}

std::string TaskPriorityController::resolve_robot_description()
{
  const std::string local = get_node()->get_parameter("robot_description").as_string();
  if (!local.empty()) {
    return local;
  }

  const std::string source_node =
    get_node()->get_parameter("robot_description_source_node").as_string();
  const double timeout_sec = std::max(
    0.1, get_node()->get_parameter("robot_description_wait_timeout_sec").as_double());

  remote_param_client_ = std::make_shared<rclcpp::SyncParametersClient>(get_node(), source_node);
  if (!remote_param_client_->wait_for_service(std::chrono::duration<double>(timeout_sec))) {
    throw std::runtime_error(
      "robot_description is empty locally and parameter service for '" + source_node + "' is not available");
  }

  const auto parameters = remote_param_client_->get_parameters({"robot_description"});
  if (parameters.empty()) {
    throw std::runtime_error("Failed to read robot_description from '" + source_node + "'");
  }

  const std::string value = parameters.front().as_string();
  if (value.empty()) {
    throw std::runtime_error("Node '" + source_node + "' returned an empty robot_description");
  }

  RCLCPP_INFO(
    get_node()->get_logger(),
    "Loaded robot_description at runtime from '%s'",
    source_node.c_str());
  return value;
}

void TaskPriorityController::rebuild_backend()
{
  backend_ = backend_loader_->createSharedInstance(backend_plugin_name_);
  backend_->configure(*model_, resolve_robot_description(), get_node()->get_logger());
  WholeBodyState neutral;
  neutral.joint_positions = Eigen::VectorXd::Zero(model_->all_joint_names().size());
  neutral.joint_velocities = neutral.joint_positions;
  backend_->update(neutral);
}

void TaskPriorityController::configure_solver()
{
  solver_.configure(model_->total_dofs());
  solver_.set_method(parse_solver_method(get_node()->get_parameter("solver_method").as_string()));
  solver_.set_damping(get_node()->get_parameter("dls_lambda").as_double());

  const auto weights = get_node()->get_parameter("dof_weights").as_double_array();
  if (!weights.empty()) {
    std::string reason;
    if (!validate_positive_vector_parameter("dof_weights", weights, model_->total_dofs(), reason)) {
      RCLCPP_WARN(
        get_node()->get_logger(),
        "Ignoring invalid initial dof_weights: %s",
        reason.c_str());
    } else {
      solver_.set_weights(eigen_vector_from_std(weights));
    }
  }

  const auto limits = get_node()->get_parameter("velocity_limits").as_double_array();
  if (!limits.empty()) {
    std::string reason;
    if (!validate_positive_vector_parameter("velocity_limits", limits, model_->total_dofs(), reason)) {
      RCLCPP_WARN(
        get_node()->get_logger(),
        "Ignoring invalid initial velocity_limits: %s",
        reason.c_str());
    } else {
      solver_.set_velocity_limits(eigen_vector_from_std(limits));
    }
  }
}

void TaskPriorityController::refresh_task_manager()
{
  task_manager_ = std::make_unique<TaskManager>(
    get_node()->get_node_parameters_interface(), get_node()->get_logger());
  capsule_observer_.reset();
  task_manager_->configure(TaskContext{model_, backend_, get_node()->get_clock()});
  capsule_observer_ = std::make_unique<CapsuleObserver>(task_manager_->tasks(),
    get_node()->get_node_base_interface()->get_fully_qualified_name(), get_node()->get_node_base_interface()->get_context());
}

bool TaskPriorityController::apply_runtime_tuning_command(
  RuntimeTuningCommand & command,
  std::string & message)
{
  if (command.type == RuntimeTuningCommand::Type::Solver) {
    if (!is_known_solver_method(command.solver_method)) {
      message = "Unknown solver_method: " + command.solver_method;
      return false;
    }
    if (command.dls_lambda <= 0.0) {
      message = "dls_lambda must be positive";
      return false;
    }
    if (command.update_dof_weights) {
      std::string reason;
      if (!validate_positive_vector_parameter(
          "dof_weights", command.dof_weights, model_->total_dofs(), reason))
      {
        message = reason;
        return false;
      }
      solver_.set_weights(eigen_vector_from_std(command.dof_weights));
    }
    solver_.set_method(parse_solver_method(command.solver_method));
    solver_.set_damping(command.dls_lambda);
    message = "Solver config updated";
    return true;
  }

  for (const auto & update : command.gain_updates) {
    std::string update_message;
    if (update.field == "gain") {
      if (!values_are_non_negative(update.values)) {
        message = "tasks." + update.task_id + ".gain values must be non-negative";
        return false;
      }
      if (!task_manager_->set_task_gain(update.task_id, update.values, update_message)) {
        message = update_message;
        return false;
      }
    } else if (update.field == "gain_scalar") {
      if (update.values.size() != 1U) {
        message = "tasks." + update.task_id + ".gain_scalar must contain one value";
        return false;
      }
      if (update.values.front() < 0.0) {
        message = "tasks." + update.task_id + ".gain_scalar must be non-negative";
        return false;
      }
      if (!task_manager_->set_task_gain_scalar(update.task_id, update.values.front(), update_message)) {
        message = update_message;
        return false;
      }
    } else {
      message = "Unsupported gain field: " + update.field;
      return false;
    }
  }

  message = "Task gains updated";
  return true;
}

void TaskPriorityController::process_pending_runtime_tuning()
{
  std::deque<std::shared_ptr<RuntimeTuningCommand>> commands;
  {
    std::scoped_lock lock(runtime_tuning_mutex_);
    commands.swap(pending_runtime_tuning_);
  }

  if (commands.empty()) {
    return;
  }

  std::scoped_lock task_lock(task_mutex_);
  for (const auto & command : commands) {
    {
      std::scoped_lock command_lock(command->mutex);
      if (command->canceled) {
        continue;
      }
    }

    std::string message;
    const bool success = apply_runtime_tuning_command(*command, message);
    {
      std::scoped_lock command_lock(command->mutex);
      command->success = success;
      command->message = message;
      command->completed = true;
    }
    command->cv.notify_all();
  }
}

bool TaskPriorityController::enqueue_runtime_tuning_command(
  const std::shared_ptr<RuntimeTuningCommand> & command,
  std::string & message)
{
  {
    std::scoped_lock lock(runtime_tuning_mutex_);
    pending_runtime_tuning_.push_back(command);
  }

  std::unique_lock<std::mutex> lock(command->mutex);
  const bool completed = command->cv.wait_for(
    lock,
    std::chrono::seconds(2),
    [&command]() { return command->completed; });
  if (!completed) {
    command->canceled = true;
    message = "Timed out waiting for controller update";
    return false;
  }

  message = command->message;
  return command->success;
}

rcl_interfaces::msg::SetParametersResult TaskPriorityController::on_parameters_set(
  const std::vector<rclcpp::Parameter> & parameters)
{
  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;

  for (const auto & parameter : parameters) {
    const auto & name = parameter.get_name();
    if ((name == "base_command_mode" || name == "base_command_topic" || name == "navigator_timeout") &&
        parameter != get_node()->get_parameter(name)) {
      result.successful = false;
      result.reason = name + " requires reloading the controller";
      return result;
    }
  }

  // ROS holds its parameter mutex while invoking this callback. Never wait
  // indefinitely for the control loop (or another task owner) with that mutex held.
  // The control loop holds task_mutex_ for a whole cycle, so a single try_lock almost never wins when the
  // cycle uses most of its period. Retry for a bounded time instead of blocking: the loop never touches
  // ROS parameters while holding task_mutex_, so this cannot deadlock with the parameter mutex.
  std::unique_lock<std::mutex> lock(task_mutex_, std::try_to_lock);
  for (const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    !lock.owns_lock() && std::chrono::steady_clock::now() < deadline;)
  {
    std::this_thread::yield();
    lock.try_lock();
  }
  if (!lock.owns_lock()) {
    result.successful = false;
    result.reason = "Task priority is busy; retry the parameter update";
    return result;
  }
  ParameterUpdateGuard pending(parameter_update_pending_);
  const auto collision_validation = validate_collision_parameter_updates(parameters, task_manager_->tasks(), false);
  if (!collision_validation.successful) {return collision_validation;}
  const auto limits_validation = validate_joint_limits_marker_parameter_updates(parameters, task_manager_->tasks(), false);
  if (!limits_validation.successful) {return limits_validation;}
  for (const auto & parameter : parameters) {
    if (parameter.get_name() == "dls_lambda") {
      if (parameter.as_double() <= 0.0) {
        result.successful = false;
        result.reason = "dls_lambda must be positive";
        return result;
      }
      solver_.set_damping(parameter.as_double());
    } else if (parameter.get_name() == "solver_method") {
      solver_.set_method(parse_solver_method(parameter.as_string()));
    } else if (parameter.get_name() == "dof_weights") {
      const auto values = parameter.as_double_array();
      std::string reason;
      if (!validate_positive_vector_parameter("dof_weights", values, model_->total_dofs(), reason)) {
        RCLCPP_WARN(
          get_node()->get_logger(),
          "Rejecting invalid dof_weights parameter update: %s",
          reason.c_str());
        result.successful = false;
        result.reason = reason;
        return result;
      }
      solver_.set_weights(eigen_vector_from_std(values));
    } else if (parameter.get_name() == "velocity_limits") {
      const auto values = parameter.as_double_array();
      std::string reason;
      if (!validate_positive_vector_parameter("velocity_limits", values, model_->total_dofs(), reason)) {
        RCLCPP_WARN(
          get_node()->get_logger(),
          "Rejecting invalid velocity_limits parameter update: %s",
          reason.c_str());
        result.successful = false;
        result.reason = reason;
        return result;
      }
      solver_.set_velocity_limits(eigen_vector_from_std(values));
    } else {
      std::string task_id;
      std::string field;
      if (!split_task_parameter_name(parameter.get_name(), task_id, field)) {
        continue;
      }

      std::string message;
      if (field == "auto_update_target_pose" || field == "feedforward_velocity_threshold" ||
        field == "use_offset" || field == "use_left_offset" || field == "use_right_offset" ||
        field == "offset_timeout")
      {
        if (!task_manager_->set_task_tracking_option(task_id, field, parameter, message)) {
          result.successful = false;
          result.reason = message;
          return result;
        }
      } else if (field == "enabled") {
        if (parameter.get_type() != rclcpp::ParameterType::PARAMETER_BOOL) {
          result.successful = false; result.reason = "Invalid task enabled parameter"; return result;
        }
        if (!task_manager_->set_task_enabled(task_id, parameter.as_bool(), message)) {
          result.successful = false; result.reason = message; return result;
        }
      } else if (field == "gain") {
        const auto values = parameter.as_double_array();
        if (!values_are_non_negative(values)) {
          result.successful = false;
          result.reason = parameter.get_name() + " values must be non-negative";
          return result;
        }
        if (!task_manager_->set_task_gain(task_id, values, message)) {
          result.successful = false;
          result.reason = message;
          return result;
        }
      } else if (field == "gain_scalar") {
        const double value = parameter.as_double();
        if (value < 0.0) {
          result.successful = false;
          result.reason = parameter.get_name() + " must be non-negative";
          return result;
        }
        if (!task_manager_->set_task_gain_scalar(task_id, value, message)) {
          result.successful = false;
          result.reason = message;
          return result;
        }
      }
    }
  }

  validate_collision_parameter_updates(parameters, task_manager_->tasks(), true);
  validate_joint_limits_marker_parameter_updates(parameters, task_manager_->tasks(), true);
  return result;
}

void TaskPriorityController::configure_external_interfaces()
{
  hierarchy_state_pub_ = get_node()->create_publisher<msg::HierarchyState>(
    "/hierarchy_state", rclcpp::SystemDefaultsQoS());
  controller_output_pub_ = get_node()->create_publisher<msg::ControllerOutput>(
    "task_priority/output", rclcpp::SystemDefaultsQoS());

  // Services default to the root namespace (CIRTESUB). Set services_namespace when several
  // robots share a ROS domain, e.g. /girona500/bravo/controller/task_priority.
  if (!get_node()->has_parameter("services_namespace")) {
    get_node()->declare_parameter<std::string>("services_namespace", "");
  }
  std::string services_ns = get_node()->get_parameter("services_namespace").as_string();
  while (!services_ns.empty() && services_ns.back() == '/') {services_ns.pop_back();}
  const auto service_name = [&services_ns](const std::string & name) {
      return services_ns + "/" + name;
    };

  list_tasks_srv_ = get_node()->create_service<srv::ListTasks>(
    service_name("list_tasks"),
    [this](
      const std::shared_ptr<srv::ListTasks::Request>,
      std::shared_ptr<srv::ListTasks::Response> response)
    {
      std::scoped_lock lock(task_mutex_);
      response->tasks = task_manager_->get_task_statuses();
      response->backend_name = backend_ ? backend_->name() : backend_plugin_name_;
      response->solver_method = solver_method_name(solver_.method());
      response->success = true;
      response->message = "ok";
    });

  set_task_enabled_srv_ = get_node()->create_service<srv::SetTaskEnabled>(
    service_name("set_task_enabled"),
    [this](
      const std::shared_ptr<srv::SetTaskEnabled::Request> request,
      std::shared_ptr<srv::SetTaskEnabled::Response> response)
    {
      std::scoped_lock lock(task_mutex_);
      response->success = task_manager_->set_task_enabled(request->task_id, request->enabled, response->message);
    });

  set_task_joint_activation_srv_ = get_node()->create_service<srv::SetTaskJointActivation>(
    service_name("set_task_joint_activation"),
    [this](
      const std::shared_ptr<srv::SetTaskJointActivation::Request> request,
      std::shared_ptr<srv::SetTaskJointActivation::Response> response)
    {
      std::scoped_lock lock(task_mutex_);
      response->success = task_manager_->set_task_joint_activation(
        request->task_id,
        request->joint_activation,
        response->message);
    });

  set_task_disabled_srv_ = get_node()->create_service<srv::SetTaskDisabled>(
    service_name("set_task_disabled"),
    [this](
      const std::shared_ptr<srv::SetTaskDisabled::Request> request,
      std::shared_ptr<srv::SetTaskDisabled::Response> response)
    {
      std::scoped_lock lock(task_mutex_);
      response->success = task_manager_->set_task_enabled(request->task_id, false, response->message);
    });

  set_solver_config_srv_ = get_node()->create_service<srv::SetSolverConfig>(
    service_name("set_solver_config"),
    [this](
      const std::shared_ptr<srv::SetSolverConfig::Request> request,
      std::shared_ptr<srv::SetSolverConfig::Response> response)
    {
      auto command = std::make_shared<RuntimeTuningCommand>();
      command->type = RuntimeTuningCommand::Type::Solver;
      command->solver_method = request->solver_method;
      command->dls_lambda = request->dls_lambda;
      command->update_dof_weights = request->update_dof_weights;
      command->dof_weights = request->dof_weights;
      response->success = enqueue_runtime_tuning_command(command, response->message);
    });

  set_task_gains_srv_ = get_node()->create_service<srv::SetTaskGains>(
    service_name("set_task_gains"),
    [this](
      const std::shared_ptr<srv::SetTaskGains::Request> request,
      std::shared_ptr<srv::SetTaskGains::Response> response)
    {
      auto command = std::make_shared<RuntimeTuningCommand>();
      command->type = RuntimeTuningCommand::Type::Gains;
      command->gain_updates.reserve(request->updates.size());
      for (const auto & update : request->updates) {
        RuntimeGainUpdate runtime_update;
        runtime_update.task_id = update.task_id;
        runtime_update.field = update.field;
        runtime_update.values = update.values;
        command->gain_updates.push_back(runtime_update);
      }
      response->success = enqueue_runtime_tuning_command(command, response->message);
    });

  reorder_tasks_srv_ = get_node()->create_service<srv::ReorderTasks>(
    service_name("reorder_tasks"),
    [this](
      const std::shared_ptr<srv::ReorderTasks::Request> request,
      std::shared_ptr<srv::ReorderTasks::Response> response)
    {
      std::scoped_lock lock(task_mutex_);
      response->success = task_manager_->reorder_tasks(request->ordered_task_ids, response->message);
    });

  stop_srv_ = get_node()->create_service<std_srvs::srv::Trigger>(
    service_name("stop_task_priority"),
    [this](
      const std::shared_ptr<std_srvs::srv::Trigger::Request>,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
      std::scoped_lock lock(task_mutex_);
      cartesian_execution_io_.stop_locked("Task priority stopped by operator");
      task_manager_->disable_all_tasks();
      reset_commands();
      publish_zero_controller_output(get_node()->now());
      response->success = true;
      response->message = "Task priority stopped: all tasks disabled and outputs set to zero";
    });

  pose_task_io_.configure(get_node().get(), task_manager_->tasks(),
    model_->world_frame(), model_->base_frame(), &task_mutex_,
    [this](const std::string & task, std::string & message) {return task_manager_->allow_mutation(task, message);});
  task_target_subs_.clear();
  cartesian_execution_io_.configure(get_node().get(), cartesian_coordinator_, *task_manager_, model_,
    task_mutex_, state_, backend_, [this]() {
      return trajectory_execution_ready_ && trajectory_action_slots_.empty() &&
        get_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE &&
        state_.navigation_valid && navigation_sample_.is_fresh(navigator_timeout_);
    });
  posture_action_ = std::make_unique<PostureAction>(get_node(),task_mutex_,state_,model_,backend_,solver_,
    *task_manager_,cartesian_coordinator_,stpik_check_io_,[this] {
      return trajectory_execution_ready_ && trajectory_action_slots_.empty() && !parameter_update_pending_.load() &&
        get_state().id()==lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE &&
        state_.joints_valid && state_.navigation_valid && navigation_sample_.is_fresh(navigator_timeout_);
    });
  const auto predictive_ready = [this]() {
    return trajectory_execution_ready_ && trajectory_action_slots_.empty() &&
      !cartesian_coordinator_.owns_tasks() && !parameter_update_pending_.load() &&
      get_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE &&
      state_.joints_valid && state_.navigation_valid && navigation_sample_.is_fresh(navigator_timeout_);
  };
  stpik_check_io_.configure_host(get_node().get(), task_mutex_, state_, model_, backend_,
    solver_, task_manager_, predictive_ready);
  disturbance_io_.configure(get_node().get(), false, task_mutex_, state_, model_, backend_,
    solver_, task_manager_, predictive_ready, [this]() {
      return disturbance_readiness_failures({
        {trajectory_execution_ready_, "trajectory_execution_ready_"},
        {trajectory_action_slots_.empty(), "trajectory_action_slots_.empty()"},
        {!cartesian_coordinator_.owns_tasks(), "!cartesian_coordinator_.owns_tasks()"},
        {!parameter_update_pending_.load(), "!parameter_update_pending_"},
        {get_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "lifecycle active"},
        {state_.joints_valid, "state_.joints_valid"},
        {state_.navigation_valid, "state_.navigation_valid"},
        {navigation_sample_.is_fresh(navigator_timeout_), "navigation_sample_.is_fresh(navigator_timeout_)"}});
    });
  manual_task_io_.configure(get_node().get(), task_manager_->tasks(), task_mutex_,
    [this](const std::string & task, std::string & message) {return task_manager_->allow_mutation(task, message);});
  facing_reference_io_.configure(get_node().get(), task_manager_->tasks());
  task_joint_target_subs_.clear();
  task_facing_target_subs_.clear();
  task_joint_trajectory_subs_.clear();
  task_joint_trajectory_action_servers_.clear();
  task_state_pubs_.clear();
  for (const auto & task : task_manager_->tasks()) {
    const auto & task_id = task->id();
    task_state_pubs_[task_id] = get_node()->create_publisher<msg::TaskState>(
      "task_priority/tasks/" + task_id + "/state", rclcpp::SystemDefaultsQoS());

    if (std::dynamic_pointer_cast<BasePoseTrajectoryTask>(task)) {continue;}
    if (!std::dynamic_pointer_cast<PoseTaskCommon>(task) && task->build_status().target_type != "pose") {
      if (std::dynamic_pointer_cast<JointNominalTask>(task)) {
        const auto joint_target_callback = [this, task_id](const Float64MultiArray::SharedPtr msg)
        {
          if (!msg) {
            return;
          }
          std::string message;
          std::scoped_lock lock(task_mutex_);
          if (!task_manager_->set_task_joint_target(task_id, msg->data, message)) {
            RCLCPP_WARN(
              get_node()->get_logger(),
              "Rejected joint target for task '%s': %s",
              task_id.c_str(),
              message.c_str());
          }
        };

        task_joint_target_subs_[task_id] = get_node()->create_subscription<Float64MultiArray>(
          "task_priority/tasks/" + task_id + "/joint_target",
          rclcpp::SystemDefaultsQoS(),
          joint_target_callback);
      } else if (std::dynamic_pointer_cast<FacingTaskCommon>(task)) {
        task_facing_target_subs_[task_id] = get_node()->create_subscription<msg::FacingTarget>(
          "task_priority/tasks/" + task_id + "/facing_target",
          rclcpp::SystemDefaultsQoS(),
          [this, task_id](const msg::FacingTarget::SharedPtr msg)
          {
            if (!msg) {
              return;
            }
            std::string message;
            std::scoped_lock lock(task_mutex_);
            if (!task_manager_->set_task_facing_target(task_id, *msg, message)) {
              RCLCPP_WARN(
                get_node()->get_logger(),
                "Rejected facing target for task '%s': %s",
                task_id.c_str(),
                message.c_str());
            }
          });
      } else if (std::dynamic_pointer_cast<JointTrajectoryTask>(task)) {
        const auto trajectory_topic = "task_priority/tasks/" + task_id + "/joint_trajectory";
        task_joint_trajectory_subs_[task_id] = get_node()->create_subscription<JointTrajectory>(
          trajectory_topic,
          rclcpp::SystemDefaultsQoS(),
          [this, task_id](const JointTrajectory::SharedPtr msg)
          {
            if (!msg) {
              return;
            }
            std::string message;
            std::scoped_lock lock(task_mutex_);
            if (!trajectory_execution_ready_ ||
              get_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE ||
              cartesian_coordinator_.reserved(task_id) || !trajectory_task_enabled_locked(task_id) || trajectory_action_slots_.count(task_id))
            {
              RCLCPP_WARN(get_node()->get_logger(),
                "Rejected trajectory topic for task '%s': inactive, disabled or owned by an action",
                task_id.c_str());
              return;
            }
            if (!task_manager_->set_task_joint_trajectory(task_id, *msg, message)) {
              RCLCPP_WARN(
                get_node()->get_logger(),
                "Rejected joint trajectory for task '%s': %s",
                task_id.c_str(),
                message.c_str());
            }
          });

        const auto action_name = "task_priority/tasks/" + task_id + "/follow_joint_trajectory";
        task_joint_trajectory_action_servers_[task_id] =
          rclcpp_action::create_server<FollowJointTrajectory>(
          get_node(),
          action_name,
          [this, task_id](const rclcpp_action::GoalUUID & uuid,
          std::shared_ptr<const FollowJointTrajectory::Goal>)
          {
            std::scoped_lock lock(task_mutex_);
            if (!trajectory_execution_ready_ ||
              get_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE ||
              cartesian_coordinator_.reserved(task_id) || !trajectory_task_enabled_locked(task_id) || trajectory_action_slots_.count(task_id))
            {
              return rclcpp_action::GoalResponse::REJECT;
            }
            trajectory_action_slots_.emplace(task_id, TrajectoryActionSlot{uuid, nullptr});
            return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
          },
          [this, task_id](const std::shared_ptr<FollowJointTrajectoryGoalHandle> handle)
          {
            std::string message;
            std::scoped_lock lock(task_mutex_);
            const auto slot = trajectory_action_slots_.find(task_id);
            if (slot == trajectory_action_slots_.end() || slot->second.uuid != handle->get_goal_id()) {
              return rclcpp_action::CancelResponse::REJECT;
            }
            task_manager_->cancel_task_joint_trajectory(task_id, message);
            return rclcpp_action::CancelResponse::ACCEPT;
          },
          [this, task_id](const std::shared_ptr<FollowJointTrajectoryGoalHandle> goal_handle)
          {
            execute_task_trajectory_goal(task_id, goal_handle);
          });
      }
      continue;
    }

    const auto pose_goal_callback = [this, task_id](const PoseStamped::SharedPtr msg,
      const rclcpp::MessageInfo & info)
    {
      if (!msg || pose_task_io_.is_own_target(task_id, info)) {
        return;
      }
      std::string message;
      std::scoped_lock lock(task_mutex_);
      if (!task_manager_->set_task_pose_goal(task_id, *msg, message)) {
        RCLCPP_WARN(
          get_node()->get_logger(),
          "Rejected pose goal for task '%s': %s",
          task_id.c_str(),
          message.c_str());
      }
    };

    task_target_subs_[task_id] = get_node()->create_subscription<PoseStamped>(
      "task_priority/tasks/" + task_id + "/target",
      rclcpp::SystemDefaultsQoS(),
      pose_goal_callback);
  }
  trajectory_result_timer_ = get_node()->create_wall_timer(
    std::chrono::milliseconds(20), [this]() {poll_task_trajectory_goals();});
}

void TaskPriorityController::publish_hierarchy_state(const rclcpp::Time & time)
{
  if (!hierarchy_state_pub_) {
    return;
  }

  msg::HierarchyState state_msg;
  state_msg.header.stamp = time;
  state_msg.header.frame_id = model_->world_frame();
  state_msg.backend_name = backend_ ? backend_->name() : backend_plugin_name_;
  state_msg.solver_method = solver_method_name(solver_.method());
  state_msg.ready = true;
  state_msg.tasks = task_manager_->get_task_statuses();
  hierarchy_state_pub_->publish(state_msg);
}

void TaskPriorityController::publish_task_states(const std::vector<TaskComputation> & task_outputs)
{
  const auto tasks = task_manager_->tasks();
  const auto count = std::min(tasks.size(), task_outputs.size());
  for (size_t i = 0; i < count; ++i) {
    const auto pub_it = task_state_pubs_.find(tasks[i]->id());
    if (pub_it == task_state_pubs_.end()) {
      continue;
    }

    msg::TaskState state_msg;
    state_msg.id = tasks[i]->id();
    state_msg.type = tasks[i]->plugin_name();
    state_msg.enabled = tasks[i]->enabled();
    state_msg.active = task_outputs[i].active;
    state_msg.has_frame_pose = task_outputs[i].has_frame_pose;
    state_msg.frame_id = task_outputs[i].frame_id;
    if (task_outputs[i].has_frame_pose) {
      state_msg.frame_pose = pose_msg_from_isometry(task_outputs[i].frame_pose);
    }
    const auto & feedforward = task_outputs[i].feedforward;
    if (feedforward.size() > 0) {
      state_msg.feedforward.assign(feedforward.data(), feedforward.data() + feedforward.size());
    }

    const auto & error = task_outputs[i].error;
    state_msg.error.resize(static_cast<size_t>(error.size()), 0.0);
    for (Eigen::Index j = 0; j < error.size(); ++j) {
      state_msg.error[static_cast<size_t>(j)] = error(j);
    }

    const auto & velocity = task_outputs[i].desired_velocity;
    state_msg.velocity.resize(static_cast<size_t>(velocity.size()), 0.0);
    for (Eigen::Index j = 0; j < velocity.size(); ++j) {
      state_msg.velocity[static_cast<size_t>(j)] = velocity(j);
    }

    state_msg.target = tasks[i]->current_target();
    pub_it->second->publish(state_msg);
  }
}

void TaskPriorityController::publish_controller_output(
  const rclcpp::Time & time,
  const WholeBodyCommand & command)
{
  if (!controller_output_pub_) {
    return;
  }

  msg::ControllerOutput output_msg;
  output_msg.header.stamp = time;
  output_msg.header.frame_id = model_->world_frame();

  for (const auto dof : active_base_dofs_) {
    output_msg.generalized_velocity_names.push_back(base_dof_name(dof));
  }
  for (const auto & joint : left_arm_joints_) {
    output_msg.generalized_velocity_names.push_back(joint);
  }
  for (const auto & joint : right_arm_joints_) {
    output_msg.generalized_velocity_names.push_back(joint);
  }
  output_msg.generalized_velocity = vector_from_eigen(command.generalized_velocity);

  output_msg.base_velocity_names = {
    "base.linear.x",
    "base.linear.y",
    "base.linear.z",
    "base.angular.x",
    "base.angular.y",
    "base.angular.z"
  };
  output_msg.base_velocity.assign(6, 0.0);
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(active_base_dofs_.size()) &&
       i < command.generalized_velocity.size(); ++i) {
    const int dof = active_base_dofs_[static_cast<size_t>(i)];
    if (dof >= 0 && dof < 6) {
      output_msg.base_velocity[static_cast<size_t>(dof)] = command.generalized_velocity(i);
    }
  }

  output_msg.left_joint_names = left_arm_joints_;
  output_msg.left_arm_velocity.assign(left_arm_joints_.size(), 0.0);
  const Eigen::Index left_offset = static_cast<Eigen::Index>(model_->left_offset());
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(left_arm_joints_.size()) &&
       left_offset + i < command.generalized_velocity.size(); ++i) {
    output_msg.left_arm_velocity[static_cast<size_t>(i)] =
      command.generalized_velocity(left_offset + i);
  }

  output_msg.right_joint_names = right_arm_joints_;
  output_msg.right_arm_velocity.assign(right_arm_joints_.size(), 0.0);
  const Eigen::Index right_offset = static_cast<Eigen::Index>(model_->right_offset());
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(right_arm_joints_.size()) &&
       right_offset + i < command.generalized_velocity.size(); ++i) {
    output_msg.right_arm_velocity[static_cast<size_t>(i)] =
      command.generalized_velocity(right_offset + i);
  }

  controller_output_pub_->publish(output_msg);
}

controller_interface::CallbackReturn TaskPriorityController::on_activate(
  const rclcpp_lifecycle::State &)
{
  if (base_command_pub_ && !base_command_rt_pub_) {
    base_command_rt_pub_ = std::make_shared<realtime_tools::RealtimePublisher<geometry_msgs::msg::Twist>>(
      base_command_pub_);
  }
  {
    std::scoped_lock lock(task_mutex_);
    pose_task_io_.set_active(true);
    facing_reference_io_.set_active(true);
    manual_task_io_.set_active(true);
  }
  reset_commands();
  publish_zero_controller_output(get_node()->now());
  std_msgs::msg::Bool active;
  active.data = true;
  active_pub_->publish(active);
  {
    std::scoped_lock lock(task_mutex_);
    trajectory_execution_ready_ = true;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn TaskPriorityController::on_deactivate(
  const rclcpp_lifecycle::State &)
{
  if(posture_action_) posture_action_->interrupt();
  stpik_check_io_.cancel_pending();
  stop_task_trajectory_goals("Task priority controller deactivated");
  {
    std::scoped_lock lock(task_mutex_);
    pose_task_io_.set_active(false);
    facing_reference_io_.set_active(false);
    manual_task_io_.set_active(false);
  }
  if (active_pub_) {active_pub_->publish(std_msgs::msg::Bool{});}
  reset_commands();
  // Join the publishing thread before the final zero, so a queued command
  // cannot be delivered after the lifecycle transition.
  base_command_rt_pub_.reset();
  if (base_command_pub_) {base_command_pub_->publish(geometry_msgs::msg::Twist{});}
  publish_zero_controller_output(get_node()->now());
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn TaskPriorityController::on_cleanup(
  const rclcpp_lifecycle::State &)
{
  posture_action_.reset();
  stpik_check_io_.stop();
  stop_task_trajectory_goals("Task priority controller cleaned up");
  {
    std::scoped_lock lock(task_mutex_);
    pose_task_io_.set_active(false);
    facing_reference_io_.set_active(false);
    manual_task_io_.set_active(false);
  }
  if (active_pub_) {active_pub_->publish(std_msgs::msg::Bool{});}
  reset_commands();
  // Join the publishing thread before the final zero, so a queued command
  // cannot be delivered after the lifecycle transition.
  base_command_rt_pub_.reset();
  if (base_command_pub_) {base_command_pub_->publish(geometry_msgs::msg::Twist{});}
  publish_zero_controller_output(get_node()->now());
  capsule_observer_.reset();
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn TaskPriorityController::on_shutdown(
  const rclcpp_lifecycle::State &)
{
  posture_action_.reset();
  stpik_check_io_.stop();
  stop_task_trajectory_goals("Task priority controller shut down");
  {
    std::scoped_lock lock(task_mutex_);
    pose_task_io_.set_active(false);
    facing_reference_io_.set_active(false);
    manual_task_io_.set_active(false);
  }
  if (active_pub_) {active_pub_->publish(std_msgs::msg::Bool{});}
  reset_commands();
  // Join the publishing thread before the final zero, so a queued command
  // cannot be delivered after the lifecycle transition.
  base_command_rt_pub_.reset();
  if (base_command_pub_) {base_command_pub_->publish(geometry_msgs::msg::Twist{});}
  publish_zero_controller_output(get_node()->now());
  capsule_observer_.reset();
  return controller_interface::CallbackReturn::SUCCESS;
}

void TaskPriorityController::reset_commands()
{
  for (auto & interface : command_interfaces_) {
    interface.set_value(0.0);
  }
  publish_base_command(Eigen::Matrix<double, 6, 1>::Zero());
}

void TaskPriorityController::publish_base_command(const Eigen::Matrix<double, 6, 1> & command)
{
  if (base_command_rt_pub_ && base_command_rt_pub_->trylock()) {
    auto & msg = base_command_rt_pub_->msg_;
    msg.linear.x = command(0);
    msg.linear.y = command(1);
    msg.linear.z = command(2);
    msg.angular.x = command(3);
    msg.angular.y = command(4);
    msg.angular.z = command(5);
    base_command_rt_pub_->unlockAndPublish();
  }
}

void TaskPriorityController::publish_zero_controller_output(const rclcpp::Time & time)
{
  if (!model_) {
    return;
  }

  WholeBodyCommand command;
  command.generalized_velocity = Eigen::VectorXd::Zero(model_->total_dofs());
  publish_controller_output(time, command);
}

bool TaskPriorityController::trajectory_task_enabled_locked(const std::string & task_id) const
{
  if (!task_manager_) {return false;}
  for (const auto & task : task_manager_->tasks()) {
    if (task->id() == task_id) {return task->enabled();}
  }
  return false;
}

void TaskPriorityController::execute_task_trajectory_goal(
  const std::string & task_id,
  const std::shared_ptr<FollowJointTrajectoryGoalHandle> goal_handle)
{
  std::string error;
  {
    std::scoped_lock lock(task_mutex_);
    const auto slot = trajectory_action_slots_.find(task_id);
    if (slot == trajectory_action_slots_.end() || slot->second.uuid != goal_handle->get_goal_id()) {
      error = "Trajectory admission expired";
    } else if (goal_handle->is_canceling()) {
      error = "Joint trajectory canceled before installation";
      trajectory_action_slots_.erase(slot);
    } else if (!trajectory_execution_ready_ ||
      get_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE ||
      !trajectory_task_enabled_locked(task_id))
    {
      error = "Task priority controller is inactive or trajectory task is disabled";
      trajectory_action_slots_.erase(slot);
    } else if (!task_manager_->set_task_joint_trajectory(
        task_id, goal_handle->get_goal()->trajectory, error))
    {
      trajectory_action_slots_.erase(slot);
    } else {
      // Install before yielding to the executor; no delayed worker can undo a cancellation.
      slot->second.handle = goal_handle;
      return;
    }
  }
  auto result = std::make_shared<FollowJointTrajectory::Result>();
  result->error_code = FollowJointTrajectory::Result::INVALID_GOAL;
  result->error_string = error;
  if (goal_handle->is_canceling()) {goal_handle->canceled(result);}
  else {goal_handle->abort(result);}
}

void TaskPriorityController::poll_task_trajectory_goals()
{
  std::vector<std::function<void()>> completions;
  {
    std::scoped_lock lock(task_mutex_);
    for (auto slot = trajectory_action_slots_.begin(); slot != trajectory_action_slots_.end();) {
      const auto handle = slot->second.handle;
      if (!handle) {++slot; continue;}
      const auto & task_id = slot->first;
      auto result = std::make_shared<FollowJointTrajectory::Result>();
      const bool canceling = handle->is_canceling();
      const bool ready = trajectory_execution_ready_ &&
        get_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE &&
        trajectory_task_enabled_locked(task_id);
      auto status = task_manager_->get_task_joint_trajectory_status(task_id);
      if (canceling || !ready) {
        std::string message;
        task_manager_->cancel_task_joint_trajectory(task_id, message);
        result->error_code = canceling ? FollowJointTrajectory::Result::SUCCESSFUL :
          FollowJointTrajectory::Result::INVALID_GOAL;
        result->error_string = canceling ? "Joint trajectory task canceled" :
          "Task priority controller is inactive or trajectory task is disabled";
      } else if (status.succeeded) {
        result->error_code = FollowJointTrajectory::Result::SUCCESSFUL;
        result->error_string = status.message;
      } else if (status.canceled || !status.accepted) {
        result->error_code = FollowJointTrajectory::Result::INVALID_GOAL;
        result->error_string = "Joint trajectory was cleared or disabled";
      } else if (status.timed_out) {
        result->error_code = FollowJointTrajectory::Result::GOAL_TOLERANCE_VIOLATED;
        result->error_string = status.message;
      } else {++slot; continue;}
      const bool succeeded = ready && !canceling && status.succeeded;
      completions.emplace_back([handle, result, canceling, succeeded]() {
        if (canceling) {handle->canceled(result);}
        else if (succeeded) {handle->succeed(result);}
        else {handle->abort(result);}
      });
      slot = trajectory_action_slots_.erase(slot);
    }
  }
  for (const auto & complete : completions) {complete();}
}

void TaskPriorityController::stop_task_trajectory_goals(const std::string & reason)
{
  std::vector<std::shared_ptr<FollowJointTrajectoryGoalHandle>> handles;
  {
    std::scoped_lock lock(task_mutex_);
    trajectory_execution_ready_ = false;
    cartesian_execution_io_.stop_locked(reason);
    if (task_manager_) {
      for (const auto & task : task_manager_->tasks()) {
        std::string message;
        task->cancel_joint_trajectory(message);
      }
    }
    for (const auto & slot : trajectory_action_slots_) {
      if (slot.second.handle) {handles.push_back(slot.second.handle);}
    }
    trajectory_action_slots_.clear();
  }
  for (const auto & handle : handles) {
    auto result = std::make_shared<FollowJointTrajectory::Result>();
    result->error_code = FollowJointTrajectory::Result::INVALID_GOAL;
    result->error_string = reason;
    if (handle->is_canceling()) {handle->canceled(result);}
    else {handle->abort(result);}
  }
}

controller_interface::return_type TaskPriorityController::update(
  const rclcpp::Time & time,
  const rclcpp::Duration &)
{
  const size_t expected_command_interface_count =
    (base_command_via_topic_ ? 0U : 6U) + left_arm_joints_.size() + right_arm_joints_.size();
  if (command_interfaces_.size() != expected_command_interface_count) {
    RCLCPP_ERROR_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 2000,
      "Unexpected command interface count: %zu (expected %zu)",
      command_interfaces_.size(),
      expected_command_interface_count);
    return controller_interface::return_type::ERROR;
  }

  process_pending_runtime_tuning();
  // Do not access ROS parameters while holding task_mutex_: parameter
  // callbacks enter with the parameter mutex held and may acquire task_mutex_.
  // Reporting uses the configured model and solver instead of get_parameter().
  std::unique_lock<std::mutex> state_lock(task_mutex_);
  facing_reference_io_.apply_pending(*task_manager_);

  navigation_sample_ = *navigator_buffer_.readFromRT();
  // Take monotonic now AFTER reading the snapshot. A callback may receive a
  // fresh message after the controller manager captured this cycle's ROS time.
  if (!navigation_sample_.is_fresh(navigator_timeout_)) {
    state_.navigation_valid = false;
    if (cartesian_coordinator_.status().running) {
      cartesian_coordinator_.cancel_to_measured(state_, "Navigation state is stale or unavailable", false);
    }
    reset_commands();
    return controller_interface::return_type::OK;
  }

  const auto & navigator_msg = navigation_sample_.message;
  const Eigen::Vector3d base_position(navigator_msg->position.position.x,
    navigator_msg->position.position.y, navigator_msg->position.position.z);
  const Eigen::Vector3d base_rpy(navigator_msg->rpy.x, navigator_msg->rpy.y, navigator_msg->rpy.z);
  if (!base_position.allFinite() || !base_rpy.allFinite()) {
    state_.navigation_valid = false;
    if (cartesian_coordinator_.status().running) {
      cartesian_coordinator_.cancel_to_measured(state_, "Navigation state is nonfinite", false);
    }
    reset_commands();
    return controller_interface::return_type::OK;
  }
  state_.base_position = base_position;
  state_.base_rpy = base_rpy;
  state_.navigation_valid = true;

  const auto all_joints = model_->all_joint_names();
  const Eigen::Index joint_count = static_cast<Eigen::Index>(all_joints.size());
  const size_t expected_state_interface_count = all_joints.size() * 2U;
  if (state_interfaces_.size() != expected_state_interface_count) {
    RCLCPP_ERROR_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 2000,
      "Unexpected state interface count: %zu (expected %zu)",
      state_interfaces_.size(),
      expected_state_interface_count);
    reset_commands();
    return controller_interface::return_type::ERROR;
  }

  const Eigen::VectorXd last_valid_joint_positions = state_.joint_positions;
  state_.joint_positions = Eigen::VectorXd::Zero(joint_count);
  state_.joint_velocities = Eigen::VectorXd::Zero(joint_count);
  for (size_t i = 0; i < all_joints.size(); ++i) {
    const double position = state_interfaces_[i].get_value();
    const double velocity = state_interfaces_[all_joints.size() + i].get_value();
    if (!std::isfinite(position) || !std::isfinite(velocity)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 2000,
        "State interface has non-finite value for joint '%s'",
        all_joints[i].c_str());
      state_.joints_valid = false;
      state_.joint_positions = last_valid_joint_positions;
      if (cartesian_coordinator_.status().running) {
        cartesian_coordinator_.cancel_to_measured(state_, "Joint state is nonfinite", false);
      }
      reset_commands();
      return controller_interface::return_type::OK;
    }
    state_.joint_positions(static_cast<Eigen::Index>(i)) = position;
    state_.joint_velocities(static_cast<Eigen::Index>(i)) = velocity;
  }
  state_.joints_valid = true;

  WholeBodyCommand command;
  {
    state_.ros_time_ns = time.nanoseconds();
    state_.ros_time_valid = true;
    backend_->update(state_);
    const auto & task_outputs = task_manager_->update_all_into(state_, *backend_);
    if (cartesian_coordinator_.status().running && task_manager_->arm_motion_stopped()) {
      cartesian_coordinator_.cancel_to_measured(state_, "A safety task stopped arm motion", false);
      task_manager_->update_all_into(state_, *backend_);
    }
    if (cartesian_coordinator_.update(state_, *backend_)) {
      task_manager_->update_all_into(state_, *backend_);
    }
    command = solver_.solve(task_outputs);
    if (cartesian_coordinator_.observe_command(command, state_, *backend_)) {
      task_manager_->update_all_into(state_, *backend_);
      command = solver_.solve(task_outputs);
    }
    disturbance_io_.command(state_, *task_manager_, command.generalized_velocity);
    task_manager_->finalize_command(command, time.nanoseconds());
    publish_hierarchy_state(time);
    publish_task_states(task_outputs);
    pose_task_io_.publish_targets(task_manager_->tasks(), task_outputs, time, model_->world_frame());
  }

  state_lock.unlock();
  Eigen::Matrix<double, 6, 1> base_command_world = Eigen::Matrix<double, 6, 1>::Zero();
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(active_base_dofs_.size()) &&
       i < command.generalized_velocity.size(); ++i) {
    const int dof = active_base_dofs_[static_cast<size_t>(i)];
    if (dof >= 0 && dof < 6) {
      base_command_world(dof) = command.generalized_velocity(i);
    }
  }

  // The solver uses world axes; body_velocity expects axes of the base frame.
  // Both velocities refer to the base origin, so only their axes are rotated.
  const Eigen::Matrix3d world_to_base_rotation =
    (Eigen::AngleAxisd(state_.base_rpy.z(), Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(state_.base_rpy.y(), Eigen::Vector3d::UnitY()) *
    Eigen::AngleAxisd(state_.base_rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix().transpose();
  Eigen::Matrix<double, 6, 1> base_command;
  base_command.head<3>() = world_to_base_rotation * base_command_world.head<3>();
  base_command.tail<3>() = world_to_base_rotation * base_command_world.tail<3>();

  if (base_command_via_topic_) {
    publish_base_command(base_command);
  } else {
    for (Eigen::Index i = 0; i < 6; ++i) {
      command_interfaces_[i].set_value(base_command(i));
    }
  }

  const Eigen::Index left_offset = static_cast<Eigen::Index>(model_->left_offset());
  const Eigen::Index right_offset = static_cast<Eigen::Index>(model_->right_offset());
  size_t command_interface_index = base_command_via_topic_ ? 0U : 6U;
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(left_arm_joints_.size()); ++i) {
    command_interfaces_[command_interface_index].set_value(
      command.generalized_velocity(left_offset + i));
    ++command_interface_index;
  }
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(right_arm_joints_.size()); ++i) {
    command_interfaces_[command_interface_index].set_value(
      command.generalized_velocity(right_offset + i));
    ++command_interface_index;
  }

  publish_controller_output(time, command);

  return controller_interface::return_type::OK;
}

}  // namespace task_priority_kinematic_control

PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::TaskPriorityController,
  controller_interface::ControllerInterface)
