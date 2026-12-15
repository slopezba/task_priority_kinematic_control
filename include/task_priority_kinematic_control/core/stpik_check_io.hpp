#pragma once

#include "task_priority_kinematic_control/core/local_prediction.hpp"
#include "sura_manipulation_actions/msg/local_prediction_visualization.hpp"
#include <rclcpp/create_publisher.hpp>
#include "sura_manipulation_actions/srv/check_facing_execution.hpp"
#include <rclcpp_action/rclcpp_action.hpp>
#include <atomic>
#include <future>
#include <mutex>
#include <optional>
#include <algorithm>

namespace task_priority_kinematic_control
{
// ROS adapter only. The worker owns its snapshot and never accesses the real controller.
class StpikCheckIO
{
public:
  using Handle = rclcpp_action::ServerGoalHandle<StpikAction>;
  using Capture = std::function<StpikSnapshot(const StpikAction::Goal &, std::chrono::steady_clock::time_point)>;
  using Validate = std::function<bool(const StpikSnapshot &, const StpikAction::Goal &,
    const StpikOptions &, std::string &)>;
  ~StpikCheckIO()
  {
    try {stop();} catch (const std::exception &) {}
  }

  template<class NodeT>
  static void declare_parameters(NodeT * node)
  {
    const auto scalar = [node](const std::string & name, double value) {
      if (!node->has_parameter(name)) {node->template declare_parameter<double>(name, value);}
    };
    for (const auto & [name, member] : PostureCostOptions::parameters) {
      scalar(std::string("posture.") + name, PostureCostOptions{}.*member);
    }
    if (node->has_parameter("task_ids")) {
      rcl_interfaces::msg::ParameterDescriptor optional_weight;
      optional_weight.dynamic_typing = true;
      const auto task_ids = node->get_parameter("task_ids").as_string_array();
      for (const auto & id : task_ids) {
        for (const auto & entry : PostureCostOptions::task_parameters) {
          const std::string name = std::string("posture.") + entry.first + "." + id;
          if (!node->has_parameter(name)) {
            node->declare_parameter(name, rclcpp::ParameterValue{}, optional_weight);
          }
        }
      }
    }
    scalar("posture.nominal.activation_margin", PostureCostOptions{}.activation_margin);
    if (!node->has_parameter("posture.prevention_exclude")) {
      node->template declare_parameter<std::vector<std::string>>(
        "posture.prevention_exclude", PostureCostOptions{}.prevention_exclude);
    }
    scalar("stpik.dt", 0.05); scalar("stpik.screening_dt", 0.2); scalar("stpik.stall_window", 1.0);
    scalar("stpik.min_position_progress", 0.0001); scalar("stpik.min_orientation_progress", 0.001);
    scalar("stpik.numerical_tolerance", 1e-6); scalar("stpik.singular_value_tolerance", 1e-6);
    scalar("stpik.wall_timeout", 30.0); scalar("stpik.snapshot_joint_tolerance", 0.02);
    scalar("stpik.snapshot_position_tolerance", 0.005); scalar("stpik.snapshot_orientation_tolerance", 0.01);
    scalar("stpik.rejoin_position_tolerance", 0.005); scalar("stpik.rejoin_orientation_tolerance", 0.01);
    const auto array = [node](const std::string & name, const std::vector<double> & value) {
      if (!node->has_parameter(name)) {node->template declare_parameter<std::vector<double>>(name, value);}
    };
    array("stpik.velocity_limits", {});
  }

  template<class NodeT>
  static StpikOptions read_options(NodeT * node)
  {
    StpikOptions out;
    for (const auto & [name, member] : PostureCostOptions::parameters) {
      out.cost.*member = node->get_parameter(std::string("posture.") + name).as_double();
    }
    for (const auto & [name, member] : PostureCostOptions::task_parameters) {
      std::map<std::string, rclcpp::Parameter> weights;
      node->get_node_parameters_interface()->get_parameters_by_prefix(
        std::string("posture.") + name, weights);
      for (const auto & [id, weight] : weights) {
        if (weight.get_type() != rclcpp::ParameterType::PARAMETER_NOT_SET) {
          (out.cost.*member).emplace(id, weight.as_double());
        }
      }
    }
    out.cost.prevention_exclude = node->get_parameter("posture.prevention_exclude").as_string_array();
    out.cost.activation_margin = node->get_parameter("posture.nominal.activation_margin").as_double();
    out.dt = node->get_parameter("stpik.dt").as_double();
    out.screening_dt = node->get_parameter("stpik.screening_dt").as_double();
    out.stall_window = node->get_parameter("stpik.stall_window").as_double();
    out.min_position_progress = node->get_parameter("stpik.min_position_progress").as_double();
    out.min_orientation_progress = node->get_parameter("stpik.min_orientation_progress").as_double();
    out.numerical_tolerance = node->get_parameter("stpik.numerical_tolerance").as_double();
    out.singular_value_tolerance = node->get_parameter("stpik.singular_value_tolerance").as_double();
    out.wall_timeout = node->get_parameter("stpik.wall_timeout").as_double();
    out.snapshot_joint_tolerance = node->get_parameter("stpik.snapshot_joint_tolerance").as_double();
    out.snapshot_position_tolerance = node->get_parameter("stpik.snapshot_position_tolerance").as_double();
    out.snapshot_orientation_tolerance = node->get_parameter("stpik.snapshot_orientation_tolerance").as_double();
    out.rejoin_position_tolerance = node->get_parameter("stpik.rejoin_position_tolerance").as_double();
    out.rejoin_orientation_tolerance = node->get_parameter("stpik.rejoin_orientation_tolerance").as_double();
    out.velocity_limits = node->get_parameter("stpik.velocity_limits").as_double_array();
    std::string error;
    if (!out.valid(error)) {throw std::invalid_argument(error);}
    return out;
  }

  template<class NodeT>
  void configure(NodeT * node, Capture capture, Validate validate)
  {
    stop();
    declare_parameters(node);
    capture_ = std::move(capture); validate_ = std::move(validate);
    options_ = [node]() {return read_options(node);};
    busy_.store(false);
    visualization_epoch_.fetch_add(1);
    visualization_publisher_ = rclcpp::create_publisher<Visualization>(
      node, "task_priority/check_cartesian_trajectory/local_prediction_visualization", rclcpp::QoS(4));
    server_ = rclcpp_action::create_server<StpikAction>(node, "task_priority/check_cartesian_trajectory",
      [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const StpikAction::Goal>) {
        bool expected = false;
        return busy_.compare_exchange_strong(expected, true) ?
          rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE : rclcpp_action::GoalResponse::REJECT;
      },
      [this](const std::shared_ptr<Handle>) {
        cancel_.store(true);
        visualization_epoch_.fetch_add(1);
        return rclcpp_action::CancelResponse::ACCEPT;
      },
      [this](const std::shared_ptr<Handle> handle) {accept(handle);});
    timer_ = node->create_wall_timer(std::chrono::milliseconds(20), [this]() {poll();});
  }

  std::optional<std::pair<StpikSnapshot, StpikAction::Result>> planning_seed(
    const StpikAction::Goal &, const StpikOptions &);

  // May be called at lifecycle shutdown before the host destroys state/backend.
  void stop();
  void cancel_pending()
  {
    cancel_.store(true);
    visualization_epoch_.fetch_add(1);
    std::scoped_lock lock(mutex_);
    pending_visualization_ = {}; validated_snapshot_.reset(); validated_id_ = 0;
  }

  using FacingReadiness = sura_manipulation_actions::srv::CheckFacingExecution;
  // Read-only hierarchy check used by the bimanual planner before a facing execution.
  static bool facing_ready(
    const std::vector<std::shared_ptr<TaskBase>> & tasks,
    const FacingReadiness::Request & request, std::string & message);

  template<class NodeT>
  void configure_host(NodeT * node, std::mutex & mutex, WholeBodyState & state,
    std::shared_ptr<WholeBodyModel> & model, KinematicsBackendPtr & backend,
    HierarchySolver & solver, std::unique_ptr<TaskManager> & manager,
    std::function<bool()> ready)
  {
    configure(node, [&mutex, &state, &model, &backend, &solver, &manager, ready](
        const StpikAction::Goal & goal, std::chrono::steady_clock::time_point request_time) {
        std::scoped_lock lock(mutex);
        if (!ready() || !manager || !backend || !model) {
          StpikSnapshot unavailable;
          unavailable.unavailable_reason = "Controller is inactive, busy, changing parameters or has stale state";
          return unavailable;
        }
        std::string streamed_pose;
        std::vector<std::string> streamed_facing;
        if (!goal.prediction.global_progress.empty()) {
          if (goal.facing_path.points.empty()) {
            streamed_pose = goal.task_id;
          } else {
            streamed_facing = streamedFacingTasks(goal, manager->tasks());
          }
        }
        return StpikTaskAccess::capture(state, model, backend, solver, manager->tasks(),
          streamed_pose, request_time, streamed_facing);
      }, [&mutex, &state, &model, &backend, &solver, &manager, ready](
        const StpikSnapshot & snapshot, const StpikAction::Goal & goal,
        const StpikOptions & settings, std::string & reason) {
        std::scoped_lock lock(mutex);
        if (!ready() || !manager || !model) {reason = "Controller is no longer ready for Pose execution"; return false;}
        auto expected = snapshot;
        if (!goal.prediction.streamed_prefix.progress.empty()) {
          const double elapsed = (state.ros_time_ns -
            rclcpp::Time(goal.prediction.streamed_stamp).nanoseconds()) * 1e-9;
          if (!project_streamed_state(expected.initial_state, goal.prediction,
              snapshot.initial_state.ros_time_ns, elapsed, model->all_joint_names(), reason))
          {return false;}
        }
        return StpikTaskAccess::compatible(expected, state, *model, backend.get(), solver, manager->tasks(), settings, reason);
      });
    facing_service_ = node->template create_service<FacingReadiness>(
      "task_priority/check_facing_execution",
      [&mutex, &manager, ready](
        const std::shared_ptr<FacingReadiness::Request> request,
        std::shared_ptr<FacingReadiness::Response> response) {
        std::scoped_lock lock(mutex);
        if (!ready() || !manager) {
          response->message = "Controller is inactive, busy, changing parameters or has stale state";
          return;
        }
        response->success = facing_ready(manager->tasks(), *request, response->message);
      });
  }

private:
  static std::vector<std::string> streamedFacingTasks(
    const StpikAction::Goal &, const std::vector<std::shared_ptr<TaskBase>> &);
  void accept(const std::shared_ptr<Handle> &);
  void poll();
  void complete(StpikAction::Result);
  static bool same_request(const StpikAction::Goal &, const StpikAction::Goal &);
  Capture capture_;
  Validate validate_;
  std::function<StpikOptions()> options_;
  std::atomic_bool busy_{false}, cancel_{false};
  std::atomic<double> progress_time_{0.0}, progress_total_{1.0};
  std::mutex mutex_;
  std::shared_ptr<Handle> handle_;
  struct Work
  {
    StpikAction::Result decision;
    PredictionVisualization visualize;
  };
  using Visualization = sura_manipulation_actions::msg::LocalPredictionVisualization;
  std::future<Work> worker_;
  std::future<void> visualization_worker_;
  std::function<void()> pending_visualization_;
  rclcpp::Publisher<Visualization>::SharedPtr visualization_publisher_;
  std::atomic<uint64_t> visualization_epoch_{0};
  std::optional<StpikSnapshot> snapshot_, validated_snapshot_;
  StpikAction::Goal request_, validated_request_;
  StpikAction::Result planning_report_;
  StpikOptions settings_, validated_settings_;
  uint64_t next_id_ = 0, validated_id_ = 0;
  rclcpp_action::Server<StpikAction>::SharedPtr server_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Service<FacingReadiness>::SharedPtr facing_service_;
};
}  // namespace task_priority_kinematic_control
