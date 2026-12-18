#pragma once

#include "task_priority_kinematic_control/core/disturbance.hpp"
#include "task_priority_kinematic_control/core/stpik_check_io.hpp"
#include "sura_manipulation_actions/msg/disturbance_status.hpp"

#include <atomic>
#include <cmath>
#include <future>
#include <initializer_list>
#include <utility>
#include <functional>
#include <mutex>
#include <optional>

namespace task_priority_kinematic_control
{

// Used only for failure reporting, outside the control loop.
std::string disturbance_readiness_failures(std::initializer_list<std::pair<bool, const char *>> conditions);

// Tracks consecutive host-state samples in ROS time. The capture deadline uses wall time.
class DisturbanceSettling
{
public:
  void reset(const WholeBodyState &);
  void observe(const WholeBodyState &, double speed_limit);
  bool stationary() const {return stationary_;}
  bool settled(double window) const {return still_seconds_ >= window;}
  bool ready(double window, double timeout, double elapsed) const
  {return settled(window) || elapsed >= timeout;}

private:
  WholeBodyState previous_;
  double still_seconds_ = 0.0;
  bool stationary_ = false;
};

class DisturbanceIO
{
public:
  using Service = sura_manipulation_actions::srv::InjectDisturbance;
  using Status = sura_manipulation_actions::msg::DisturbanceStatus;

  template<class NodeT>
  void configure(NodeT * node, bool isolated, std::mutex & mutex, WholeBodyState & state,
    std::shared_ptr<WholeBodyModel> & model, KinematicsBackendPtr & backend,
    HierarchySolver & solver, std::unique_ptr<TaskManager> & manager, std::function<bool()> ready,
    std::function<std::string()> readiness_failures = {})
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    if (!node->has_parameter("disturbance.enabled")) {
      node->template declare_parameter<bool>("disturbance.enabled", false, descriptor);
    }
    const bool enabled = node->get_parameter("disturbance.enabled").as_bool();
    if (!node->has_parameter("disturbance.hierarchy_ratio")) {
      node->template declare_parameter<double>("disturbance.hierarchy_ratio", 0.3, descriptor);
    }
    if (!node->has_parameter("disturbance.norm_ratio")) {
      node->template declare_parameter<double>("disturbance.norm_ratio", 0.05, descriptor);
    }
    const double hierarchy_ratio = node->get_parameter("disturbance.hierarchy_ratio").as_double();
    const double norm_ratio = node->get_parameter("disturbance.norm_ratio").as_double();
    if (!std::isfinite(hierarchy_ratio) || hierarchy_ratio < 0 || !std::isfinite(norm_ratio) || norm_ratio < 0) {
      throw std::invalid_argument("Disturbance tolerance ratios must be finite and nonnegative");
    }
    if (!node->has_parameter("disturbance.settle_window")) {
      node->template declare_parameter<double>("disturbance.settle_window", 0.3, descriptor);
    }
    if (!node->has_parameter("disturbance.settle_speed")) {
      node->template declare_parameter<double>("disturbance.settle_speed", 0.01, descriptor);
    }
    if (!node->has_parameter("disturbance.settle_timeout")) {
      node->template declare_parameter<double>("disturbance.settle_timeout", 10.0, descriptor);
    }
    const double settle_window = node->get_parameter("disturbance.settle_window").as_double();
    const double settle_speed = node->get_parameter("disturbance.settle_speed").as_double();
    const double settle_timeout = node->get_parameter("disturbance.settle_timeout").as_double();
    if (!std::isfinite(settle_window) || settle_window < 0 || !std::isfinite(settle_speed) || settle_speed < 0 ||
      !std::isfinite(settle_timeout) || settle_timeout < 0)
    {throw std::invalid_argument("Disturbance settling parameters must be finite and nonnegative");}
    if (!node->has_parameter("disturbance.kinematic")) {
      node->template declare_parameter<bool>("disturbance.kinematic", false, descriptor);
    }
    const bool kinematic = enabled && node->get_parameter("disturbance.kinematic").as_bool();
    if (kinematic && !isolated) {
      throw std::invalid_argument("disturbance.kinematic is only available in task_priority_runtime");
    }

    timer_.reset();
    subscriber_.reset();
    service_.reset();
    std::scoped_lock lock(mutex);
    enabled_ = enabled;
    kinematic_ = kinematic;
    hierarchy_ratio_ = hierarchy_ratio;
    norm_ratio_ = norm_ratio;
    settle_window_ = settle_window;
    settle_speed_ = settle_speed;
    settle_timeout_ = settle_timeout;
    mutex_ = &mutex;
    state_ = &state;
    model_ = &model;
    backend_ = &backend;
    solver_ = &solver;
    manager_ = &manager;
    ready_ = std::move(ready);
    readiness_failures_ = std::move(readiness_failures);
    options_ = [node]() {return StpikCheckIO::read_options(node);};
    service_ = node->template create_service<Service>("~/inject_disturbance",
      [this](const Service::Request::SharedPtr request, Service::Response::SharedPtr response) {
        call(*request, *response);
      });
    if (!enabled) {return;}

    const std::string transport = "task_priority/check_cartesian_trajectory/disturbance";
    status_pub_ = rclcpp::create_publisher<Status>(node, transport + "/status",
      rclcpp::QoS(1).reliable().transient_local());
    result_pub_ = rclcpp::create_publisher<DisturbanceResult>(node, "~/disturbance_result",
      rclcpp::QoS(1).reliable().transient_local());
    subscriber_ = node->template create_subscription<DisturbanceAnchor>(
      transport + "/anchor", rclcpp::QoS(1).reliable(),
      [this](DisturbanceAnchor::ConstSharedPtr anchor) {receive(*anchor);});
    timer_ = node->create_wall_timer(std::chrono::milliseconds(10), [this] {poll();});
    simulated_command_ = Eigen::VectorXd::Zero(model->total_dofs());
    residual_ = Eigen::VectorXd::Zero(model->total_dofs());
  }

  // Called under the host's existing state mutex. Uses only pre-sized data
  // and never touches a ROS endpoint or a cloned backend.
  void simulate(WholeBodyState &, int64_t now_ns);
  void command(const WholeBodyState &, const TaskManager &, Eigen::VectorXd & velocity);
  bool owns_simulated_state() const {return simulated_;}
  void reset_simulation()
  {
    simulated_ = false;
    interrupt();
  }
  void remember_simulated_command(const Eigen::VectorXd & velocity)
  {
    if (simulated_) {simulated_command_ = velocity;}
  }
  void stop_simulated_command()
  {
    if (simulated_) {simulated_command_.setZero();}
  }
  void interrupt()
  {
    if (holding_) {end_ = End::Changed;}
  }

private:
  friend struct DisturbanceIOTestAccess;
  using Clock = std::chrono::steady_clock;
  enum class End { None, Reached, Released, Unsafe, Hierarchy, Timeout, Unavailable, Changed, Drift };
  struct Prepared
  {
    std::unique_ptr<DisturbancePlanner> planner;
    DisturbancePlan plan;
    std::string reason;
    double plan_seconds = 0.0;
  };

  void call(const Service::Request &, Service::Response &);
  void receive(const DisturbanceAnchor &);
  void poll();
  void capture();
  void finish(const std::string & reason, bool canceled, bool infeasible);
  bool start(Prepared &, std::string & reason);
  std::string unavailable_conditions() const;
  bool begin_application(const WholeBodyState &, int64_t now_ns);

  bool enabled_ = false, kinematic_ = false;
  double hierarchy_ratio_ = 0.3, norm_ratio_ = 0.05;
  double settle_window_ = 0.3, settle_speed_ = 0.01, settle_timeout_ = 10.0;
  std::mutex * mutex_ = nullptr;
  WholeBodyState * state_ = nullptr;
  std::shared_ptr<WholeBodyModel> * model_ = nullptr;
  KinematicsBackendPtr * backend_ = nullptr;
  HierarchySolver * solver_ = nullptr;
  std::unique_ptr<TaskManager> * manager_ = nullptr;
  std::function<bool()> ready_;
  std::function<std::string()> readiness_failures_;
  std::function<StpikOptions()> options_;

  // ROS callbacks are serialized by the default mutually exclusive group.
  uint64_t id_ = 0;
  std::optional<Service::Request> request_;
  std::optional<DisturbanceAnchor> anchor_;
  Clock::time_point last_anchor_, capture_at_, settle_started_, planning_started_, admission_deadline_;
  DisturbanceResult result_;
  std::shared_ptr<std::atomic_bool> canceled_;
  std::future<Prepared> worker_;
  std::optional<Prepared> prepared_;
  std::unique_ptr<DisturbancePlanner> planner_;
  const KinematicsBackend * captured_backend_ = nullptr;

  // Access to application state is serialized by the host mutex.
  bool holding_ = false, simulated_ = false, moved_ = false, settling_ = false;
  bool applying_ = false;
  DisturbanceSettling motion_;
  int64_t start_ns_ = 0;
  double start_drift_limit_ = 0.0;
  DisturbancePlan plan_;
  End end_ = End::None;
  Eigen::VectorXd simulated_command_, residual_;

  rclcpp::Publisher<Status>::SharedPtr status_pub_;
  rclcpp::Publisher<DisturbanceResult>::SharedPtr result_pub_;
  rclcpp::Subscription<DisturbanceAnchor>::SharedPtr subscriber_;
  rclcpp::Service<Service>::SharedPtr service_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace task_priority_kinematic_control
