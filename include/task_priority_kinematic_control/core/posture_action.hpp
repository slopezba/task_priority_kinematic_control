#pragma once
#include "task_priority_kinematic_control/core/initial_posture.hpp"
#include "task_priority_kinematic_control/core/nominal_trajectory.hpp"
#include "task_priority_kinematic_control/core/cartesian_trajectory_coordinator.hpp"
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <atomic>
#include <optional>
#include <thread>

namespace task_priority_kinematic_control
{
class StpikCheckIO;

class PostureAction
{
public:
  using Handle = rclcpp_action::ServerGoalHandle<Preparation>;
  PostureAction(
    rclcpp_lifecycle::LifecycleNode::SharedPtr, std::mutex &, WholeBodyState &,
    std::shared_ptr<WholeBodyModel> &, KinematicsBackendPtr &, HierarchySolver &,
    TaskManager &, CartesianTrajectoryCoordinator &, StpikCheckIO &, std::function<bool()> ready);
  ~PostureAction();
  void interrupt() {cancel_ = true;}

private:
  void run(const std::shared_ptr<Handle> &, std::chrono::steady_clock::time_point request_time);
  PostureOptions settings() const;
  NominalOptions nominal_settings() const;
  void fill_nominal(const NominalPlan &, Preparation::Result &) const;
  void apply(PosturePlan &, const StpikCheck::Canceled &, Preparation::Result & result);
  rclcpp_lifecycle::LifecycleNode::SharedPtr node_;
  std::mutex & mutex_;
  WholeBodyState & state_;
  std::shared_ptr<WholeBodyModel> & model_;
  KinematicsBackendPtr & backend_;
  HierarchySolver & solver_;
  TaskManager & manager_;
  CartesianTrajectoryCoordinator & coordinator_;
  StpikCheckIO & checker_;
  std::function<bool()> ready_;
  std::atomic_bool busy_{false}, cancel_{false};
  std::optional<PosturePlan> plan_, checked_;
  bool checked_nominal_ = false;
  std::optional<NominalPlan> nominal_;
  rclcpp_action::Server<Preparation>::SharedPtr server_;
  std::thread worker_;
};
}
