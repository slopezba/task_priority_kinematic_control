#pragma once

#include <optional>

#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "sura_manipulation_actions/msg/disturbance_anchor.hpp"
#include "sura_manipulation_actions/msg/disturbance_result.hpp"
#include "sura_manipulation_actions/srv/inject_disturbance.hpp"

namespace task_priority_kinematic_control
{

using DisturbanceRequest = sura_manipulation_actions::srv::InjectDisturbance::Request;
using DisturbanceAnchor = sura_manipulation_actions::msg::DisturbanceAnchor;
using DisturbanceResult = sura_manipulation_actions::msg::DisturbanceResult;

inline constexpr double disturbance_norm_tolerance = 0.002;
inline constexpr double disturbance_hierarchy_tolerance = 0.002;
inline constexpr double disturbance_settle_time = 3.0;

enum class DisturbanceCompletion {Tracking, Reached, Released};

struct DisturbancePlan
{
  std::vector<WholeBodyState> path;
  Eigen::VectorXd lower, upper, velocity_limits;
  double duration = 0.0;
  bool fixed_base = false;
  size_t prefix_size = 0;
  bool preserve_hierarchy = false;
  bool relative_to_current = false;
  double reference_tolerance = 0.0;
  double hierarchy_tolerance = disturbance_hierarchy_tolerance;
  double tangent_tolerance = disturbance_norm_tolerance;
  double normal_tolerance = disturbance_norm_tolerance;
  // The request with a tool displacement resolved to its normal norm.
  DisturbanceRequest request;
  bool norms_match(const DisturbanceResult &, const DisturbanceRequest &) const;
  bool release_feasible(const DisturbanceResult &, const DisturbanceRequest &) const;
  DisturbanceCompletion relative_completion(double elapsed, double residual, bool stationary) const;
};

bool valid_disturbance_request(const DisturbanceRequest &, std::string & reason);

// Evaluates the frozen hierarchy against the global nominal. This class owns
// its cloned tasks and backend, so integration and reporting run off-loop.
class DisturbancePlanner
{
public:
  DisturbancePlanner(StpikSnapshot, const DisturbanceAnchor &, const StpikOptions &,
    double hierarchy_ratio = 0.3, double norm_ratio = 0.05);
  DisturbancePlan plan(const DisturbanceRequest &, bool live, const StpikCheck::Canceled & = {});
  void rebase(DisturbancePlan &, const WholeBodyState &, const DisturbanceRequest &, bool live);
  void measure(const WholeBodyState &, DisturbanceResult &);
  // The same scaled configuration metric used by the planner, with caller-owned storage.
  void difference(const WholeBodyState & target, const WholeBodyState & from,
    Eigen::Ref<Eigen::VectorXd> delta) const;
  void record_absolute_start(const WholeBodyState & state) {application_start_ = state;}

private:
  struct Sample
  {
    Eigen::MatrixXd jacobian, basis;
    Eigen::VectorXd error;
  };
  std::optional<Sample> initial_sample_;
  Sample evaluate(const WholeBodyState &, bool check_safety);
  Eigen::VectorXd error_to_nominal(const WholeBodyState &) const;
  Eigen::VectorXd difference(const WholeBodyState & target, const WholeBodyState & from) const;
  StpikSnapshot snapshot_;
  StpikOptions options_;
  HierarchySolver::Prefix prefix_;
  std::vector<TaskComputation> computations_;
  std::vector<bool> continuous_;
  WholeBodyState nominal_, applied_start_, application_start_;
  Eigen::MatrixXd application_basis_;
  std::optional<WholeBodyState> planned_end_;
  double hierarchy_ratio_, norm_ratio_;
  bool relative_to_current_ = false;
  Eigen::VectorXd lower_, upper_;
  std::vector<size_t> required_;
  // Tool of the Cartesian task, empty for facing.
  std::string tool_frame_;
  const TaskBase * tool_task_ = nullptr;
  Eigen::Vector3d tool_position(const WholeBodyState &) const;
};

}  // namespace task_priority_kinematic_control
