#pragma once
#include "task_priority_kinematic_control/core/initial_posture.hpp"
#include "sura_manipulation_actions/msg/facing_path.hpp"
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/multi_dof_joint_trajectory.hpp>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace task_priority_kinematic_control
{
// Direct transcription with SQP and STPIK validation. Knots are ordered as
// [world xyz, ZYX roll/pitch/yaw, controller joints].
struct NominalOptions
{
  double budget = 30.0;
  double knot_dt = 0.25;
  double max_knots = 60;
  double iterations = 30;
  double trust_position = 0.08;
  double trust_angle = 0.15;
  double trust_joint = 0.3;
  // Per equality row, in task units: metres for position, radians for angles.
  double equality_tolerance = 0.02;
  using EqualityBand = std::variant<double, std::vector<double>>;
  std::map<std::string, EqualityBand, std::less<>> equality_bands;
  double equality_convergence_rate = 1.0;  // 1/s when the controller gain is unavailable or zero.
  double relative_tolerance = 1e-3;
  unsigned patience = 2;
  double velocity_fraction = 0.8;
  double minimum_step = 0.001;
  double constraint_weight = 100.0;
  double regularization = 1e-4;
  double activation_tie_tolerance = 0.01;
  double smooth_weight = 1.0, soft_task_weight = 50.0;
  double path_band_fraction = 0.25;
  double hold_band = 0.01;  // Metres for translation, radians for orientation.
  std::vector<double> band_ladder{0.25, 0.5, 1.0};
  std::vector<double> hold_band_ladder{0.01, 0.03};
  bool global_fallback = true;
  bool valid(std::string & reason) const;
};

struct NominalPlan
{
  std::vector<double> times, progress;
  std::vector<Eigen::VectorXd> knots;
  std::vector<WholeBodyState> start_path;
  trajectory_msgs::msg::JointTrajectory joints;
  trajectory_msgs::msg::MultiDOFJointTrajectory base;
  sura_manipulation_actions::msg::FacingPath facing_path;
  std::string method, seed;
  int relaxation_step = -1;
  double path_band_fraction = 0.0, hold_band = 0.0;
  double seed_seconds = 0.0, sqp_seconds = 0.0, validation_seconds = 0.0;
  double cost = 0.0;
  std::string kept_reason, selection_reason;
  std::vector<std::string> prevention_task_ids;
  double prevention_before = 0.0, prevention_after = 0.0;
  double planned_activation = 0.0, incumbent_activation = 0.0;
  StpikAction::Result validation;
};

using NominalValidation = std::function<StpikAction::Result(
  const NominalPlan &, const StpikOptions &, const StpikCheck::Canceled &, const StpikCheck::Observer &)>;
using NominalFeedback = std::function<void(const std::string &)>;

// Empty nominal messages mean the controller should execute the validated seed directly.
NominalPlan optimize_nominal_trajectory(
  const StpikSnapshot & start, const Preparation::Goal & goal, const StpikOptions & simulation,
  const NominalOptions & options, const StpikCheck::Canceled & canceled,
  const NominalFeedback & feedback, const WholeBodyState * cost_origin = nullptr,
  const NominalValidation & validate = {}, std::optional<double> incumbent_cost = std::nullopt);
NominalPlan optimize_nominal_trajectory(
  const PosturePlan &, const NominalOptions &, const StpikCheck::Canceled &,
  const NominalFeedback &);

// Tracking request of `goal` carrying the nominal for robot_nominal.
StpikAction::Goal nominal_tracking_goal(const Preparation::Goal & goal, const NominalPlan & plan);
}  // namespace task_priority_kinematic_control
