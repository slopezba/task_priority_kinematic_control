#include "task_priority_kinematic_control/core/posture_cost.hpp"

#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "task_priority_kinematic_control/tasks/joint_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/self_collision_avoidance_task.hpp"
#include "task_priority_kinematic_control/tasks/stabilize_limits_task.hpp"
#include <algorithm>
#include <cmath>

namespace task_priority_kinematic_control
{
PostureCost::PostureCost(const PostureCostOptions & options, const WholeBodyState & origin,
  const Tasks & tasks, const std::vector<int> & base_axes)
: options_(options), origin_(origin), base_axes_(base_axes),
  joint_scale_(Eigen::VectorXd::Ones(origin.joint_positions.size())),
  gradient_(Eigen::RowVectorXd::Zero(base_axes.size() + origin.joint_positions.size())),
  risk_gradient_(gradient_.size())
{
  Eigen::VectorXd lower, upper;
  if (StpikTaskAccess::joint_bounds(tasks, lower, upper) && lower.size() == joint_scale_.size()) {
    joint_scale_ = (upper - lower).cwiseInverse();
  }
  for (const auto & task : tasks) {
    double weight = 1.0;
    if (dynamic_cast<JointLimitsTask *>(task.get())) {weight = options_.joints;}
    else if (dynamic_cast<StabilizeLimitsTask *>(task.get())) {weight = options_.stabilize;}
    else if (dynamic_cast<SelfCollisionAvoidanceTask *>(task.get())) {weight = options_.collision;}
    else if (dynamic_cast<FacingDistanceTask *>(task.get())) {weight = options_.facing_distance;}
    else if (dynamic_cast<FacingRollTask *>(task.get())) {weight = options_.facing_roll;}
    tasks_.push_back({task.get(), weight});
  }
}

PostureCost::Sample PostureCost::sample(const WholeBodyState & state, double roll_error,
  const Eigen::RowVectorXd * roll_gradient, const Residual & linearize, double activation_duration)
{
  Sample sample;
  const auto add = [&](double value, double weight, const auto & gradient) {
      sample.cost += weight * value * value;
      if (linearize && weight > 0.0) {linearize(value, weight, gradient);}
    };
  const double activation_weight = options_.activation_time * activation_duration;
  double deficit_weight = 0.0;
  const auto score_margin = [&](double deficit, const auto & row) {
      if (!(deficit > 0.0) || !std::isfinite(deficit)) {return;}
      const double inside = std::max(0.0, deficit - 1.0);
      // The smoothstep spans one activation-to-release width, centered at activation.
      const double x = std::clamp(deficit - 0.5, 0.0, 1.0);
      const double activation = x * x * (3.0 - 2.0 * x);
      const double risk = deficit_weight * inside * inside + options_.preferred_margin * deficit * deficit +
        activation_weight * activation;
      sample.activation += activation;
      sample.cost += risk;
      if (risk > 0.0 && linearize) {
        const double residual = std::sqrt(risk);
        const double slope = 2.0 * (deficit_weight * inside + options_.preferred_margin * deficit) +
          6.0 * activation_weight * x * (1.0 - x);
        risk_gradient_.noalias() = (slope / (2.0 * residual)) * row;
        linearize(residual, 1.0, risk_gradient_);
      }
    };
  const StpikTaskAccess::MarginVisitor visitor = [&score_margin](double deficit, double, const auto & row) {
      score_margin(deficit, row);
    };
  for (const auto & [task, weight] : tasks_) {
    deficit_weight = weight;
    StpikTaskAccess::visit_margins(*task, state, gradient_, bool(linearize), visitor, true);
  }

  const double pitch = state.base_rpy.y(), yaw = state.base_rpy.z();
  Eigen::Matrix3d euler_rates;
  const double cp = std::cos(pitch);
  euler_rates << std::cos(yaw) / cp, std::sin(yaw) / cp, 0,
    -std::sin(yaw), std::cos(yaw), 0,
    std::cos(yaw) * std::tan(pitch), std::sin(yaw) * std::tan(pitch), 1;
  for (int axis = 0; axis < 6; ++axis) {
    gradient_.setZero();
    for (size_t c = 0; c < base_axes_.size(); ++c) {
      const int dof = base_axes_[c];
      if (axis < 3) {gradient_(c) = dof == axis ? 1.0 / options_.translation_scale : 0.0;}
      else if (dof >= 3) {gradient_(c) = euler_rates(axis - 3, dof - 3);}
    }
    if (axis < 3) {
      add((state.base_position(axis) - origin_.base_position(axis)) / options_.translation_scale,
        options_.movement, gradient_);
    } else {
      const double delta = std::remainder(state.base_rpy(axis - 3) - origin_.base_rpy(axis - 3),
        2.0 * std::acos(-1.0));
      add(delta, options_.movement, gradient_);
      if (axis < 5) {add(state.base_rpy(axis - 3), options_.tilt, gradient_);}
    }
  }
  gradient_.setZero();
  for (Eigen::Index j = 0; j < joint_scale_.size(); ++j) {
    const auto c = base_axes_.size() + j;
    gradient_(c) = joint_scale_(j);
    add((state.joint_positions(j) - origin_.joint_positions(j)) * joint_scale_(j),
      options_.movement, gradient_);
    gradient_(c) = 0.0;
  }
  if (roll_gradient) {add(roll_error, options_.facing_roll, *roll_gradient);}
  else {sample.cost += options_.facing_roll * roll_error * roll_error;}
  return sample;
}
}  // namespace task_priority_kinematic_control
