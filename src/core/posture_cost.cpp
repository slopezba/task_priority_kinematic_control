#include "task_priority_kinematic_control/core/posture_cost.hpp"

#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include <algorithm>
#include <cmath>

namespace task_priority_kinematic_control
{
namespace
{
double task_weight(const PostureCostOptions::TaskWeights & weights,
  std::string_view task_id, double fallback)
{
  const auto it = weights.find(task_id);
  return it == weights.end() ? fallback : it->second;
}
}

PostureCostOptions::Weights PostureCostOptions::weights(std::string_view task_id) const
{
  static constexpr std::pair<std::string_view, double PostureCostOptions::*> defaults[] = {
    {"joint_limits", &PostureCostOptions::joints},
    {"stabilize_limits", &PostureCostOptions::stabilize},
    {"self_collision_avoidance", &PostureCostOptions::collision},
    {"Facing_distance", &PostureCostOptions::facing_distance},
    {"Facing_max_distance", &PostureCostOptions::facing_distance},
    {"Facing_roll", &PostureCostOptions::facing_roll}};
  const auto fallback = std::find_if(std::begin(defaults), std::end(defaults),
    [task_id](const auto & entry) {return entry.first == task_id;});
  return {
    task_weight(task_weights, task_id, fallback == std::end(defaults) ? 1.0 : this->*fallback->second),
    task_weight(task_activation_weights, task_id, activation_time),
    task_weight(task_preferred_margin_weights, task_id, preferred_margin)};
}

double PostureCostOptions::prevention_weight(std::string_view task_id) const
{
  return task_weight(task_prevention_weights, task_id, 1.0);
}

double PostureCostOptions::roll_weight(std::string_view task_id) const
{
  return task_weight(task_weights, task_id, facing_roll);
}

PostureCost::PostureCost(const PostureCostOptions & options, const WholeBodyState & origin,
  const Tasks & tasks, const std::vector<int> & base_axes, std::string_view roll_task_id)
: movement_(options.movement), tilt_(options.tilt), translation_scale_(options.translation_scale),
  roll_weight_(options.roll_weight(roll_task_id)), preventive_deficit_(options.preventive_deficit()),
  origin_(origin), base_axes_(base_axes),
  roll_index_(tasks.size()),
  joint_scale_(Eigen::VectorXd::Ones(origin.joint_positions.size())),
  gradient_(Eigen::RowVectorXd::Zero(base_axes.size() + origin.joint_positions.size())),
  risk_gradient_(gradient_.size())
{
  Eigen::VectorXd lower, upper;
  if (StpikTaskAccess::joint_bounds(tasks, lower, upper) && lower.size() == joint_scale_.size()) {
    joint_scale_ = (upper - lower).cwiseInverse();
  }
  tasks_.reserve(tasks.size());
  for (const auto & task : tasks) {
    const auto id = task->id();
    if (id == roll_task_id) {roll_index_ = tasks_.size();}
    tasks_.push_back({task.get(), options.weights(id)});
  }
}

std::string PostureCost::task_id(size_t index) const
{
  return tasks_[index].task->id();
}

bool PostureCost::task_enabled(size_t index) const
{
  return tasks_[index].task->enabled();
}

PostureCost::Sample PostureCost::sample(const WholeBodyState & state, double roll_error,
  const Eigen::RowVectorXd * roll_gradient, const Residual & linearize, double activation_duration,
  Sample * task_samples, bool secondary_only)
{
  Sample sample;
  Sample task_sample;
  const PostureCostOptions::Weights * weights = nullptr;
  const auto score_margin = [&](double deficit, double hard, const auto & row) {
      if (!(deficit > 0.0) || !std::isfinite(deficit)) {return;}
      const double inside = secondary_only ? 0.0 :
        std::max(0.0, deficit - (std::isfinite(hard) ? preventive_deficit_ : 1.0));
      // The smoothstep spans one activation-to-release width, centered at activation.
      const double x = std::clamp(deficit - 0.5, 0.0, 1.0);
      const double activation = x * x * (3.0 - 2.0 * x);
      const double activation_weight = secondary_only ? 0.0 : weights->activation_time * activation_duration;
      const double risk = weights->margin * inside * inside + weights->preferred_margin * deficit * deficit +
        activation_weight * activation;
      task_sample.activation += activation;
      task_sample.activation_cost_rate += weights->activation_time * activation;
      task_sample.cost += risk;
      if (risk > 0.0 && linearize) {
        const double residual = std::sqrt(risk);
        const double slope = 2.0 * (weights->margin * inside + weights->preferred_margin * deficit) +
          6.0 * activation_weight * x * (1.0 - x);
        risk_gradient_.noalias() = (slope / (2.0 * residual)) * row;
        linearize(residual, 1.0, risk_gradient_);
      }
    };
  const StpikTaskAccess::MarginVisitor visitor = score_margin;
  for (size_t i = 0; i < tasks_.size(); ++i) {
    const auto & [task, task_weights] = tasks_[i];
    weights = &task_weights;
    task_sample = {};
    if (!secondary_only || i != roll_index_) {
      StpikTaskAccess::visit_margins(*task, state, gradient_, bool(linearize), visitor, true);
    }
    sample.cost += task_sample.cost;
    sample.activation += task_sample.activation;
    sample.activation_cost_rate += task_sample.activation_cost_rate;
    if (task_samples) {task_samples[i] = task_sample;}
  }

  sample.cost += displacement(state, linearize, true);
  const double roll_cost = roll_weight_ * roll_error * roll_error;
  sample.cost += roll_cost;
  if (roll_gradient && linearize && roll_weight_ > 0.0) {
    linearize(roll_error, roll_weight_, *roll_gradient);
  }
  if (task_samples && roll_index_ < tasks_.size()) {task_samples[roll_index_].cost += roll_cost;}
  return sample;
}
double PostureCost::movement(const WholeBodyState & state, const Residual & linearize)
{
  return displacement(state, linearize, false);
}

double PostureCost::displacement(const WholeBodyState & state, const Residual & linearize,
  bool include_tilt)
{
  double cost = 0.0;
  const auto add = [&](double value, double weight, const auto & gradient) {
      cost += weight * value * value;
      if (linearize && weight > 0.0) {linearize(value, weight, gradient);}
    };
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
      if (axis < 3) {gradient_(c) = dof == axis ? 1.0 / translation_scale_ : 0.0;}
      else if (dof >= 3) {gradient_(c) = euler_rates(axis - 3, dof - 3);}
    }
    if (axis < 3) {
      add((state.base_position(axis) - origin_.base_position(axis)) / translation_scale_,
        movement_, gradient_);
    } else {
      const double delta = std::remainder(state.base_rpy(axis - 3) - origin_.base_rpy(axis - 3),
        2.0 * std::acos(-1.0));
      add(delta, movement_, gradient_);
      if (include_tilt && axis < 5) {add(state.base_rpy(axis - 3), tilt_, gradient_);}
    }
  }
  gradient_.setZero();
  for (Eigen::Index j = 0; j < joint_scale_.size(); ++j) {
    const auto c = base_axes_.size() + j;
    gradient_(c) = joint_scale_(j);
    add((state.joint_positions(j) - origin_.joint_positions(j)) * joint_scale_(j),
      movement_, gradient_);
    gradient_(c) = 0.0;
  }
  return cost;
}
}  // namespace task_priority_kinematic_control
