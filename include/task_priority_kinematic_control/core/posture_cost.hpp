#pragma once

#include "task_priority_kinematic_control/core/common.hpp"
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace task_priority_kinematic_control
{
class TaskBase;

struct PostureCostOptions
{
  double movement = 0.05, tilt = 1.0, joints = 1.0, stabilize = 1.0;
  double collision = 1.0, facing_distance = 1.0, facing_roll = 1.0;
  double preferred_margin = 0.1, activation_time = 0.01;
  double translation_scale = 0.15;

  static constexpr std::pair<const char *, double PostureCostOptions::*> parameters[] = {
    {"movement_weight", &PostureCostOptions::movement}, {"tilt_weight", &PostureCostOptions::tilt},
    {"joint_weight", &PostureCostOptions::joints}, {"stabilize_weight", &PostureCostOptions::stabilize},
    {"self_collision_weight", &PostureCostOptions::collision},
    {"facing_distance_weight", &PostureCostOptions::facing_distance},
    {"facing_roll_weight", &PostureCostOptions::facing_roll},
    {"preferred_margin_weight", &PostureCostOptions::preferred_margin},
    {"activation_time_weight", &PostureCostOptions::activation_time},
    {"translation_scale", &PostureCostOptions::translation_scale}};
};

class PostureCost
{
public:
  using Tasks = std::vector<std::shared_ptr<TaskBase>>;
  using Residual = std::function<void(double, double, const Eigen::Ref<const Eigen::RowVectorXd> &)>;

  PostureCost(const PostureCostOptions &, const WholeBodyState & origin, const Tasks &,
    const std::vector<int> & base_axes);

  struct Sample {double cost = 0.0, activation = 0.0;};
  // Derivatives use generalized velocity coordinates. The local search scores one
  // second at the sampled posture. Rollouts and SQP integrate across their horizons.
  Sample sample(const WholeBodyState &, double roll_error = 0.0,
    const Eigen::RowVectorXd * roll_gradient = nullptr, const Residual & linearize = {},
    double activation_duration = 1.0);

private:
  struct WeightedTask {const TaskBase * task; double weight;};
  PostureCostOptions options_;
  const WholeBodyState & origin_;
  const std::vector<int> & base_axes_;
  std::vector<WeightedTask> tasks_;
  Eigen::VectorXd joint_scale_;
  Eigen::RowVectorXd gradient_, risk_gradient_;
};

}  // namespace task_priority_kinematic_control
