#pragma once

#include "task_priority_kinematic_control/core/common.hpp"
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace task_priority_kinematic_control
{
class TaskBase;

struct PostureCostOptions
{
  using TaskWeights = std::map<std::string, double, std::less<>>;

  double movement = 0.05, tilt = 1.0, joints = 1.0, stabilize = 1.0;
  double collision = 1.0, facing_distance = 1.0, facing_roll = 1.0;
  double preferred_margin = 0.1, activation_time = 0.01;
  double translation_scale = 0.15;
  // Fraction of the activation-to-release width to leave beyond activation.
  double activation_margin = 1.0;
  double preventive_deficit() const {return 1.0 - activation_margin;}
  TaskWeights task_weights, task_activation_weights, task_preferred_margin_weights, task_prevention_weights;
  std::vector<std::string> prevention_exclude{"Facing_roll"};
  double prevention_weight(std::string_view task_id) const;

  struct Weights {double margin, activation_time, preferred_margin;};
  Weights weights(std::string_view task_id) const;
  double roll_weight(std::string_view task_id) const;

  static constexpr std::pair<const char *, double PostureCostOptions::*> parameters[] = {
    {"movement_weight", &PostureCostOptions::movement}, {"tilt_weight", &PostureCostOptions::tilt},
    {"joint_weight", &PostureCostOptions::joints}, {"stabilize_weight", &PostureCostOptions::stabilize},
    {"self_collision_weight", &PostureCostOptions::collision},
    {"facing_distance_weight", &PostureCostOptions::facing_distance},
    {"facing_roll_weight", &PostureCostOptions::facing_roll},
    {"preferred_margin_weight", &PostureCostOptions::preferred_margin},
    {"activation_time_weight", &PostureCostOptions::activation_time},
    {"translation_scale", &PostureCostOptions::translation_scale}};

  static constexpr std::pair<const char *, TaskWeights PostureCostOptions::*> task_parameters[] = {
    {"task_weights", &PostureCostOptions::task_weights},
    {"task_activation_weights", &PostureCostOptions::task_activation_weights},
    {"task_preferred_margin_weights", &PostureCostOptions::task_preferred_margin_weights},
    {"task_prevention_weights", &PostureCostOptions::task_prevention_weights}};
};

class PostureCost
{
public:
  using Tasks = std::vector<std::shared_ptr<TaskBase>>;
  using Residual = std::function<void(double, double, const Eigen::Ref<const Eigen::RowVectorXd> &)>;

  PostureCost(const PostureCostOptions &, const WholeBodyState & origin, const Tasks &,
    const std::vector<int> & base_axes, std::string_view roll_task_id = {});

  struct Sample
  {
    double cost = 0.0, activation = 0.0, activation_cost_rate = 0.0;
  };
  size_t task_count() const {return tasks_.size();}
  std::string task_id(size_t index) const;
  bool task_enabled(size_t index) const;
  // Derivatives use generalized velocity coordinates. The local search scores one
  // second at the sampled posture. Rollouts and SQP integrate across their horizons.
  // When supplied, task_samples has task_count() entries in task_id() order.
  Sample sample(const WholeBodyState &, double roll_error = 0.0,
    const Eigen::RowVectorXd * roll_gradient = nullptr, const Residual & linearize = {},
    double activation_duration = 1.0, Sample * task_samples = nullptr, bool secondary_only = false);
  double movement(const WholeBodyState &, const Residual & linearize = {});

private:
  double displacement(const WholeBodyState &, const Residual &, bool include_tilt);
  struct WeightedTask {const TaskBase * task; PostureCostOptions::Weights weights;};
  double movement_, tilt_, translation_scale_, roll_weight_, preventive_deficit_;
  const WholeBodyState & origin_;
  const std::vector<int> & base_axes_;
  std::vector<WeightedTask> tasks_;
  size_t roll_index_;
  Eigen::VectorXd joint_scale_;
  Eigen::RowVectorXd gradient_, risk_gradient_;
};

}  // namespace task_priority_kinematic_control
