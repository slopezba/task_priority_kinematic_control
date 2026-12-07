#include "task_priority_kinematic_control/core/exploration_strategy.hpp"

#include <algorithm>
#include <utility>

namespace task_priority_kinematic_control
{
double ProgressProfile::at(double start, double advance, double fraction, double retreat_floor) const
{
  return std::clamp(start + speed * advance * fraction, std::min(retreat_floor, start), 1.0);
}

void NominalStrategy::generate(const Visit & visit, const Expired &) const
{
  // The continuation always reaches the rollout, which checks its own budget.
  visit({{1.0, true}, std::nullopt});
}

void PhysicalProgressStrategy::generate(const Visit & visit, const Expired & expired) const
{
  for (double speed : {1.0, 0.5, 0.0, -0.5}) {
    if (advance_ == 0 && speed != 1.0) {continue;}
    if (expired()) {break;}
    visit({{speed, false}, std::nullopt});
  }
}

void AxisStrategy::generate(const Visit & visit, const Expired & expired) const
{
  // Each physical probe stays fixed while subsequent steps reproject it into their current basis.
  for (Eigen::Index i = 0; i < basis_.cols() && !expired(); ++i) {
    for (double sign : {1.0, -1.0}) {
      Eigen::VectorXd direction = sign * amplitude_ * basis_.col(i);
      visit({progress_, std::move(direction)});
      if (expired()) {break;}
    }
  }
}
}  // namespace task_priority_kinematic_control
