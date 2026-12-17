#include "task_priority_kinematic_control/core/exploration_strategy.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

namespace task_priority_kinematic_control
{
ProgressPolicy parseProgressPolicy(const std::string & name)
{
  if (name.empty() || name == "full") {return ProgressPolicy::Full;}
  if (name == "monotone") {return ProgressPolicy::Monotone;}
  if (name == "hold") {return ProgressPolicy::Hold;}
  throw std::invalid_argument("Unknown progress_policy '" + name + "': expected full, monotone or hold");
}

bool applyProgressPolicy(ProgressPolicy policy, ProgressProfile & progress)
{
  if (policy == ProgressPolicy::Hold) {progress = {0.0, false};}
  return policy != ProgressPolicy::Monotone || progress.speed >= 0.0;
}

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
  if (policy_ == ProgressPolicy::Hold) {
    if (!expired()) {visit({{0.0, false}, std::nullopt});}
    return;
  }
  for (double speed : {1.0, 0.5, 0.0, -0.5}) {
    ProgressProfile progress{speed, false};
    if (!applyProgressPolicy(policy_, progress)) {continue;}
    if (advance_ == 0 && speed != 1.0) {continue;}
    if (expired()) {break;}
    visit({progress, std::nullopt});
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

void PostureStrategy::generate(const Visit & visit, const Expired & expired) const
{
  for (const double offset : offsets_) {
    if (expired()) {break;}
    visit({{1.0, true}, std::nullopt, sign_ * offset});
  }
}

void FreeRandomStrategy::generate(const Visit & visit, const Expired & expired) const
{
  if (!basis_.cols()) {return;}
  std::mt19937 engine(seed_);
  std::normal_distribution<double> gaussian;
  Eigen::VectorXd coordinates(basis_.cols());
  // Keep the coordinates Gaussian with an RMS direction norm of amplitude.
  const double scale = amplitude_ / std::sqrt(static_cast<double>(coordinates.size()));
  for (uint32_t i = 0; i < count_ && !expired(); ++i) {
    for (Eigen::Index j = 0; j < coordinates.size(); ++j) {coordinates(j) = gaussian(engine);}
    Eigen::VectorXd direction = basis_ * (scale * coordinates);
    visit({{1.0, true}, std::move(direction)});
  }
}

void FreeCombinationStrategy::generate(const Visit & visit, const Expired & expired) const
{
  uint32_t remaining = count_;
  for (Eigen::Index i = 0; i < basis_.cols(); ++i) {
    for (Eigen::Index j = i + 1; j < basis_.cols(); ++j) {
      for (double relative : {1.0, -1.0}) {
        for (double sign : {1.0, -1.0}) {
          if (!remaining || expired()) {return;}
          Eigen::VectorXd direction =
            (sign * amplitude_ / std::sqrt(2.0)) * (basis_.col(i) + relative * basis_.col(j));
          visit({{1.0, true}, std::move(direction)});
          --remaining;
        }
      }
    }
  }
}

void SvdStrategy::generate(const Visit & visit, const Expired & expired) const
{
  // Count singular vectors. Each contributes a positive and a negative probe.
  AxisStrategy({1.0, true}, directions_.leftCols(std::min<Eigen::Index>(count_, directions_.cols())),
    amplitude_).generate(visit, expired);
}

void CostGradientStrategy::generate(const Visit & visit, const Expired & expired) const
{
  if (expired()) {return;}
  Eigen::VectorXd direction = direction_();
  if (direction.norm() > 1e-12 && !expired()) {
    direction *= amplitude_ / direction.norm();
    visit({{1.0, true}, std::move(direction)});
  }
}

double projectionRatio(const Eigen::MatrixXd & basis, const Eigen::VectorXd & displacement)
{
  const double norm = displacement.norm();
  // Since Z is orthonormal, ||Z^T dq|| equals ||Z Z^T dq||.
  return norm <= 1e-12 ? 1.0 : std::clamp((basis.transpose() * displacement).norm() / norm, 0.0, 1.0);
}

std::vector<StrategyShare> adaptiveStrategyOrder(
  const std::vector<std::string> & names, const std::vector<uint32_t> & successes,
  double forward_rho, double backward_rho, double sigma_min, double singular_tolerance)
{
  const double weak_spectrum = 1.0 - std::clamp(sigma_min / (10 * singular_tolerance), 0.0, 1.0);
  const bool forward_enabled = std::find(names.begin(), names.end(), "forward_posture") != names.end();
  const bool backward_enabled = std::find(names.begin(), names.end(), "backward_posture") != names.end();
  const double posture_rho =
    std::max(forward_enabled ? forward_rho : 0.0, backward_enabled ? backward_rho : 0.0);
  const double free_bias = std::max(1.0 - posture_rho, weak_spectrum);
  std::vector<StrategyShare> order;
  for (size_t i = 0; i < names.size(); ++i) {
    const auto & name = names[i];
    if (name == "nominal") {continue;}  // Always evaluate the enabled baseline before exploration.
    double bias = 0;
    if (name == "forward_posture") {bias = forward_rho;}
    else if (name == "backward_posture") {bias = backward_rho;}
    else if (name == "svd" || name == "axis" || name == "free_random" ||
      name == "free_combination" || name == "cost_gradient")
    {bias = free_bias + 0.25 * weak_spectrum;}
    // Give each strategy a nonzero share. Near-singularity tips a tie toward
    // free probes. A logarithmic bonus rewards accepted segments with diminishing returns.
    order.push_back({i, (1.0 + 4.0 * bias) * (1.0 + std::log1p(successes[i]))});
  }
  std::stable_sort(order.begin(), order.end(),
    [](const StrategyShare & a, const StrategyShare & b) {return a.weight > b.weight;});
  return order;
}
}  // namespace task_priority_kinematic_control
