#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace task_priority_kinematic_control
{
enum class ProgressPolicy {Full, Monotone, Hold};

ProgressPolicy parseProgressPolicy(const std::string & name);

struct ProgressProfile
{
  double speed;
  bool follow_incumbent;

  double at(double start, double advance, double fraction, double retreat_floor) const;
};

// A held policy is passed here only while evaluating recovery candidates.
bool applyProgressPolicy(ProgressPolicy policy, ProgressProfile & progress);

struct ExplorationCandidate
{
  ProgressProfile progress;
  // Fixed generalized direction divided by S, projected onto the current Z at each step.
  std::optional<Eigen::VectorXd> perturbation;
  double posture_offset = 0.0;
};

class ExplorationStrategy
{
public:
  using Visit = std::function<void(const ExplorationCandidate &)>;
  using Expired = std::function<bool()>;

  virtual ~ExplorationStrategy() = default;
  // Visit each candidate synchronously so its rollout counts against the remaining budget.
  virtual void generate(const Visit & visit, const Expired & expired) const = 0;
};

class NominalStrategy final : public ExplorationStrategy
{
public:
  void generate(const Visit & visit, const Expired & expired) const override;
};

class PhysicalProgressStrategy final : public ExplorationStrategy
{
public:
  explicit PhysicalProgressStrategy(double advance, ProgressPolicy policy = ProgressPolicy::Full)
  : advance_(advance), policy_(policy) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  double advance_;
  ProgressPolicy policy_;
};

class AxisStrategy final : public ExplorationStrategy
{
public:
  AxisStrategy(ProgressProfile progress, const Eigen::MatrixXd & basis, double amplitude)
  : progress_(progress), basis_(basis), amplitude_(amplitude) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  ProgressProfile progress_;
  const Eigen::MatrixXd & basis_;
  double amplitude_;
};

class PostureStrategy final : public ExplorationStrategy
{
public:
  PostureStrategy(const std::vector<double> & offsets, double sign)
  : offsets_(offsets), sign_(sign) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  const std::vector<double> & offsets_;
  double sign_;
};

class FreeRandomStrategy final : public ExplorationStrategy
{
public:
  FreeRandomStrategy(const Eigen::MatrixXd & basis, double amplitude, uint32_t count, uint32_t seed)
  : basis_(basis), amplitude_(amplitude), count_(count), seed_(seed) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  const Eigen::MatrixXd & basis_;
  double amplitude_;
  uint32_t count_, seed_;
};

class FreeCombinationStrategy final : public ExplorationStrategy
{
public:
  FreeCombinationStrategy(const Eigen::MatrixXd & basis, double amplitude, uint32_t count)
  : basis_(basis), amplitude_(amplitude), count_(count) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  const Eigen::MatrixXd & basis_;
  double amplitude_;
  uint32_t count_;
};

class SvdStrategy final : public ExplorationStrategy
{
public:
  SvdStrategy(const Eigen::MatrixXd & directions, double amplitude, uint32_t count)
  : directions_(directions), amplitude_(amplitude), count_(count) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  const Eigen::MatrixXd & directions_;
  double amplitude_;
  uint32_t count_;
};

class CostGradientStrategy final : public ExplorationStrategy
{
public:
  using Direction = std::function<Eigen::VectorXd()>;
  CostGradientStrategy(Direction direction, double amplitude)
  : direction_(std::move(direction)), amplitude_(amplitude) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  Direction direction_;
  double amplitude_;
};

double projectionRatio(const Eigen::MatrixXd & basis, const Eigen::VectorXd & displacement);

struct StrategyShare
{
  size_t index;
  double weight;
};

std::vector<StrategyShare> adaptiveStrategyOrder(
  const std::vector<std::string> & names, const std::vector<uint32_t> & successes,
  double forward_rho, double backward_rho, double sigma_min, double singular_tolerance);
}  // namespace task_priority_kinematic_control
