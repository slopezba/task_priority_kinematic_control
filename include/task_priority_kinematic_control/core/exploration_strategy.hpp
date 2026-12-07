#pragma once

#include <Eigen/Core>

#include <functional>
#include <optional>

namespace task_priority_kinematic_control
{
struct ProgressProfile
{
  double speed;
  bool follow_incumbent;

  double at(double start, double advance, double fraction, double retreat_floor) const;
};

struct ExplorationCandidate
{
  ProgressProfile progress;
  std::optional<Eigen::VectorXd> perturbation;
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
  explicit PhysicalProgressStrategy(double advance) : advance_(advance) {}
  void generate(const Visit & visit, const Expired & expired) const override;

private:
  double advance_;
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
}  // namespace task_priority_kinematic_control
