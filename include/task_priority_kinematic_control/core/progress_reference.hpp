#pragma once

#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "sura_manipulation_actions/progress_nominal.hpp"

namespace task_priority_kinematic_control
{
class ProgressReference
{
public:
  virtual ~ProgressReference() = default;

  virtual double duration() const = 0;
  virtual void sample(double progress, double rate, Eigen::Isometry3d & pose,
    sura_manipulation_actions::BaseCoordinates & velocity) const = 0;
  // The rollout supplies the tracking error in its tolerance coordinates.
  virtual double normalizedErrorSquared(
    const sura_manipulation_actions::BaseCoordinates & tracking_error) const = 0;
  virtual double measuredProgress(double previous, const Eigen::Isometry3d & measured) const = 0;
  // Reject advances beyond what the measured task state can confirm.
  virtual void checkTrackingTube(double progress, double confirmed, double start) const = 0;
  virtual bool rejoined(double progress, const Eigen::Isometry3d & measured) const = 0;

  // When supplied, the base reference is sampled together with the joint nominal.
  virtual const sura_manipulation_actions::ProgressNominal * wholeBodyNominal() const = 0;
};

class FramePoseReference final : public ProgressReference
{
public:
  FramePoseReference(sura_manipulation_actions::CartesianPosePath path,
    const StpikAction::Goal & goal, const StpikOptions & options,
    const TaskBase * task = nullptr,
    std::optional<sura_manipulation_actions::ProgressNominal> nominal = std::nullopt);

  double duration() const override;
  void sample(double progress, double rate, Eigen::Isometry3d & pose,
    sura_manipulation_actions::BaseCoordinates & velocity) const override;
  double normalizedErrorSquared(
    const sura_manipulation_actions::BaseCoordinates & tracking_error) const override;
  double measuredProgress(double previous, const Eigen::Isometry3d & measured) const override;
  void checkTrackingTube(double progress, double confirmed, double start) const override;
  bool rejoined(double progress, const Eigen::Isometry3d & measured) const override;
  const sura_manipulation_actions::ProgressNominal * wholeBodyNominal() const override;

private:
  sura_manipulation_actions::CartesianPosePath path_;
  sura_manipulation_actions::BaseCoordinates activation_ =
    sura_manipulation_actions::BaseCoordinates::Ones();
  sura_manipulation_actions::BaseCoordinates tolerance_;
  Eigen::Matrix3d axes_;
  double numerical_tolerance_;
  double rejoin_position_tolerance_;
  double rejoin_orientation_tolerance_;
  std::optional<sura_manipulation_actions::ProgressNominal> nominal_;
};
}  // namespace task_priority_kinematic_control
