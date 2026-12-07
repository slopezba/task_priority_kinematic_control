#include "task_priority_kinematic_control/core/progress_reference.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"

#include "sura_manipulation_actions/facing_timing.hpp"

#include <stdexcept>
#include <utility>

namespace task_priority_kinematic_control
{
namespace sm = sura_manipulation_actions;

FramePoseReference::FramePoseReference(
  sm::CartesianPosePath path, const StpikAction::Goal & goal, const StpikOptions & options,
  const TaskBase * task, std::optional<sm::ProgressNominal> nominal)
: path_(std::move(path)),
  tolerance_(Eigen::Map<const sm::BaseCoordinates>(goal.path_tolerance.data())),
  axes_(Eigen::Quaterniond(goal.tolerance_orientation.w, goal.tolerance_orientation.x,
    goal.tolerance_orientation.y, goal.tolerance_orientation.z).toRotationMatrix()),
  numerical_tolerance_(options.numerical_tolerance),
  rejoin_position_tolerance_(options.rejoin_position_tolerance),
  rejoin_orientation_tolerance_(options.rejoin_orientation_tolerance),
  nominal_(std::move(nominal))
{
  if (const auto * pose = dynamic_cast<const FramePoseTask *>(task)) {
    activation_ = pose->activation();
  }
}

double FramePoseReference::duration() const {return path_.duration();}

void FramePoseReference::sample(
  double progress, double rate, Eigen::Isometry3d & pose, sm::BaseCoordinates & velocity) const
{
  pose = path_.atProgress(progress);
  velocity = path_.progressTangent() * rate;
}

double FramePoseReference::normalizedErrorSquared(double, const sm::BaseCoordinates & tracking_error) const
{
  return tracking_error.cwiseQuotient(tolerance_.cwiseMax(1e-6)).squaredNorm();
}

double FramePoseReference::measuredProgress(double previous, const sm::ToolPoses & measured) const
{
  return sm::measuredProgress(path_, previous, measured.left, axes_, activation_, tolerance_, 1.0);
}

void FramePoseReference::checkTrackingTube(double progress, double confirmed, double start) const
{
  if (progress != start && path_.progressTangent().cwiseProduct(activation_).norm() < 1e-12) {
    throw std::runtime_error("Progress unobservable on active task axes");
  }
  const auto lead = sm::cartesianTrackingError(
    path_.atProgress(progress), path_.atProgress(confirmed), axes_, activation_);
  if ((lead.cwiseAbs().array() > tolerance_.array() + numerical_tolerance_).any()) {
    throw std::runtime_error("Progress exceeds measured tip tracking tube");
  }
}

bool FramePoseReference::rejoined(double progress, const sm::ToolPoses & measured) const
{
  const auto target = path_.atProgress(progress);
  return (measured.left.translation() - target.translation()).norm() <= rejoin_position_tolerance_ &&
    Eigen::Quaterniond(measured.left.rotation()).angularDistance(Eigen::Quaterniond(target.rotation())) <=
    rejoin_orientation_tolerance_;
}

const sm::ProgressNominal * FramePoseReference::wholeBodyNominal() const
{
  return nominal_ ? &*nominal_ : nullptr;
}
FacingReference::FacingReference(const StpikAction::Goal & goal, const StpikOptions & options,
  double min_distance, std::optional<double> roll_band, sm::ProgressNominal nominal)
: nominal_(std::move(nominal)),
  duration_(goal.nominal_joints.points.empty() ? 0.0 :
    sm::baseTrajectorySeconds(goal.nominal_joints.points.back().time_from_start))
{
  std::string reason;
  if (!geometry_.init(goal, min_distance, roll_band, options.numerical_tolerance, reason)) {
    throw std::invalid_argument(reason);
  }
  if (!goal.facing_timing.empty()) {
    sm::facing::Timing timing;
    if (!timing.init(goal.facing_timing, reason)) {throw std::invalid_argument(reason);}
    duration_ = timing.duration();
  }
}

double FacingReference::normalizedErrorSquared(double progress, const sm::BaseCoordinates & error) const
{
  return geometry_.normalizedErrorSquared(progress, error);
}

double FacingReference::measuredProgress(double previous, const sm::ToolPoses & measured) const
{
  return geometry_.measuredProgress(previous, measured);
}

void FacingReference::checkTrackingTube(double progress, double confirmed, double) const
{
  if (!geometry_.withinLead(progress, confirmed)) {
    throw std::runtime_error("Progress exceeds measured facing tracking tube");
  }
}

bool FacingReference::rejoined(double progress, const sm::ToolPoses & measured) const
{
  return geometry_.rejoined(progress, measured);
}
}  // namespace task_priority_kinematic_control
