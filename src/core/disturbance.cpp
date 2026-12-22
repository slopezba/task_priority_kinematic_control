#include "task_priority_kinematic_control/core/disturbance.hpp"

#include "task_priority_kinematic_control/core/recovery_diagnostics.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "sura_manipulation_actions/base_trajectory_sampling.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace task_priority_kinematic_control
{
namespace sm = sura_manipulation_actions;
namespace
{
constexpr double integration_step = 0.01;
constexpr double two_pi = 6.2831853071795864769;
constexpr double max_duration = 20.0;
constexpr double max_tool_norm = 3.0;
using Vector = Eigen::VectorXd;

// Independently seeded coordinates with a specified mapping from the engine
// bits to doubles. Standard-library distributions can differ between hosts.
Vector direction(std::mt19937_64 & rng, Eigen::Index dofs)
{
  Vector u(dofs);
  for (Eigen::Index i = 0; i < dofs; ++i) {
    u(i) = 2.0 * static_cast<double>(rng() >> 11) * 0x1.0p-53 - 1.0;
  }
  return u;
}

// Choose the nonnegative displacement along the seeded ray from the current
// error that intersects the requested sphere. A wrong-side ray is infeasible.
double amplitude(const Vector & error, const Vector & ray, double norm, const char * component)
{
  if (ray.norm() < 1e-10) {
    if (std::abs(error.norm() - norm) <= disturbance_norm_tolerance && norm == 0.0) {return 0.0;}
    throw std::runtime_error(std::string("No seeded ") + component + " direction in the frozen hierarchy");
  }
  const double along = error.dot(ray);
  const double discriminant = norm * norm - (error - along * ray).squaredNorm();
  if (discriminant < -1e-12 || along + std::sqrt(std::max(0.0, discriminant)) < -1e-12) {
    throw std::runtime_error(std::string("Seeded ") + component + " ray cannot reach the requested norm");
  }
  return std::max(0.0, along + std::sqrt(std::max(0.0, discriminant)));
}

}  // namespace

bool DisturbancePlan::norms_match(const DisturbanceResult & measured, const DisturbanceRequest & request) const
{
  const double tangent = request.relative_to_current ? measured.applied_tangent_norm : measured.tangent_norm;
  const double normal = request.relative_to_current ? measured.applied_normal_norm : measured.normal_norm;
  return std::abs(tangent - request.tangent_norm) <= tangent_tolerance &&
    std::abs(normal - request.normal_norm) <= normal_tolerance;
}

bool DisturbancePlan::release_feasible(const DisturbanceResult & measured, const DisturbanceRequest & request) const
{
  return (relative_to_current || norms_match(measured, request)) &&
    (!preserve_hierarchy || measured.hierarchy_error_norm <= hierarchy_tolerance);
}

DisturbanceCompletion DisturbancePlan::relative_completion(double elapsed, double residual, bool stationary) const
{
  if (elapsed < duration) {return DisturbanceCompletion::Tracking;}
  if (stationary && residual <= reference_tolerance) {return DisturbanceCompletion::Reached;}
  if (elapsed >= duration + disturbance_settle_time) {return DisturbanceCompletion::Released;}
  return DisturbanceCompletion::Tracking;
}

bool valid_disturbance_request(const DisturbanceRequest & request, std::string & reason)
{
  const auto & mode = request.mode;
  if (mode == "cancel") {return true;}
  if (mode != "in_manifold" && mode != "off_manifold" && mode != "combined") {
    reason = "Expected in_manifold, off_manifold, combined or cancel"; return false;
  }
  if (!std::isfinite(request.trigger_progress) || request.trigger_progress > 1.0 ||
    !std::isfinite(request.tangent_norm) || request.tangent_norm < 0 ||
    !std::isfinite(request.normal_norm) || request.normal_norm < 0 ||
    !std::isfinite(request.tool_displacement) || request.tool_displacement < 0 ||
    !std::isfinite(request.duration) || request.duration < 0 || request.duration > max_duration)
  {reason = "Expected finite progress <= 1, nonnegative norms and duration in [0, 20] s"; return false;}
  if (request.tool_displacement > 0) {
    if (mode != "off_manifold" || !request.relative_to_current || request.normal_norm != 0 ||
      request.tangent_norm != 0)
    {
      reason = "tool_displacement requires off_manifold, relative_to_current and zero norms"; return false;
    }
    return true;
  }
  if ((mode == "in_manifold" && (request.tangent_norm <= 0 || request.normal_norm != 0 ||
      request.duration <= 0)) ||
    (mode == "off_manifold" && (request.normal_norm <= 0 || request.tangent_norm != 0)) ||
    (mode == "combined" && (request.tangent_norm <= 0 || request.normal_norm <= 0)))
  {reason = "Specify positive norms for the selected components and positive in_manifold duration"; return false;}
  return true;
}

DisturbancePlanner::DisturbancePlanner(
  StpikSnapshot snapshot, const DisturbanceAnchor & anchor, const StpikOptions & options,
  double hierarchy_ratio, double norm_ratio)
: snapshot_(std::move(snapshot)), options_(options), applied_start_(snapshot_.initial_state),
  application_start_(snapshot_.initial_state),
  hierarchy_ratio_(hierarchy_ratio), norm_ratio_(norm_ratio)
{
  if (!snapshot_.unavailable_reason.empty()) {throw std::runtime_error(snapshot_.unavailable_reason);}
  if (!snapshot_.backend || !snapshot_.model || !std::isfinite(anchor.position_scale) ||
    !std::isfinite(anchor.angle_scale) || anchor.position_scale <= 0 || anchor.angle_scale <= 0)
  {throw std::runtime_error("Invalid disturbance snapshot or scales");}

  const auto & model = *snapshot_.model;
  const auto names = model.all_joint_names();
  const auto & metadata = snapshot_.backend->joint_metadata();
  if (!metadata.empty() && metadata.size() != names.size()) {
    throw std::runtime_error("Joint metadata is not in controller order");
  }
  prefix_.locked_leading_dofs = anchor.fixed_base ? model.base_dofs() : 0;
  prefix_.scales = recoveryScales(model, metadata, anchor.position_scale, anchor.angle_scale);
  continuous_.resize(names.size(), false);
  lower_ = Vector::Constant(names.size(), -std::numeric_limits<double>::infinity());
  upper_ = -lower_;
  for (size_t i = 0; i < metadata.size(); ++i) {
    continuous_[i] = metadata[i].continuous;
    if (!continuous_[i]) {
      lower_(i) = metadata[i].lower;
      upper_(i) = metadata[i].upper;
    }
  }
  Vector lower, upper;
  if (StpikTaskAccess::joint_bounds(snapshot_.tasks, lower, upper) && lower.size() == lower_.size()) {
    lower_ = lower_.cwiseMax(lower);
    upper_ = upper_.cwiseMin(upper);
  }

  auto nominal_task = find_robot_nominal_task(snapshot_.tasks);
  std::string reason;
  if (!nominal_task || !nominal_task->enabled()) {throw std::runtime_error("robot_nominal is not enabled");}
  if (!apply_robot_nominal_reference(snapshot_.tasks, *nominal_task, anchor.command, reason, true)) {
    throw std::runtime_error("Frozen whole-body reference rejected: " + reason);
  }
  bool pose_found = anchor.pose_task.empty();
  size_t facing_found = 0;
  const TaskContext context{snapshot_.model, snapshot_.backend, {},
    [time = snapshot_.captured]() {return time;}};
  geometry_msgs::msg::PoseStamped target;
  target.header = anchor.command.header;
  target.pose = anchor.pose_target;
  for (size_t i = 0; i < snapshot_.tasks.size(); ++i) {
    auto & task = *snapshot_.tasks[i];
    StpikTaskAccess::bind(task, context);
    if (&task == nominal_task.get()) {prefix_.before_task = i;}
    if (!anchor.pose_task.empty() && task.id() == anchor.pose_task) {
      auto * pose = dynamic_cast<PoseTaskCommon *>(&task);
      if (!pose || !pose->enabled() || !pose->set_feedforward_option("auto_update_target_pose",
          rclcpp::Parameter("auto_update_target_pose", false), reason) || !pose->set_pose_goal(target))
      {throw std::runtime_error("Frozen Cartesian target rejected");}
      pose->clear_feedforward();
      if (const auto * frame = dynamic_cast<const FramePoseTask *>(pose)) {
        tool_frame_ = frame->frame_id();
        tool_task_ = pose;
      }
      pose_found = true;
      required_.push_back(i);
    }
    if (std::find(anchor.facing_tasks.begin(), anchor.facing_tasks.end(), task.id()) != anchor.facing_tasks.end()) {
      auto * facing = dynamic_cast<FacingTaskCommon *>(&task);
      if (!facing || !facing->enabled() || !facing->set_facing_reference(anchor.facing_target, reason)) {
        throw std::runtime_error("Frozen facing reference rejected: " + reason);
      }
      ++facing_found;
      if (StpikTaskAccess::facing_equality(*facing)) {required_.push_back(i);}
    }
  }
  if (!pose_found || facing_found != anchor.facing_tasks.size() ||
    std::any_of(required_.begin(), required_.end(), [this](size_t i) {return i >= prefix_.before_task;}))
  {throw std::runtime_error("Operational task is missing above robot_nominal");}

  // Frozen hold targets come from the command. The global geometric nominal
  // is used only for the configuration error, including during local streaming.
  const auto & global = anchor.nominal;
  if (global.joint_names != names || global.positions.size() != names.size() ||
    global.header.frame_id != model.world_frame())
  {throw std::runtime_error("Invalid global nominal joint order or frame");}
  const auto & p = global.base_pose.position;
  const auto & q = global.base_pose.orientation;
  Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
  nominal_.base_position = Eigen::Vector3d(p.x, p.y, p.z);
  nominal_.joint_positions = Eigen::Map<const Vector>(global.positions.data(), names.size());
  if (!nominal_.base_position.allFinite() || !nominal_.joint_positions.allFinite() ||
    !rotation.coeffs().allFinite() || rotation.norm() < 1e-9)
  {throw std::runtime_error("Nonfinite global nominal");}
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = rotation.normalized().toRotationMatrix();
  nominal_.base_rpy = sm::baseCoordinates(pose).tail<3>();

  computations_.resize(snapshot_.tasks.size());
  for (size_t i = 0; i < computations_.size(); ++i) {
    snapshot_.tasks[i]->prepare_computation(computations_[i]);
  }
}

DisturbancePlanner::Sample DisturbancePlanner::evaluate(const WholeBodyState & state, bool check_safety)
{
  if (check_safety) {
    for (Eigen::Index i = 0; i < state.joint_positions.size(); ++i) {
      if (state.joint_positions(i) < lower_(i) || state.joint_positions(i) > upper_(i)) {
        throw std::runtime_error("JOINT_LIMIT: " + snapshot_.model->all_joint_names()[i]);
      }
    }
  }
  snapshot_.backend->update(state);
  TaskManager::update_tasks_into(snapshot_.tasks, computations_, state, *snapshot_.backend);
  if (check_safety) {
    StpikAction::Result safety;
    safety.minimum_clearance = std::numeric_limits<double>::infinity();
    for (const auto & task : snapshot_.tasks) {
      if (!StpikTaskAccess::safety(*task, state, 0.0, safety)) {
        throw std::runtime_error(safety.code + ": " +
          (safety.message.empty() ? safety.task_id + "/" + safety.constraint : safety.message));
      }
    }
  }
  for (const size_t index : required_) {
    if (!computations_[index].active) {
      throw std::runtime_error("Frozen operational task is inactive: " + snapshot_.tasks[index]->id());
    }
  }
  HierarchySolver::Diagnostic diagnostic;
  snapshot_.solver.solve(computations_, &diagnostic, options_.singular_value_tolerance, &prefix_);
  if (!diagnostic.valid && diagnostic.failing_task < prefix_.before_task) {
    throw std::runtime_error(diagnostic.message);
  }

  Eigen::Index count = 0;
  for (size_t i = 0; i < prefix_.before_task; ++i) {
    if (computations_[i].active) {count += computations_[i].jacobian.rows();}
  }
  const Eigen::Index free = prefix_.scales.size() - prefix_.locked_leading_dofs;
  Sample sample{Eigen::MatrixXd(count, free), prefix_.basis.bottomRows(free), Vector(count)};
  count = 0;
  for (size_t i = 0; i < prefix_.before_task; ++i) {
    const auto & task = computations_[i];
    if (!task.active) {continue;}
    for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
      if (task.structural_zero_rows && task.jacobian.row(row).isZero(0.0)) {continue;}
      sample.jacobian.row(count) = task.jacobian.row(row).tail(free).cwiseProduct(
        prefix_.scales.tail(free).transpose());
      if (row >= task.error.size() || !std::isfinite(task.error(row))) {
        throw std::runtime_error("Invalid hierarchy residual");
      }
      sample.error(count++) = task.error(row);
    }
  }
  sample.jacobian.conservativeResize(count, Eigen::NoChange);
  sample.error.conservativeResize(count);
  return sample;
}

Eigen::VectorXd DisturbancePlanner::difference(
  const WholeBodyState & target, const WholeBodyState & from) const
{
  Vector delta(prefix_.scales.size());
  difference(target, from, delta);
  return delta;
}

void DisturbancePlanner::difference(const WholeBodyState & target, const WholeBodyState & from,
  Eigen::Ref<Eigen::VectorXd> delta) const
{
  const auto base = sm::cartesianTrackingError(pose_math::base_pose_from_state(target),
    pose_math::base_pose_from_state(from), Eigen::Matrix3d::Identity());
  const auto & axes = snapshot_.model->active_base_dofs();
  for (size_t i = 0; i < axes.size(); ++i) {delta(i) = base(axes[i]);}
  delta.head(prefix_.locked_leading_dofs).setZero();
  delta.tail(from.joint_positions.size()) = target.joint_positions - from.joint_positions;
  for (size_t i = 0; i < continuous_.size(); ++i) {
    if (continuous_[i]) {delta(axes.size() + i) = std::remainder(delta(axes.size() + i), two_pi);}
  }
  delta.array() /= prefix_.scales.array();
}

Eigen::VectorXd DisturbancePlanner::error_to_nominal(const WholeBodyState & state) const
{
  return difference(nominal_, state).tail(prefix_.scales.size() - prefix_.locked_leading_dofs);
}

Eigen::Vector3d DisturbancePlanner::tool_position(const WholeBodyState & state) const
{
  return pose_math::compute_tip_state(*snapshot_.backend, state, tool_frame_, tool_task_).pose.translation();
}

DisturbancePlan DisturbancePlanner::plan(
  const DisturbanceRequest & requested, bool live, const StpikCheck::Canceled & canceled)
{
  std::string reason;
  DisturbanceRequest request = requested;
  if (!valid_disturbance_request(request, reason) || request.mode == "cancel") {
    throw std::invalid_argument(reason.empty() ? "No disturbance requested" : reason);
  }
  const bool integrate_tangent = request.mode == "in_manifold";
  const auto & start = snapshot_.initial_state;
  relative_to_current_ = request.relative_to_current;
  applied_start_ = application_start_ = start;
  planned_end_.reset();
  initial_sample_ = evaluate(start, true);
  const auto & first = *initial_sample_;
  application_basis_ = first.basis;
  const Eigen::Index free = first.basis.rows();
  if (request.tool_displacement > 0) {
    if (tool_frame_.empty()) {throw std::runtime_error("tool_displacement requires a Cartesian pose task");}
    std::mt19937_64 ray_rng(request.seed);
    const Vector u = direction(ray_rng, free);
    Vector ray = u - recoveryTangent(first.basis, u);
    if (ray.norm() < 1e-10) {throw std::runtime_error("No seeded normal direction in the frozen hierarchy");}
    ray.normalize();
    const Eigen::Vector3d origin = tool_position(start);
    Vector velocity = Vector::Zero(prefix_.scales.size());
    const auto moved = [&](double norm) {
        auto state = start;
        velocity.tail(free) = norm * prefix_.scales.tail(free).cwiseProduct(ray);
        if (!integrate_kinematic_state(*snapshot_.model, velocity, 1.0, state)) {
          throw std::runtime_error("Nonfinite disturbed configuration");
        }
        return (tool_position(state) - origin).norm();
      };
    // Bracket the first crossing along the ray, then bisect it.
    double low = 0.0, high = 0.05;
    while (moved(high) < request.tool_displacement) {
      low = high;
      high += 0.05;
      if (high > max_tool_norm) {throw std::runtime_error("Seeded ray cannot reach the requested tool displacement");}
    }
    for (int i = 0; i < 40; ++i) {
      const double middle = 0.5 * (low + high);
      (moved(middle) < request.tool_displacement ? low : high) = middle;
    }
    request.normal_norm = high;
  }
  DisturbancePlan out;
  out.request = request;
  out.relative_to_current = request.relative_to_current;
  if (request.relative_to_current) {
    out.reference_tolerance = norm_ratio_ * std::max(request.tangent_norm, request.normal_norm);
    out.hierarchy_tolerance = std::max(disturbance_hierarchy_tolerance,
      first.error.norm() + hierarchy_ratio_ * std::max(request.tangent_norm, request.normal_norm));
    out.tangent_tolerance = std::max(disturbance_norm_tolerance, norm_ratio_ * request.tangent_norm);
    out.normal_tolerance = std::max(disturbance_norm_tolerance, norm_ratio_ * request.normal_norm);
  }
  if (integrate_tangent && first.error.norm() > out.hierarchy_tolerance) {
    throw std::runtime_error("Initial hierarchy error is too large for in_manifold");
  }
  Vector e = Vector::Zero(free);
  if (!request.relative_to_current) {e = error_to_nominal(start);}
  const Vector tangent_error = recoveryTangent(first.basis, e);
  const Vector normal_error = e - tangent_error;
  std::mt19937_64 rng(request.seed);
  const Vector u = direction(rng, free);
  Vector tangent = recoveryTangent(first.basis, u);
  const double initial_speed = tangent.norm();
  const Vector un = request.mode == "combined" ? direction(rng, free) : u;
  Vector normal = un - recoveryTangent(first.basis, un);
  if (initial_speed > 1e-10) {tangent.normalize();} else {tangent.setZero();}
  if (normal.norm() > 1e-10) {normal.normalize();} else {normal.setZero();}
  double a = request.tangent_norm > 0 ?
    amplitude(tangent_error, tangent, request.tangent_norm, "tangent") : 0.0;
  const double b = request.normal_norm > 0 ?
    amplitude(normal_error, normal, request.normal_norm, "normal") : 0.0;
  if (!request.relative_to_current && ((!request.tangent_norm && tangent_error.norm() > disturbance_norm_tolerance) ||
    (!request.normal_norm && normal_error.norm() > disturbance_norm_tolerance)))
  {throw std::runtime_error("Initial configuration already has error in the unrequested component");}

  out.fixed_base = prefix_.locked_leading_dofs != 0;
  out.preserve_hierarchy = integrate_tangent;
  out.prefix_size = prefix_.before_task;
  out.lower = lower_;
  out.upper = upper_;
  out.velocity_limits = snapshot_.solver.velocity_limits();
  if (out.velocity_limits.size() != prefix_.scales.size() ||
    !out.velocity_limits.allFinite() || (out.velocity_limits.array() <= 0).any())
  {throw std::runtime_error("Invalid runtime velocity limits");}
  const auto & metadata = snapshot_.backend->joint_metadata();
  for (size_t i = 0; i < metadata.size(); ++i) {
    const auto j = snapshot_.model->base_dofs() + i;
    if (metadata[i].velocity > 0) {
      out.velocity_limits(j) = std::min(out.velocity_limits(j), metadata[i].velocity);
    }
  }

  const double speed_bound = integrate_tangent ? u.norm() / initial_speed : 1.0;
  for (int attempt = 0; attempt < (integrate_tangent ? 6 : 1); ++attempt) {
    const double steps = std::max({1.0, std::ceil((a * speed_bound + b) / integration_step),
        integrate_tangent ? std::ceil(request.duration / 0.01) : 0.0});
    if (steps > 2000) {throw std::runtime_error("Disturbance exceeds the integration envelope");}
    const auto count = static_cast<size_t>(steps);
    out.path.clear();
    out.path.reserve(count + 1);
    out.path.push_back(start);
    auto state = start;
    Vector velocity = Vector::Zero(prefix_.scales.size());
    const Vector chord = a * tangent + b * normal;
    double minimum_duration = 0.0;
    for (size_t i = 0; i < count; ++i) {
      if (canceled && canceled()) {throw std::runtime_error("Disturbance canceled");}
      auto step = [&](const Vector & scaled, double fraction, WholeBodyState & body) {
          velocity.tail(free) = prefix_.scales.tail(free).cwiseProduct(scaled);
          if (!integrate_kinematic_state(*snapshot_.model, velocity, fraction, body)) {
            throw std::runtime_error("Nonfinite disturbed configuration");
          }
          if (out.fixed_base) {body.base_rpy = start.base_rpy;}
        };
      if (integrate_tangent) {
        const auto initial = evaluate(state, true);
        auto midpoint = state;
        step(a * recoveryTangent(initial.basis, u) / initial_speed, 0.5 / count, midpoint);
        const auto middle = evaluate(midpoint, true);
        step(a * recoveryTangent(middle.basis, u) / initial_speed, 1.0 / count, state);
      } else {
        // Evaluate each sample on the same straight scaled-coordinate ray.
        state = start;
        step(chord, static_cast<double>(i + 1) / count, state);
      }
      const auto sample = evaluate(state, true);
      if (integrate_tangent && (sample.basis.cols() != first.basis.cols() ||
        sample.error.norm() > out.hierarchy_tolerance))
      {throw std::runtime_error("In-manifold integration changed the active rank or left the hierarchy tolerance");}
      if (live) {
        const auto travel = difference(state, out.path.back()).cwiseProduct(prefix_.scales).eval();
        minimum_duration = std::max(minimum_duration,
          2.0 * count * travel.cwiseQuotient(out.velocity_limits).cwiseAbs().maxCoeff());
      }
      out.path.push_back(state);
    }
    out.duration = integrate_tangent ? request.duration : std::max(0.25, minimum_duration);
    if (live && (minimum_duration > out.duration || out.duration > max_duration)) {
      throw std::runtime_error("Reference cannot traverse the requested disturbance within velocity limits");
    }

    DisturbanceResult measured;
    measure(state, measured);
    measured.applied_tangent_norm = measured.achieved_tangent_norm;
    measured.applied_normal_norm = measured.achieved_normal_norm;
    const double measured_tangent = request.relative_to_current ? measured.applied_tangent_norm : measured.tangent_norm;
    if (integrate_tangent && std::abs(measured_tangent - request.tangent_norm) > 1e-5 &&
      measured_tangent > 1e-10 && attempt < 5)
    {
      a *= request.tangent_norm / measured_tangent;
      continue;
    }
    if (!out.norms_match(measured, request)) {
      throw std::runtime_error(request.relative_to_current ?
        "Terminal displacement norms miss the requested values at the capture-state projector" :
        "Terminal recovery norms miss the requested values at the disturbed-state projector");
    }
    planned_end_ = state;
    return out;
  }
  throw std::runtime_error("Could not scale the disturbance");
}

void DisturbancePlanner::rebase(DisturbancePlan & plan, const WholeBodyState & measured,
  const DisturbanceRequest & request, bool live)
{
  const auto initial = plan.path.front();
  const double size = std::max(request.tangent_norm, request.normal_norm);
  if (!(difference(measured, initial).norm() <= 2.0 * size)) {
    throw std::runtime_error("Measured state changed during preflight");
  }
  const Eigen::Matrix3d initial_rotation = pose_math::base_pose_from_state(initial).rotation();
  const Eigen::Matrix3d measured_rotation = pose_math::base_pose_from_state(measured).rotation();
  const auto rank = initial_sample_->basis.cols();
  Eigen::MatrixXd start_basis;
  const auto check = [&](const WholeBodyState & point, bool start = false) {
      auto sample = evaluate(point, true);
      if (plan.preserve_hierarchy && (sample.basis.cols() != rank ||
        sample.error.norm() > plan.hierarchy_tolerance))
      {throw std::runtime_error("Rebased path left the hierarchy tolerance or changed the active rank");}
      if (start) {start_basis = std::move(sample.basis);}
    };
  auto rebased = plan.path;
  for (size_t i = 0; i < rebased.size(); ++i) {
    auto & point = rebased[i];
    point.joint_positions = measured.joint_positions + (point.joint_positions - initial.joint_positions);
    point.base_position = measured.base_position + (point.base_position - initial.base_position);
    if (plan.fixed_base || i == 0) {
      point.base_rpy = measured.base_rpy;
    } else {
      Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
      pose.linear() = pose_math::base_pose_from_state(point).rotation() *
        initial_rotation.transpose() * measured_rotation;
      point.base_rpy = sm::baseCoordinates(pose).tail<3>();
    }
    if (i) {
      const auto & previous = rebased[i - 1];
      auto midpoint = previous;
      midpoint.joint_positions = 0.5 * (previous.joint_positions + point.joint_positions);
      midpoint.base_position = 0.5 * (previous.base_position + point.base_position);
      Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
      const Eigen::Quaterniond a(pose_math::base_pose_from_state(previous).rotation());
      const Eigen::Quaterniond b(pose_math::base_pose_from_state(point).rotation());
      pose.linear() = a.slerp(0.5, b).toRotationMatrix();
      midpoint.base_rpy = sm::baseCoordinates(pose).tail<3>();
      check(midpoint);
      const Vector travel = difference(point, previous).cwiseProduct(prefix_.scales);
      if (live && 2.0 * (plan.path.size() - 1) *
        travel.cwiseQuotient(plan.velocity_limits).cwiseAbs().maxCoeff() > plan.duration + 1e-12)
      {throw std::runtime_error("Rebased reference exceeds velocity limits");}
    }
    check(point, i == 0);
  }
  plan.path = std::move(rebased);
  applied_start_ = application_start_ = measured;
  application_basis_ = std::move(start_basis);
  planned_end_ = plan.path.back();
}

void DisturbancePlanner::measure(const WholeBodyState & state, DisturbanceResult & result)
{
  result.joint_names = snapshot_.model->all_joint_names();
  result.relative_to_current = relative_to_current_;
  if (!initial_sample_) {initial_sample_ = evaluate(snapshot_.initial_state, false);}
  const auto & initial = *initial_sample_;
  const Vector initial_error = error_to_nominal(snapshot_.initial_state);
  const Vector initial_tangent = recoveryTangent(initial.basis, initial_error);
  result.initial_tangent_norm = initial_tangent.norm();
  result.initial_normal_norm = (initial_error - initial_tangent).norm();
  result.initial_hierarchy_error_norm = initial.error.norm();
  const Vector delta = difference(state, applied_start_);
  const auto & basis = application_basis_.rows() == initial.basis.rows() ? application_basis_ : initial.basis;
  const Vector achieved = difference(state, application_start_).tail(basis.rows());
  const Vector achieved_tangent = recoveryTangent(basis, achieved);
  result.achieved_tangent_norm = achieved_tangent.norm();
  result.achieved_normal_norm = (achieved - achieved_tangent).norm();
  result.applied_tangent_norm = result.applied_normal_norm = 0.0;
  result.applied_tool_displacement = 0.0;
  if (!tool_frame_.empty()) {
    result.achieved_tool_displacement = (tool_position(state) - tool_position(application_start_)).norm();
    if (planned_end_) {
      result.applied_tool_displacement = (tool_position(*planned_end_) - tool_position(applied_start_)).norm();
    }
  }
  result.release_residual_norm = std::numeric_limits<double>::quiet_NaN();
  if (planned_end_) {
    const Vector displacement = difference(*planned_end_, applied_start_).tail(initial.basis.rows());
    const Vector applied_tangent = recoveryTangent(initial.basis, displacement);
    result.applied_tangent_norm = applied_tangent.norm();
    result.applied_normal_norm = (displacement - applied_tangent).norm();
    result.release_residual_norm = difference(*planned_end_, state).norm();
  }
  result.delta_joints.resize(result.joint_names.size());
  result.delta_base.fill(0.0);
  const auto & axes = snapshot_.model->active_base_dofs();
  for (size_t i = 0; i < axes.size(); ++i) {result.delta_base[axes[i]] = delta(i);}
  for (size_t i = 0; i < result.joint_names.size(); ++i) {
    result.delta_joints[i] = delta(axes.size() + i);
  }

  const auto sample = evaluate(state, false);
  const auto error = error_to_nominal(state);
  const auto diagnostics = recoveryDiagnostics(
    sample.jacobian, sample.error, error, Vector::Zero(error.size()), sample.basis);
  result.tangent_norm = diagnostics.e_t_norm;
  result.normal_norm = diagnostics.e_n_norm;
  result.hierarchy_error_norm = diagnostics.e_h_norm;
}

}  // namespace task_priority_kinematic_control
