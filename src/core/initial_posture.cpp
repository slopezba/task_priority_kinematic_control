#include "task_priority_kinematic_control/core/initial_posture.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "task_priority_kinematic_control/tasks/self_collision_avoidance_task.hpp"
#include "task_priority_kinematic_control/tasks/stabilize_limits_task.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "sura_manipulation_actions/facing_tracking.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"
#include "sura_manipulation_actions/facing_timing.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <sstream>

namespace task_priority_kinematic_control
{
namespace
{
using V = Eigen::VectorXd;
using Pose = geometry_msgs::msg::Pose;
namespace facing = sura_manipulation_actions::facing;
Pose message(const Eigen::Isometry3d & t)
{
  Pose p;
  p.position.x = t.translation().x();
  p.position.y = t.translation().y();
  p.position.z = t.translation().z();
  Eigen::Quaterniond q(t.linear());
  p.orientation.x = q.x();
  p.orientation.y = q.y();
  p.orientation.z = q.z();
  p.orientation.w = q.w();
  return p;
}
Eigen::Isometry3d transform(const Pose & p)
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  const auto & q = p.orientation;
  Eigen::Quaterniond r(q.w, q.x, q.y, q.z);
  t.translation() << p.position.x, p.position.y, p.position.z;
  if (!t.translation().allFinite() || std::abs(r.norm() - 1) > 1e-6 || !r.coeffs().allFinite())
  {throw std::runtime_error("Invalid posture pose");}
  t.linear() = r.normalized().toRotationMatrix();
  return t;
}
std::shared_ptr<TaskBase> find(const TaskList & tasks, const std::string & id)
{
  for (const auto & t:tasks) {
    if (t->id() == id) {
      return t;
    }
  }
  throw std::runtime_error("Missing posture task: " + id);
}
StpikAction::Goal tracking(const Preparation::Goal & g)
{
  StpikAction::Goal c;
  c.trajectory = g.trajectory;
  c.task_id = g.task_id;
  c.tip_frame = g.tip_frame;
  c.tolerance_orientation = g.tolerance_orientation;
  c.path_tolerance = g.path_tolerance;
  c.goal_tolerance = g.goal_tolerance;
  c.goal_time_tolerance = g.goal_time_tolerance;
  facing::TrackingParameters::fromGoal(g).write(c);
  return c;
}
}
bool tip_within(const Eigen::Isometry3d & measured, const Preparation::Goal & g,
  const TaskBase & task, double epsilon)
{
  const auto & q = g.tolerance_orientation;
  const Eigen::Matrix3d axes = Eigen::Quaterniond(q.w, q.x, q.y, q.z).toRotationMatrix();
  Eigen::Matrix<double, 6, 1> activation = Eigen::Matrix<double, 6, 1>::Ones();
  if (const auto * frame = dynamic_cast<const FramePoseTask *>(&task)) {activation = frame->activation();}
  const auto error = sura_manipulation_actions::cartesianTrackingError(
    transform(g.trajectory.start_pose), measured, axes, activation);
  return error.allFinite() && (error.cwiseAbs().array() <=
    Eigen::Map<const Eigen::Matrix<double, 6, 1>>(g.path_tolerance.data()).array() + epsilon).all();
}
bool posture_reached(
  const WholeBodyState & a, const WholeBodyState & b, const PostureOptions & options)
{
  const Eigen::Matrix3d rotation_error = pose_math::base_pose_from_state(a).linear() *
    pose_math::base_pose_from_state(b).linear().transpose();
  return (a.base_position - b.base_position).norm() < options.position_tolerance &&
         Eigen::AngleAxisd(rotation_error).angle() < options.orientation_tolerance &&
         (a.joint_positions - b.joint_positions).lpNorm<Eigen::Infinity>() < options.joint_tolerance;
}
bool needs_posture_transition(const PosturePlan & plan)
{
  return plan.move && (!plan.request.facing_path.points.empty() ||
    !posture_reached(plan.snapshot.initial_state, plan.target, plan.options));
}

namespace
{
bool legacy_posture_hold(const std::string & id)
{
  return id == "base_pose" || id == "left_arm_nominal" || id == "right_arm_nominal";
}
}

TaskList posture_command_tasks(const TaskList & tasks, const std::string & selected)
{
  // With a RobotNominalTask below the tool task the posture is streamed to it, and its
  // sync_tasks holds follow every reference. Otherwise the legacy holds are driven.
  TaskList below, legacy;
  std::shared_ptr<RobotNominalTask> nominal;
  bool below_selected = false;
  for (const auto & task : tasks) {
    if (task->id() == selected) {
      below_selected = true;
    } else if (below_selected) {
      below.push_back(task);
      if (!nominal) {nominal = std::dynamic_pointer_cast<RobotNominalTask>(task);}
      if (legacy_posture_hold(task->id())) {legacy.push_back(task);}
    }
  }
  if (!nominal) {return legacy;}
  TaskList commands{nominal};
  bool before_nominal = true;
  for (const auto & task : below) {
    if (task == nominal) {before_nominal = false; continue;}
    if (before_nominal && task->enabled()) {continue;}
    const auto & sync = nominal->sync_tasks();
    if (std::find(sync.begin(), sync.end(), task->id()) != sync.end()) {commands.push_back(task);}
  }
  return commands;
}

std::string posture_boundary(const TaskList & tasks, const std::string & selected)
{
  const auto nominal = find_robot_nominal_task(tasks);
  return nominal ? nominal->id() : selected;
}

TaskList prepare_tasks(const TaskList & tasks, const WholeBodyModel & m, const Preparation::Goal & g)
{
  if (!g.facing_path.points.empty()) {
    for (const auto & task : tasks) {
      if (std::find(g.facing_disabled_tasks.begin(), g.facing_disabled_tasks.end(), task->id()) !=
        g.facing_disabled_tasks.end())
      {task->set_enabled(false);}
    }
    if (g.facing_tasks.empty() || g.facing_tasks.front() != g.task_id) {
      throw std::runtime_error("Select the first facing follower as the posture geometry task");
    }
    TaskList followers;
    for (const auto & id : g.facing_tasks) {
      const auto task = std::dynamic_pointer_cast<FacingTaskCommon>(find(tasks, id));
      if (!task) {throw std::runtime_error("Expected a facing task: " + id);}
      task->set_enabled(true);
      if (!StpikTaskAccess::facing_guard(*task, g.facing_guard_tasks)) {followers.push_back(task);}
    }
    if (followers.empty() || followers.front()->id() != g.task_id) {
      throw std::runtime_error("Posture geometry task cannot be a facing guard");
    }
    return followers;
  }
  if (g.tip_frame != m.left_tip_frame() && (!m.has_right_arm() || g.tip_frame != m.right_tip_frame())) {
    throw std::runtime_error("Unknown tool frame");
  }
  const auto active = std::dynamic_pointer_cast<PoseTaskCommon>(find(tasks, g.task_id));
  if (!active || !active->enabled()) {throw std::runtime_error("Required pose task unavailable");}
  for (const auto & task : tasks) {
    if (!task->enabled() && (dynamic_cast<JointLimitsTask *>(task.get()) ||
      dynamic_cast<SelfCollisionAvoidanceTask *>(task.get()) ||
      dynamic_cast<StabilizeLimitsTask *>(task.get())))
    {throw std::runtime_error("Required safety task disabled: " + task->id());}
  }
  const auto commands = posture_command_tasks(tasks, g.task_id);
  const auto hold = transform(g.trajectory.start_pose);
  if (!commands.empty()) {
    if (const auto nominal = std::dynamic_pointer_cast<RobotNominalTask>(commands.front())) {
      // Drive the whole body: base x, y, z, yaw and every joint (roll/pitch stay with stabilize).
      std::vector<bool> activation(nominal->rows(), true);
      activation[3] = activation[4] = false;
      std::string error;
      active->capture_measured_target(hold);
      nominal->set_enabled(true);
      if (!nominal->set_joint_activation(activation, error)) {throw std::runtime_error(error);}
      return commands;
    }
  }
  for (const auto & task : commands) {
    if (task->id() == "base_pose") {
      if (!std::dynamic_pointer_cast<FramePoseTask>(task)) {
        throw std::runtime_error("Expected a FramePoseTask for base_pose");
      }
    } else {
      const auto & expected =
        task->id() == "left_arm_nominal" ? m.left_arm_joints() : m.right_arm_joints();
      if (!std::dynamic_pointer_cast<JointNominalTask>(task) ||
        task->build_status().joint_names != expected)
      {
        throw std::runtime_error("Invalid posture command task: " + task->id());
      }
    }
  }
  active->capture_measured_target(hold);
  for (const auto & task : commands) {
    task->set_enabled(true);
    if (auto arm = std::dynamic_pointer_cast<JointNominalTask>(task)) {
      arm->clear_velocity();
      std::string error;
      const auto count = arm->build_status().joint_names.size();
      if (!arm->set_joint_activation(std::vector<bool>(count, true), error)) {
        throw std::runtime_error(error);
      }
    }
  }
  return commands;
}

namespace
{
void posture_reference(
  const TaskList & commands, const WholeBodyModel & m, const WholeBodyState & start,
  const WholeBodyState & target, double f, double duration, PostureReferenceWorkspace & workspace)
{
  const double rate = 30.0 * f * f * (1.0 - f) * (1.0 - f) / duration;
  f = f * f * f * (10.0 + f * (-15.0 + 6.0 * f));
  sura_manipulation_actions::BaseCoordinates base_delta, base;
  base_delta << target.base_position - start.base_position, target.base_rpy - start.base_rpy;
  base << start.base_position, start.base_rpy;
  base += f * base_delta;
  workspace.joints.noalias() = start.joint_positions + f * (target.joint_positions - start.joint_positions);
  if (!commands.empty()) {
    if (const auto nominal = std::dynamic_pointer_cast<RobotNominalTask>(commands.front())) {
      workspace.joint_rates.noalias() = rate * (target.joint_positions - start.joint_positions);
      if (!apply_robot_nominal_reference(commands, *nominal, base, rate * base_delta,
          workspace.joints, workspace.joint_rates, workspace.error))
      {throw std::runtime_error("robot_nominal rejected the posture reference: " + workspace.error);}
      return;
    }
  }
  for (const auto & task : commands) {
    if (auto hold = std::dynamic_pointer_cast<FramePoseTask>(task)) {
      hold->capture_measured_target(sura_manipulation_actions::basePose(base));
    } else {
      const auto & names =
        task->id() == "left_arm_nominal" ? m.left_arm_joints() : m.right_arm_joints();
      workspace.legacy_target.clear();
      for (const auto & name : names) {
        workspace.legacy_target.push_back(workspace.joints(m.joint_index(name)));
      }
      if (!task->set_joint_target(workspace.legacy_target, workspace.error)) {
        throw std::runtime_error(workspace.error);
      }
    }
  }
}

void restore_posture_commands(const TaskList & commands, const TaskList & original)
{
  for (const auto & task : commands) {
    const auto source = find(original, task->id());
    task->set_enabled(source->enabled());
    if (std::dynamic_pointer_cast<JointNominalTask>(task) ||
      std::dynamic_pointer_cast<RobotNominalTask>(task))
    {
      std::string error;
      if (!task->set_joint_activation(source->build_status().joint_activation, error)) {
        throw std::runtime_error(error);
      }
    }
  }
}

void check_region(
  const TaskBase & task, const PostureRegion & region, double numerical_tolerance)
{
  for (Eigen::Index axis = 0; axis < region.limit.size(); ++axis) {
    const double measured = region.radial ? region.error.norm() : std::abs(region.error(axis));
    if (!std::isfinite(measured) || measured > region.limit(axis) + numerical_tolerance) {
      std::ostringstream detail;
      detail << "Higher-priority task " << task.id() << " exceeded "
             << (region.radial ? "norm limit" : "pose limit") << " on row " << axis
             << "; measured=" << measured << "; limit=" << region.limit(axis);
      throw std::runtime_error(detail.str());
    }
  }
}
// Region rows use the full masked error even when their set-based controller row releases.
class FrozenRows
{
public:
  FrozenRows(const TaskList & tasks, size_t count)
  : tasks_(tasks.begin(), tasks.begin() + count), rows_(count), initial_(count), regions_(count),
    frozen_(count, false), has_region_(count, false) {}

  double update(const std::vector<TaskComputation> & computations, bool linearize)
  {
    double drift = 0.0;
    for (size_t i = 0; i < tasks_.size(); ++i) {
      const auto & input = computations[i];
      auto & row = rows_[i];
      auto & region = regions_[i];
      if (!initialized_ && tasks_[i]->enabled()) {
        has_region_[i] = StpikTaskAccess::posture_region(*tasks_[i], region, true);
        frozen_[i] = has_region_[i] ? (region.always_active || input.active) :
          (input.active && !input.structural_zero_rows);
        if (frozen_[i]) {initial_[i] = has_region_[i] ? region.error : input.error;}
      } else if (has_region_[i]) {
        StpikTaskAccess::posture_region(*tasks_[i], region, true);
      }
      if (!frozen_[i]) {continue;}
      const auto & error = has_region_[i] ? region.error : input.error;
      if ((!has_region_[i] && !input.active) || error.size() != initial_[i].size() || !error.allFinite()) {
        return std::numeric_limits<double>::infinity();
      }
      row.desired_velocity = error - initial_[i];
      row.active = true;
      if (linearize) {row.jacobian = has_region_[i] ? region.jacobian : input.jacobian;}
      drift = std::max(drift, row.desired_velocity.lpNorm<Eigen::Infinity>());
    }
    initialized_ = true;
    return drift;
  }

  void check(const std::vector<TaskComputation> & computations, double tolerance, double numerical_tolerance)
  {
    const double drift = update(computations, false);
    for (size_t i = 0; i < tasks_.size(); ++i) {
      if (has_region_[i] && !regions_[i].always_active) {
        check_region(*tasks_[i], regions_[i], numerical_tolerance);
      }
      if (rows_[i].active && rows_[i].desired_velocity.lpNorm<Eigen::Infinity>() > tolerance) {
        throw std::runtime_error("Transition tracking tolerance exceeded for " + tasks_[i]->id());
      }
    }
    if (!std::isfinite(drift)) {throw std::runtime_error("A frozen transition task became unavailable");}
  }

  const std::vector<TaskComputation> & rows() const {return rows_;}

private:
  TaskList tasks_;
  std::vector<TaskComputation> rows_;
  std::vector<V> initial_;
  std::vector<PostureRegion> regions_;
  std::vector<bool> frozen_, has_region_;
  bool initialized_ = false;
};
}

StpikCheck::ValidateTasks validate_posture_hierarchy(
  const TaskList & tasks, const std::string & selected, double numerical_tolerance, double equality_tolerance)
{
  const auto end = std::find_if(tasks.begin(), tasks.end(), [&](const auto & task) {
    return task->id() == selected;
  });
  return [rows = FrozenRows(tasks, end - tasks.begin()), numerical_tolerance, equality_tolerance](
      const std::vector<TaskComputation> & computations) mutable {
      rows.check(computations, equality_tolerance + numerical_tolerance, numerical_tolerance);
    };
}

namespace
{
void describe_configuration(
  PostureSummary & summary, const WholeBodyModel & model, const WholeBodyState & target)
{
  summary.configuration.base.header.frame_id = model.world_frame();
  summary.configuration.base.pose = message(pose_math::base_pose_from_state(target));
  summary.configuration.joint_names = model.all_joint_names();
  summary.configuration.positions.assign(target.joint_positions.data(),
    target.joint_positions.data() + target.joint_positions.size());
}

void require_success(const StpikAction::Result & result)
{
  if (result.outcome == result.SUCCESS) {return;}
  const std::string detail = result.code + " at t=" + std::to_string(result.time_from_start) +
    " s [" + result.task_id + "/" + result.constraint + "]: " + result.message;
  throw std::runtime_error(detail);
}

struct FacingGeometry
{
  std::shared_ptr<FacingTaskCommon> task;
  facing::PureAxis left, right;
  facing::Path path;

  FacingGeometry(const TaskList & tasks, const Preparation::Goal & goal)
  : task(std::dynamic_pointer_cast<FacingTaskCommon>(find(tasks, goal.task_id)))
  {
    std::string error;
    if (!task || !facing::fromMessage(goal.facing_path, left, right, path, error)) {
      throw std::runtime_error("Invalid facing posture request: " + error);
    }
  }

  void frames(const KinematicsBackend & backend, FrameState & a, FrameState & b) const
  {
    using Side = FacingTaskCommon::Side;
    std::string error;
    if (!task->side_state(backend, Side::Left, a, error) ||
      !task->side_state(backend, Side::Right, b, error))
    {throw std::runtime_error(error);}
  }
};

// Apply a spatial increment in the controller's active coordinates.
void increment_state(const WholeBodyModel & model, const V & delta, double step, WholeBodyState & state)
{
  Eigen::Matrix<double, 6, 1> base = Eigen::Matrix<double, 6, 1>::Zero();
  const auto & axes = model.active_base_dofs();
  for (size_t i = 0; i < axes.size(); ++i) {base(axes[i]) = step * delta(i);}
  state.base_position += base.head<3>();
  const Eigen::Vector3d rotation = base.tail<3>();
  if (rotation.squaredNorm() > 0.0) {
    auto pose = pose_math::base_pose_from_state(state);
    pose.linear() = Eigen::AngleAxisd(rotation.norm(), rotation.normalized()) * pose.linear();
    state.base_rpy = sura_manipulation_actions::baseCoordinates(pose, state.base_rpy.z()).tail<3>();
  }
  state.joint_positions += step * delta.tail(state.joint_positions.size());
}
}  // namespace

struct StartPostureSpace::Impl
{
  explicit Impl(const PosturePlan & plan)
  : probe(StpikTaskAccess::clone(plan.snapshot)), options(plan.options), simulation(plan.simulation),
    rows(probe.tasks, count(probe.tasks, plan.request.task_id)), computations(probe.tasks.size())
  {
    if (!probe.unavailable_reason.empty()) {throw std::runtime_error(probe.unavailable_reason);}
    const auto time = probe.captured;
    const TaskContext context{probe.model, probe.backend, {}, [time] {return time;}};
    for (const auto & task : probe.tasks) {StpikTaskAccess::bind(*task, context);}
    const auto & goal = plan.request;
    const bool facing = !goal.facing_path.points.empty();
    const auto commands = prepare_tasks(probe.tasks, *probe.model, goal);
    if (facing) {
      const auto nominal = find_robot_nominal_task(probe.tasks);
      if (!nominal) {throw std::runtime_error("Facing posture requires RobotNominalTask");}
      nominal->set_enabled(true);
      const FacingGeometry geometry(probe.tasks, goal);
      const auto reference = facing::referenceMessage(geometry.left, geometry.right, geometry.path, 0.0, 0.0);
      std::vector<std::string> followers;
      followers.reserve(commands.size());
      for (const auto & task : commands) {followers.push_back(task->id());}
      const auto & state = probe.initial_state;
      RobotNominalTask::Coordinates base;
      base << state.base_position, state.base_rpy;
      std::vector<bool> mask(nominal->rows(), true);
      std::fill_n(mask.begin(), base.size(), false);
      std::string reason;
      if (!nominal->set_reference(base, RobotNominalTask::Coordinates::Zero(), state.joint_positions,
          V::Zero(state.joint_positions.size()), reason, mask) ||
        !nominal->set_facing_transition(probe.tasks, followers, reference, reason))
      {throw std::runtime_error(reason);}
    }
    if (!StpikTaskAccess::joint_bounds(probe.tasks, lower, upper) ||
      lower.size() != probe.initial_state.joint_positions.size())
    {throw std::runtime_error("Start posture optimization requires finite joint limits");}
    for (size_t i = 0; i < computations.size(); ++i) {
      probe.tasks[i]->prepare_computation(computations[i]);
    }
    regions.resize(probe.tasks.size());
    locked = facing || !options.move_base || simulation.fixed_base ? probe.model->base_dofs() : 0;
  }

  static size_t count(const TaskList & tasks, const std::string & selected)
  {
    const auto task = std::find_if(tasks.begin(), tasks.end(), [&](const auto & t) {return t->id() == selected;});
    const auto nominal = find_robot_nominal_task(tasks);
    const auto end = nominal ? std::find(tasks.begin(), tasks.end(), nominal) : tasks.end();
    if (task >= end) {throw std::runtime_error("Posture command must follow " + selected);}
    return nominal ? end - tasks.begin() : task - tasks.begin() + 1;
  }

  void linearize()
  {
    Eigen::Index i = 0;
    for (const auto & row : rows.rows()) {
      if (!row.active) {continue;}
      jacobian.middleRows(i, row.jacobian.rows()) = row.jacobian;
      residual.segment(i, row.jacobian.rows()) = row.desired_velocity;
      i += row.jacobian.rows();
    }
    jacobian.leftCols(locked).setZero();
    if (jacobian.rows()) {
      svd.compute(jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
      svd.setThreshold(simulation.singular_value_tolerance);
    }
  }

  StpikSnapshot probe;
  PostureOptions options;
  StpikOptions simulation;
  FrozenRows rows;
  std::vector<TaskComputation> computations;
  std::vector<PostureRegion> regions;
  V lower, upper;
  StpikAction::Result safety;
  Eigen::MatrixXd jacobian, projector;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd;
  V residual, coefficients, correction;
  size_t locked = 0;
};

StartPostureSpace::StartPostureSpace(const PosturePlan & plan) : impl_(std::make_unique<Impl>(plan))
{
  if (!std::isfinite(update(plan.snapshot.initial_state))) {
    throw std::runtime_error("Cannot evaluate frozen start posture");
  }
  auto & s = *impl_;
  Eigen::Index rows = 0;
  for (const auto & task : equalities()) {
    if (task.active) {rows += task.jacobian.rows();}
  }
  const Eigen::Index dofs = s.probe.model->total_dofs();
  s.jacobian.resize(rows, dofs);
  s.residual.resize(rows);
  s.projector.resize(dofs, dofs);
  s.correction.resize(dofs);
  s.coefficients.resize(std::min(rows, dofs));
}
StartPostureSpace::~StartPostureSpace() = default;
const TaskList & StartPostureSpace::tasks() const {return impl_->probe.tasks;}
const std::vector<TaskComputation> & StartPostureSpace::equalities() const {return impl_->rows.rows();}
const KinematicsBackend & StartPostureSpace::backend() const {return *impl_->probe.backend;}
size_t StartPostureSpace::locked_base_dofs() const {return impl_->locked;}

double StartPostureSpace::update(const WholeBodyState & state)
{
  auto & s = *impl_;
  s.probe.backend->update(state);
  TaskManager::update_tasks_into(s.probe.tasks, s.computations, state, *s.probe.backend);
  return s.rows.update(s.computations, true);
}

const Eigen::MatrixXd & StartPostureSpace::projector()
{
  auto & s = *impl_;
  s.linearize();
  s.projector.setIdentity();
  if (s.jacobian.rows()) {
    const auto normal = s.svd.matrixV().leftCols(s.svd.rank());
    s.projector.noalias() -= normal * normal.transpose();
  }
  s.projector.leftCols(s.locked).setZero();
  s.projector.topRows(s.locked).setZero();
  return s.projector;
}

bool StartPostureSpace::feasible(const WholeBodyState & state)
{
  auto & s = *impl_;
  if ((state.joint_positions.array() < s.lower.array()).any() ||
    (state.joint_positions.array() > s.upper.array()).any()) {return false;}
  for (size_t i = 0; i < s.probe.tasks.size(); ++i) {
    const auto & task = *s.probe.tasks[i];
    if (!StpikTaskAccess::safety(task, state, s.simulation.numerical_tolerance, s.safety)) {return false;}
    auto & region = s.regions[i];
    if (task.enabled() && StpikTaskAccess::posture_region(task, region) && !region.always_active) {
      try {check_region(task, region, s.simulation.numerical_tolerance);}
      catch (const std::runtime_error &) {return false;}
    }
  }
  return true;
}

bool StartPostureSpace::project(WholeBodyState & state)
{
  auto & s = *impl_;
  const double drift = std::min(s.options.nullspace_tolerance, s.simulation.singular_value_tolerance);
  double error = update(state);
  for (int i = 0; i < s.options.correction_iterations && std::isfinite(error) && error > drift; ++i) {
    s.linearize();
    const auto rank = s.svd.rank();
    auto coefficients = s.coefficients.head(rank);
    coefficients.noalias() = s.svd.matrixU().leftCols(rank).transpose() * s.residual;
    coefficients.array() /= s.svd.singularValues().head(rank).array();
    s.correction.noalias() = s.svd.matrixV().leftCols(rank) * coefficients;
    s.correction.head(s.locked).setZero();
    increment(state, s.correction, 1.0);
    error = update(state);
  }
  return error <= drift && feasible(state);
}

void StartPostureSpace::increment(WholeBodyState & state, const V & delta, double step) const
{
  increment_state(*impl_->probe.model, delta, step, state);
}

void describe_posture(PosturePlan & plan)
{
  describe_configuration(plan.summary, *plan.snapshot.model, plan.target);
}

void set_posture_path(PosturePlan & plan, std::vector<WholeBodyState> path)
{
  plan.path = std::move(path);
  plan.move = plan.path.size() >= 2;
  plan.target = plan.move ? plan.path.back() : plan.snapshot.initial_state;
}

void posture_path_reference(const TaskList & commands, const PosturePlan & plan, double time,
  PostureReferenceWorkspace & workspace)
{
  const auto count = plan.path.size() - 1;
  const double segment = std::clamp(time / plan.options.duration, 0.0, 1.0) * count;
  const auto index = std::min(static_cast<size_t>(segment), count - 1);
  posture_reference(commands, *plan.snapshot.model, plan.path[index], plan.path[index + 1],
    segment - index, plan.options.duration / count, workspace);
}

StpikAction::Goal facing_posture_check_goal(const PosturePlan & plan)
{
  StpikAction::Goal check;
  facing::copyCheckSettings(plan.request, check);
  check.simulate_tasks_enabled = true;
  if (!plan.move) {return check;}
  std::vector<double> times;
  std::vector<sura_manipulation_actions::BaseCoordinates> base;
  std::vector<V> joints;
  for (const auto & state : plan.path) {
    times.push_back(plan.options.duration * times.size() / (plan.path.size() - 1));
    base.push_back(sura_manipulation_actions::baseCoordinates(pose_math::base_pose_from_state(state)));
    joints.push_back(state.joint_positions);
  }
  std::string error;
  if (!sura_manipulation_actions::buildWholeBodyNominal(times, base, joints,
      plan.snapshot.model->all_joint_names(), plan.snapshot.model->world_frame(),
      check.transition_joints, check.transition_base, error))
  {throw std::runtime_error(error);}
  // Each segment stays on its chord. Derivatives at the knots are zero.
  for (auto & point : check.transition_joints.points) {
    std::fill(point.velocities.begin(), point.velocities.end(), 0.0);
    std::fill(point.accelerations.begin(), point.accelerations.end(), 0.0);
  }
  return check;
}

StpikAction::Goal posture_tracking_goal(const Preparation::Goal & g) {return tracking(g);}

namespace
{
StpikAction::Result settle_pose(const PosturePlan & p, const StpikCheck::Canceled & canceled,
  StpikSnapshot & sim)
{
  auto hold = tracking(p.request);
  hold.trajectory.target_pose = hold.trajectory.start_pose;
  hold.trajectory.duration = p.options.duration;
  hold.goal_tolerance = hold.path_tolerance;
  hold.goal_time_tolerance = p.options.settle;
  auto validate = validate_posture_hierarchy(sim.tasks, posture_boundary(sim.tasks, p.request.task_id),
    p.simulation.numerical_tolerance, p.options.equality_tolerance);
  const auto commands = prepare_tasks(sim.tasks, *sim.model, p.request);
  if (commands.empty()) {throw std::runtime_error("No posture command task below " + p.request.task_id);}
  PostureReferenceWorkspace workspace(p.target.joint_positions.size());
  // The snapshot is already isolated. Keep its tasks and their latches for the continuation.
  const auto report = StpikCheck::run(sim, hold, p.simulation, canceled, {},
    [&](const auto & state, double) {sim.initial_state = state;},
    [&](const auto &, double time) {posture_path_reference(commands, p, time, workspace);}, validate,
    nullptr, nullptr, false, [&](const WholeBodyState & state, double) {
      return posture_reached(state, p.target, p.options);
    });
  require_success(report);
  restore_posture_commands(commands, p.snapshot.tasks);
  sim.captured += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(report.time_from_start));
  return report;
}
}  // namespace

double transition_movement_cost(const PosturePlan & plan, const WholeBodyState * origin)
{
  if (!needs_posture_transition(plan)) {return 0.0;}
  PostureCost cost(plan.simulation.cost, origin ? *origin : plan.snapshot.initial_state,
    plan.snapshot.tasks, plan.snapshot.model->active_base_dofs());
  return cost.movement(plan.target);
}

StpikAction::Result recheck_posture(const PosturePlan & p, const StpikCheck::Canceled & canceled,
  const WholeBodyState * origin, const StpikAction::Goal * continuation,
  const StpikCheck::Observer & observe_continuation)
{
  const bool facing = !p.request.facing_path.points.empty();
  auto sim = StpikTaskAccess::clone(p.snapshot);
  auto goal = continuation ? *continuation :
    (facing ? facing_posture_check_goal(p) : tracking(p.request));
  std::optional<StpikAction::Result> transition_report;
  if (facing && p.move && continuation) {
    const auto transition = facing_posture_check_goal(p);
    goal.transition_joints = transition.transition_joints;
    goal.transition_base = transition.transition_base;
  } else if (!facing && needs_posture_transition(p)) {
    transition_report = settle_pose(p, canceled, sim);
  }
  auto report = StpikCheck::run(std::move(sim), goal, p.simulation, canceled, {},
    observe_continuation, {}, {}, nullptr, origin ? origin : &p.snapshot.initial_state, true);
  if (transition_report) {
    report.cost += transition_movement_cost(p, origin);
    report.minimum_clearance = std::min(report.minimum_clearance, transition_report->minimum_clearance);
    report.minimum_joint_margin = std::min(report.minimum_joint_margin, transition_report->minimum_joint_margin);
    report.peak_tilt = std::max(report.peak_tilt, transition_report->peak_tilt);
    report.smooth_activation_seconds += transition_report->smooth_activation_seconds;
    for (const auto & task : transition_report->task_costs) {
      if (task.smooth_activation_seconds == 0.0) {continue;}
      const double activation_cost =
        p.simulation.cost.weights(task.task_id).activation_time * task.smooth_activation_seconds;
      auto entry = std::find_if(report.task_costs.begin(), report.task_costs.end(),
        [&](const auto & item) {return item.task_id == task.task_id;});
      if (entry == report.task_costs.end()) {
        entry = report.task_costs.insert(entry, task);
        entry->smooth_activation_seconds = entry->cost = 0.0;
      }
      entry->smooth_activation_seconds += task.smooth_activation_seconds;
      entry->cost += activation_cost;
      report.cost += activation_cost;
    }
  }
  return report;
}

PosturePlan optimize_posture(
  StpikSnapshot snapshot, const Preparation::Goal & goal,
  const StpikOptions & simulation, const PostureOptions & options,
  const StpikCheck::Canceled & canceled, const std::function<void(unsigned)> & feedback,
  const StpikAction::Result * baseline, StpikTrace baseline_trace)
{
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(options.budget);
  PosturePlan best;
  best.snapshot = std::move(snapshot);
  if (!best.snapshot.model || !best.snapshot.backend || !best.snapshot.unavailable_reason.empty()) {
    throw std::runtime_error("Initial posture snapshot unavailable: " + best.snapshot.unavailable_reason);
  }
  best.request = goal;
  best.simulation = simulation;
  best.options = options;
  best.target = best.snapshot.initial_state;
  best.summary.baseline_cost = best.summary.cost = std::numeric_limits<double>::infinity();
  // A direct preparation request can still check its baseline, even at zero search budget.
  if (!goal.baseline_failed) {
    std::optional<StpikAction::Result> measured;
    if (!baseline) {
      measured = recheck_posture(best, [&] {
          return (canceled && canceled()) ||
            (options.budget > 0.0 && std::chrono::steady_clock::now() >= deadline);
        }, nullptr, nullptr, [&](const WholeBodyState & state, double time) {
          baseline_trace.append(state, time);
        });
      baseline = &*measured;
    }
    best.validation = *baseline;
    best.trace = std::move(baseline_trace);
    if (baseline->outcome == baseline->SUCCESS && std::isfinite(baseline->cost)) {
      sura_manipulation_actions::copyStpikMetrics(*baseline, best.summary);
      best.summary.level = "stpik";
      best.summary.baseline_feasible = true;
      best.summary.baseline_cost = best.summary.cost;
      best.summary.incumbent_task_costs = best.summary.task_costs;
    }
  }
  describe_posture(best);
  if (options.budget <= 0.0) {
    best.summary.kept_reason = "Initial posture budget is zero";
    return best;
  }

  const auto stop = [&] {return (canceled && canceled()) || std::chrono::steady_clock::now() >= deadline;};
  best.summary.kept_reason = best.summary.baseline_feasible ?
    "No feasible null-space step lowered the rollout cost" : "No initial posture passed validation";
  try {
    StartPostureSpace space(best);
    if (space.projector().norm() <= simulation.singular_value_tolerance) {
      best.summary.kept_reason = "Primary tasks have no null space";
      return best;
    }
    const auto & measured = best.snapshot.initial_state;
    const auto & axes = best.snapshot.model->active_base_dofs();
    const auto dofs = static_cast<Eigen::Index>(best.snapshot.model->total_dofs());
    std::optional<FacingGeometry> geometry;
    if (!goal.facing_path.points.empty()) {geometry.emplace(space.tasks(), goal);}
    const auto roll_id = geometry ? StpikTaskAccess::roll_cost_id(
      StpikTaskAccess::facing_roll_task(space.tasks(), goal.facing_tasks, goal.facing_guard_tasks),
      goal.task_id) : "";
    PostureCost cost(simulation.cost, measured, space.tasks(), axes, roll_id);
    Eigen::RowVectorXd roll_gradient(dofs);
    FrameState left, right;
    const auto local_cost = [&](const WholeBodyState & state, const PostureCost::Residual & residual = {}) {
        double roll = 0.0;
        if (geometry) {
          geometry->frames(space.backend(), left, right);
          const auto rows = facing::evaluate(left.pose, right.pose, left.jacobian, right.jacobian,
            geometry->left, geometry->right, geometry->path.knots().back().reference,
            geometry->task->min_distance());
          if (rows.roll_valid) {roll = rows.error(4); roll_gradient = -rows.jacobian.row(4);}
          else {roll_gradient.setZero();}
        }
        return cost.sample(state, roll, geometry ? &roll_gradient : nullptr, residual).cost;
      };

    struct Candidate
    {
      double cost;
      std::vector<WholeBodyState> path;
      const char * source;
      StpikTrace trace;
    };
    const auto order = [](const Candidate & a, const Candidate & b) {return a.cost < b.cost;};
    std::vector<Candidate> global, shortlist;
    const auto retained_samples = std::max({1u, options.refine_best, options.nominal_seeds});
    PosturePlan candidate = best;
    candidate.simulation.dt = std::min(simulation.screening_dt, simulation.stall_window);
    const double fine_ratio = std::max(1.0, candidate.simulation.dt / simulation.dt);
    double screening_seconds = 0.0;
    unsigned evaluations = 0, samples_evaluated = 0;
    const auto time_for_screening = [&] {
        const double reserve = global.empty() && shortlist.empty() ? 0.0 : screening_seconds * fine_ratio;
        return !stop() && std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count() >
          screening_seconds + reserve;
      };
    const auto screen = [&](const char * source, std::vector<Candidate> & results, size_t limit) {
        const auto start = std::chrono::steady_clock::now();
        candidate.target = candidate.path.back();
        candidate.move = true;
        try {
          StpikTrace trace;
          StpikCheck::Observer observe;
          if (&results == &global && options.nominal_seeds > 0) {
            observe = [&](const WholeBodyState & state, double time) {trace.append(state, time);};
          }
          const auto report = recheck_posture(candidate, stop, nullptr, nullptr, observe);
          if (report.outcome == report.SUCCESS && std::isfinite(report.cost)) {
            const auto where = std::lower_bound(results.begin(), results.end(), report.cost,
              [](const auto & item, double value) {return item.cost < value;});
            if (where != results.end() || results.size() < limit) {
              results.insert(where, {report.cost, candidate.path, source, std::move(trace)});
              if (results.size() > limit) {results.pop_back();}
            }
          }
        } catch (const std::runtime_error &) {
          // A rejected screen never changes the incumbent.
        }
        screening_seconds = std::max(screening_seconds,
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        ++evaluations;
        if (feedback) {feedback(evaluations);}
      };

    // As in the layered search, spread deterministic samples over the reachable self-motion
    // manifold. Take short projected steps so the sampled endpoint has a transition path.
    V velocity = best.snapshot.solver.velocity_limits();
    if (!simulation.velocity_limits.empty()) {
      velocity = velocity.cwiseMin(Eigen::Map<const V>(simulation.velocity_limits.data(), dofs));
    }
    constexpr double quintic_peak_rate = 1.875;
    const double search_time = options.duration / quintic_peak_rate;
    std::mt19937 random(std::mt19937::default_seed);
    std::uniform_real_distribution<double> unit(-1.0, 1.0), fraction(0.0, 1.0);
    V direction(dofs), projected(dofs), gradient(dofs);
    WholeBodyState current = measured, trial = measured;
    const auto sampling_start = std::chrono::steady_clock::now();
    const double local_screens = (1.0 + options.refine_best) * options.max_candidates;
    const auto sampling_deadline = sampling_start + (deadline - sampling_start) *
      (options.samples / (options.samples + local_screens));
    const auto sample_stop = [&] {return !time_for_screening() || std::chrono::steady_clock::now() >= sampling_deadline;};
    for (unsigned sample = 0; sample < options.samples && !sample_stop(); ++sample) {
      if (sample % 2 == 0) {
        for (Eigen::Index i = 0; i < dofs; ++i) {direction(i) = velocity(i) * unit(random);}
      } else {
        direction = -direction;
      }
      const double scale = fraction(random);
      double travel = search_time * scale * scale;
      current = measured;
      candidate.path.assign(1, measured);
      while (travel > 0.0 && !sample_stop()) {
        if (!std::isfinite(space.update(current))) {break;}
        projected.noalias() = space.projector() * direction;
        const double speed = projected.lpNorm<Eigen::Infinity>();
        if (speed <= simulation.numerical_tolerance) {break;}
        const double velocity_ratio = projected.cwiseQuotient(velocity).lpNorm<Eigen::Infinity>();
        if (velocity_ratio > 1.0) {projected /= velocity_ratio;}
        const double step = std::min(travel, options.radius / projected.lpNorm<Eigen::Infinity>());
        trial = current;
        space.increment(trial, projected, step);
        if (!space.project(trial)) {break;}
        candidate.path.push_back(trial);
        current = trial;
        travel -= step;
      }
      if (candidate.path.size() >= 2 && time_for_screening()) {
        ++samples_evaluated;
        screen("ip_sampled", global, retained_samples);
      }
    }

    const auto refinement_start = std::chrono::steady_clock::now();
    best.summary.ip_sampling_seconds = std::chrono::duration<double>(refinement_start - sampling_start).count();
    best.summary.samples_evaluated = samples_evaluated;
    const PostureCost::Residual gradient_row = [&](double residual, double weight, const auto & row) {
        gradient.noalias() += (2.0 * weight * residual) * row.transpose();
      };
    const auto refine = [&](const std::vector<WholeBodyState> & seed, const char * source) {
        candidate.path = seed;
        current = candidate.path.back();
        auto screened_size = candidate.path.size();
        const auto start_evaluations = evaluations;
        double step = options.radius;
        while (step >= options.minimum_step && time_for_screening()) {
          if (!std::isfinite(space.update(current))) {break;}
          gradient.setZero();
          const double value = local_cost(current, gradient_row);
          projected.noalias() = -space.projector() * gradient;
          const double speed = projected.lpNorm<Eigen::Infinity>();
          if (speed <= simulation.numerical_tolerance) {break;}
          trial = current;
          space.increment(trial, projected, step / speed);
          if (!space.project(trial) || !(local_cost(trial) < value)) {
            step *= 0.5;
            continue;
          }
          candidate.path.push_back(trial);
          current = trial;
          if ((candidate.path.size() - seed.size()) % options.screening_stride == 0) {
            screen(source, shortlist, options.max_candidates);
            screened_size = candidate.path.size();
            if (evaluations - start_evaluations == options.max_candidates) {return;}
          }
        }
        if (candidate.path.size() != screened_size && time_for_screening()) {
          screen(source, shortlist, options.max_candidates);
        }
      };
    refine({measured}, "ip_local");
    for (size_t i = 0; i < std::min<size_t>(options.refine_best, global.size()) && time_for_screening(); ++i) {
      refine(global[i].path, "ip_sampled");
    }

    const auto validation_start = std::chrono::steady_clock::now();
    best.summary.ip_refinement_seconds = std::chrono::duration<double>(validation_start - refinement_start).count();
    candidate.simulation = simulation;
    for (size_t i = 0; i < std::min<size_t>(options.nominal_seeds, global.size()); ++i) {
      best.sampled_seeds.push_back({global[i].path, std::move(global[i].trace)});
    }
    for (size_t i = 0; i < std::min<size_t>(std::max(1u, options.refine_best), global.size()); ++i) {
      shortlist.push_back(std::move(global[i]));
    }
    std::sort(shortlist.begin(), shortlist.end(), order);
    const auto finalists = std::min<size_t>(options.refine_best, shortlist.size());
    for (size_t i = 0; i < finalists && !stop(); ++i) {
      // The unvalidated screens only decide how much more fine validation to spend.
      if (best.move && best.summary.cost <= shortlist[i].cost) {break;}
      auto & entry = shortlist[i];
      set_posture_path(candidate, std::move(entry.path));
      ++best.summary.ip_candidates_validated;
      try {
        StpikTrace trace;
        const auto report = recheck_posture(candidate, stop, nullptr, nullptr,
          [&](const WholeBodyState & state, double time) {trace.append(state, time);});
        if (report.outcome != report.SUCCESS || !std::isfinite(report.cost) ||
          !(report.cost < best.summary.cost)) {continue;}
        best.validation = report;
        best.trace = std::move(trace);
        sura_manipulation_actions::copyStpikMetrics(report, best.summary);
        best.summary.level = "ip";
        best.summary.start_posture_source = entry.source;
        best.summary.transition_movement_cost = transition_movement_cost(candidate);
        best.summary.kept_reason.clear();
        set_posture_path(best, std::move(candidate.path));
        describe_posture(best);
      } catch (const std::runtime_error &) {
        // A coarse pass is only a shortlist entry.
      }
    }
    best.summary.ip_validation_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - validation_start).count();
  } catch (const std::runtime_error & error) {
    if (!best.move) {best.summary.kept_reason = error.what();}
  }
  if (canceled && canceled()) {throw std::runtime_error("Posture search canceled");}
  if (!best.move && stop()) {best.summary.kept_reason = "Planning budget exhausted during posture search";}
  return best;
}
}  // namespace task_priority_kinematic_control
