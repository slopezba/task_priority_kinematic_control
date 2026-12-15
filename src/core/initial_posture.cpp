#include "task_priority_kinematic_control/core/initial_posture.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "sura_manipulation_actions/facing_tracking.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"
#include "sura_manipulation_actions/facing_timing.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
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
V coords(const WholeBodyState & s)
{
  V v(6 + s.joint_positions.size());
  v << s.base_position, s.base_rpy, s.joint_positions;
  return v;
}
WholeBodyState with_coordinates(WholeBodyState s, const V & x)
{
  s.base_position = x.head<3>();
  s.base_rpy = x.segment<3>(3);
  s.joint_positions = x.tail(s.joint_positions.size());
  s.joint_velocities.setZero();
  return s;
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
  for (const auto & task : below) {
    const auto & sync = nominal->sync_tasks();
    if (std::find(sync.begin(), sync.end(), task->id()) != sync.end()) {commands.push_back(task);}
  }
  return commands;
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
  if (!active || !active->enabled() || !find(tasks, "stabilize")->enabled()) {
    throw std::runtime_error("Required pose/level tasks unavailable");
  }
  for (const auto & id : {"joint_limits", "self_collision_avoidance", "stabilize_limits"}) {
    if (!find(tasks, id)->enabled()) {
      throw std::runtime_error(std::string("Required safety task disabled: ") + id);
    }
  }
  const auto commands = posture_command_tasks(tasks, g.task_id);
  const auto hold = transform(g.trajectory.start_pose);
  if (!commands.empty()) {
    if (const auto nominal = std::dynamic_pointer_cast<RobotNominalTask>(commands.front())) {
      // Enabled holds that robot_nominal does not retarget would fight the posture.
      bool below_selected = false;
      for (const auto & task : tasks) {
        if (task->id() == g.task_id) {below_selected = true; continue;}
        if (!below_selected || !task->enabled() || !legacy_posture_hold(task->id())) {continue;}
        if (std::find(commands.begin(), commands.end(), task) == commands.end()) {
          throw std::runtime_error("Posture over robot_nominal: enabled hold " + task->id() +
            " must be listed in tasks.robot_nominal.sync_tasks");
        }
      }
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

void posture_reference(
  const TaskList & commands, const WholeBodyModel & m, const WholeBodyState & start,
  const WholeBodyState & target, double f, double duration)
{
  f = std::clamp(f, 0., 1.);
  // Quintic profile s(f) and its time derivative ds/dt = s'(f) / duration.
  const double rate = duration > 0. ? 30. * f * f * (1. - f) * (1. - f) / duration : 0.;
  const V delta = coords(target) - coords(start);
  f = f * f * f * (10. + f * (-15. + 6. * f));
  const auto ref = with_coordinates(start, coords(start) + f * delta);
  if (!commands.empty()) {
    if (const auto nominal = std::dynamic_pointer_cast<RobotNominalTask>(commands.front())) {
      const V x = coords(ref), velocity = rate * delta;
      const auto joints = static_cast<Eigen::Index>(ref.joint_positions.size());
      std::string error;
      // The commands list holds the sync_tasks, which are retargeted with the reference.
      if (!apply_robot_nominal_reference(commands, *nominal, x.head<6>(), velocity.head<6>(),
          x.tail(joints), velocity.tail(joints), error))
      {
        throw std::runtime_error("robot_nominal rejected the posture reference: " + error);
      }
      return;
    }
  }
  for (const auto & task : commands) {
    if (auto base = std::dynamic_pointer_cast<FramePoseTask>(task)) {
      base->capture_measured_target(pose_math::base_pose_from_state(ref));
    } else {
      const auto & names =
        task->id() == "left_arm_nominal" ? m.left_arm_joints() : m.right_arm_joints();
      std::vector<double> values;
      std::string error;
      for (const auto & name : names) {
        values.push_back(ref.joint_positions(m.joint_index(name)));
      }
      if (!task->set_joint_target(values, error)) {throw std::runtime_error(error);}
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

namespace
{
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
}

StpikCheck::ValidateTasks validate_posture_hierarchy(
  const TaskList & tasks, const std::string & selected, double numerical_tolerance, double equality_tolerance)
{
  const auto end = std::find_if(tasks.begin(), tasks.end(), [&](const auto & task) {
    return task->id() == selected;
  });
  TaskList higher(tasks.begin(), end);
  return [higher = std::move(higher), numerical_tolerance, equality_tolerance, initial = std::vector<V>{}](
      const std::vector<TaskComputation> & computations) mutable {
      const bool first = initial.empty();
      if (first) {initial.resize(higher.size());}
      for (size_t i = 0; i < higher.size(); ++i) {
        const auto & task = *higher[i];
        if (!task.enabled()) {continue;}
        PostureRegion region;
        if (StpikTaskAccess::posture_region(task, region)) {
          if (region.always_active) {
            if (first) {initial[i] = region.error;}
            region.limit(0) = std::max(equality_tolerance, initial[i].norm());
          }
          check_region(task, region, numerical_tolerance);
          continue;
        }
        const auto & computation = computations.at(i);
        if (!computation.active || computation.structural_zero_rows) {continue;}
        const V error = computation.error.cwiseAbs();
        if (first) {initial[i] = error;}
        for (Eigen::Index row = 0; row < error.size(); ++row) {
          // Allow the existing tracking error to settle without requiring a perfect
          // starting measurement or allowing the nominal motion to worsen it.
          const double start_error = row < initial[i].size() ? initial[i](row) : 0.0;
          const double limit = std::max(equality_tolerance, start_error) + numerical_tolerance;
          if (!std::isfinite(error(row)) || error(row) > limit) {
            std::ostringstream detail;
            detail << "Higher-priority task " << task.id() << " exceeded tracking tolerance"
                   << " on row " << row << "; measured=" << error(row) << "; limit=" << limit;
            throw std::runtime_error(detail.str());
          }
        }
      }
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
void increment(const WholeBodyModel & model, const V & delta, double step, WholeBodyState & state)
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

void posture_path_reference(const TaskList & commands, const PosturePlan & plan, double time)
{
  const auto count = plan.path.size() - 1;
  const double segment = std::clamp(time / plan.options.duration, 0.0, 1.0) * count;
  const auto index = std::min(static_cast<size_t>(segment), count - 1);
  posture_reference(commands, *plan.snapshot.model, plan.path[index], plan.path[index + 1],
    segment - index, plan.options.duration / count);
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

StpikSnapshot posture_snapshot(const PosturePlan & p)
{
  auto sim = StpikTaskAccess::clone(p.snapshot);
  if (p.move && p.request.facing_path.points.empty()) {
    const auto commands = prepare_tasks(sim.tasks, *sim.model, p.request);
    posture_path_reference(commands, p, p.options.duration);
    restore_posture_commands(commands, p.snapshot.tasks);
  }
  sim.initial_state = p.target;
  sim.initial_state.joint_velocities.setZero();
  return sim;
}

namespace
{
StpikAction::Result settle_pose(const PosturePlan & p, const StpikCheck::Canceled & canceled,
  WholeBodyState & reached)
{
  auto sim = StpikTaskAccess::clone(p.snapshot);
  auto hold = tracking(p.request);
  hold.trajectory.target_pose = hold.trajectory.start_pose;
  hold.trajectory.duration = p.options.duration + p.options.settle;
  hold.goal_tolerance = hold.path_tolerance;
  hold.goal_time_tolerance = 0.0;
  auto validate = validate_posture_hierarchy(sim.tasks, p.request.task_id,
    p.simulation.numerical_tolerance, p.options.equality_tolerance);
  const auto commands = prepare_tasks(sim.tasks, *sim.model, p.request);
  if (commands.empty()) {throw std::runtime_error("No posture command task below " + p.request.task_id);}
  const auto report = StpikCheck::run(std::move(sim), hold, p.simulation, canceled, {},
    [&](const auto & state, double) {reached = state;},
    [&](const auto &, double time) {posture_path_reference(commands, p, time);}, validate);
  require_success(report);
  if (!posture_reached(reached, p.target, p.options)) {
    throw std::runtime_error("Repositioning failed to settle within the posture tolerance");
  }
  return report;
}
}  // namespace

StpikAction::Result recheck_posture(const PosturePlan & p, const StpikCheck::Canceled & canceled,
  const WholeBodyState * origin, const StpikAction::Goal * continuation,
  const StpikCheck::Observer & observe_continuation)
{
  const bool facing = !p.request.facing_path.points.empty();
  auto sim = facing ? StpikTaskAccess::clone(p.snapshot) : posture_snapshot(p);
  auto goal = continuation ? *continuation :
    (facing ? facing_posture_check_goal(p) : tracking(p.request));
  std::optional<StpikAction::Result> transition_report;
  if (facing && p.move && continuation) {
    const auto transition = facing_posture_check_goal(p);
    goal.transition_joints = transition.transition_joints;
    goal.transition_base = transition.transition_base;
  } else if (!facing && p.move) {
    transition_report = settle_pose(p, canceled, sim.initial_state);
  }
  auto report = StpikCheck::run(std::move(sim), goal, p.simulation, canceled, {},
    observe_continuation, {}, {}, nullptr, origin ? origin : &p.snapshot.initial_state, true);
  if (transition_report) {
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
  const StpikAction::Result * baseline)
{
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
    if (!baseline) {measured = recheck_posture(best, canceled); baseline = &*measured;}
    if (baseline->outcome == baseline->SUCCESS && std::isfinite(baseline->cost)) {
      sura_manipulation_actions::copyStpikMetrics(*baseline, best.summary);
      best.summary.level = "stpik";
      best.summary.baseline_feasible = true;
      best.summary.baseline_cost = best.summary.cost;
      best.summary.incumbent_task_costs = best.summary.task_costs;
    }
  }
  describe_configuration(best.summary, *best.snapshot.model, best.target);
  if (options.budget <= 0.0) {
    best.summary.kept_reason = "Initial posture budget is zero";
    return best;
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(options.budget);
  const auto stop = [&] {return (canceled && canceled()) || std::chrono::steady_clock::now() >= deadline;};
  best.summary.kept_reason = best.summary.baseline_feasible ?
    "No feasible null-space step lowered the rollout cost" : "No initial posture passed validation";
  try {
    auto probe = StpikTaskAccess::clone(best.snapshot);
    const bool facing = !goal.facing_path.points.empty();
    std::optional<FacingGeometry> geometry;
    if (facing) {
      const auto followers = prepare_tasks(probe.tasks, *probe.model, goal);
      geometry.emplace(probe.tasks, goal);
      const auto reference = facing::referenceMessage(geometry->left, geometry->right, geometry->path, 0.0, 0.0);
      for (const auto & task : followers) {
        std::string error;
        if (!static_cast<FacingTaskCommon &>(*task).set_facing_reference(reference, error)) {
          throw std::runtime_error(error);
        }
      }
    }
    V lower, upper;
    if (!StpikTaskAccess::joint_bounds(probe.tasks, lower, upper) ||
      lower.size() != best.target.joint_positions.size())
    {throw std::runtime_error("Initial posture optimization requires finite joint limits");}

    const auto dofs = probe.model->total_dofs();
    auto solver = probe.solver;
    solver.set_method(SolverMethod::kPinv);
    std::vector<TaskComputation> tasks(probe.tasks.size());
    std::vector<V> initial(tasks.size());
    size_t selected = tasks.size();
    for (size_t i = 0; i < tasks.size(); ++i) {
      probe.tasks[i]->prepare_computation(tasks[i]);
      if (probe.tasks[i]->id() == goal.task_id) {selected = i;}
    }
    if (selected == tasks.size()) {throw std::runtime_error("Missing primary posture task");}
    if (!facing) {
      auto pose = std::dynamic_pointer_cast<PoseTaskCommon>(probe.tasks[selected]);
      if (!pose) {throw std::runtime_error("Expected a pose task");}
      pose->capture_measured_target(transform(goal.trajectory.start_pose));
    }
    // Only the primary and higher equalities define the search manifold.
    const auto count = selected + 1;
    std::vector<TaskComputation> equalities(count);
    tasks[selected].desired_velocity.setZero();
    for (size_t i = 0; i < count; ++i) {equalities[i] = tasks[i];}
    if (facing) {
      auto & primary = equalities[selected];
      primary.jacobian.resize(5, dofs);
      primary.desired_velocity.resize(5);
      primary.error.resize(5);
      primary.active = true;
    }
    HierarchySolver::Prefix prefix;
    prefix.before_task = count;
    prefix.locked_leading_dofs = facing || !options.move_base ? probe.model->base_dofs() : 0;
    const auto roll_id = facing ? StpikTaskAccess::roll_cost_id(
      StpikTaskAccess::facing_roll_task(probe.tasks, goal.facing_tasks, goal.facing_guard_tasks),
      goal.task_id) : "";
    PostureCost cost(simulation.cost, best.snapshot.initial_state, probe.tasks,
      probe.model->active_base_dofs(), roll_id);
    Eigen::RowVectorXd roll_gradient(dofs);
    V gradient(dofs), descent(dofs);
    FrameState left, right;
    StpikAction::Result safety;
    double roll = 0.0;
    const auto update = [&](const WholeBodyState & state, bool first) {
        probe.backend->update(state);
        TaskManager::update_tasks_into(probe.tasks, tasks, state, *probe.backend);
        double error = 0.0;
        for (size_t i = 0; i < count; ++i) {
          if (geometry && i == selected) {
            geometry->frames(*probe.backend, left, right);
            const auto rows = facing::evaluate(left.pose, right.pose, left.jacobian, right.jacobian,
              geometry->left, geometry->right, geometry->path.knots().front().reference,
              geometry->task->min_distance());
            if (!rows.valid) {return std::numeric_limits<double>::infinity();}
            auto & primary = equalities[i];
            primary.error.head<4>() = rows.error.head<4>();
            primary.error(4) = rows.error(5);
            primary.jacobian.topRows<4>() = rows.jacobian.topRows<4>();
            primary.jacobian.row(4) = rows.jacobian.row(5);
            roll = rows.roll_valid ? facing::wrapAngle(rows.error(4) +
              geometry->path.knots().back().reference.roll -
              geometry->path.knots().front().reference.roll) : 0.0;
            roll_gradient = -rows.jacobian.row(4);
          } else {
            auto & equality = equalities[i];
            equality.active = tasks[i].active && !tasks[i].structural_zero_rows &&
              !dynamic_cast<FacingTaskCommon *>(probe.tasks[i].get());
            if (!equality.active) {continue;}
            equality.jacobian = tasks[i].jacobian;
            equality.error = tasks[i].error;
          }
          if (first) {initial[i] = equalities[i].error;}
          if (initial[i].size() != equalities[i].error.size()) {
            return std::numeric_limits<double>::infinity();
          }
          equalities[i].desired_velocity = equalities[i].error - initial[i];
          if (equalities[i].desired_velocity.size()) {
            error = std::max(error, equalities[i].desired_velocity.lpNorm<Eigen::Infinity>());
          }
        }
        return error;
      };
    const auto feasible = [&](const WholeBodyState & state) {
        if ((state.joint_positions.array() < lower.array()).any() ||
          (state.joint_positions.array() > upper.array()).any()) {return false;}
        for (const auto & task : probe.tasks) {
          if (!StpikTaskAccess::safety(*task, state, simulation.numerical_tolerance, safety)) {return false;}
          PostureRegion region;
          if (task->enabled() && StpikTaskAccess::posture_region(*task, region) && !region.always_active) {
            try {check_region(*task, region, simulation.numerical_tolerance);}
            catch (const std::runtime_error &) {return false;}
          }
        }
        return true;
      };
    PosturePlan candidate = best;
    candidate.path.push_back(best.target);
    auto current = best.target, trial = current;
    update(current, true);
    double step = options.radius;
    unsigned evaluations = 0;
    size_t screened_size = 0;
    std::vector<std::pair<double, size_t>> shortlist;
    shortlist.reserve(options.max_candidates);
    candidate.simulation.dt = std::min(simulation.screening_dt, simulation.stall_window);
    double screening_seconds = 0.0;
    const auto time_for_screening = [&] {
        const double validation_seconds = shortlist.empty() ? 0.0 :
          screening_seconds * candidate.simulation.dt / simulation.dt;
        return std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count() >
          screening_seconds + validation_seconds;
      };
    const auto screen = [&] {
        const auto start = std::chrono::steady_clock::now();
        screened_size = candidate.path.size();
        try {
          const auto report = recheck_posture(candidate, stop);
          if (report.outcome == report.SUCCESS && std::isfinite(report.cost)) {
            shortlist.emplace_back(report.cost, screened_size);
          }
        } catch (const std::runtime_error &) {
          // A rejected screen never changes the incumbent.
        }
        screening_seconds = std::max(screening_seconds,
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        ++evaluations;
        if (feedback) {feedback(evaluations);}
      };
    while (step >= options.minimum_step && !stop() && time_for_screening()) {
      if (!std::isfinite(update(current, false))) {break;}
      solver.solve(equalities, nullptr, simulation.singular_value_tolerance, &prefix);
      if (prefix.projector.norm() <= simulation.singular_value_tolerance) {
        if (!best.move) {best.summary.kept_reason = "Primary tasks have no null space";}
        break;
      }
      gradient.setZero();
      const auto * roll_row = geometry ? &roll_gradient : nullptr;
      const double local_cost = cost.sample(current, roll, roll_row,
        [&](double residual, double weight, const auto & row) {
          gradient.noalias() += (2.0 * weight * residual) * row.transpose();
        }).cost;
      descent.noalias() = -prefix.projector * gradient;
      const double direction = descent.lpNorm<Eigen::Infinity>();
      if (direction <= simulation.numerical_tolerance) {break;}
      descent /= direction;
      trial = current;
      increment(*probe.model, descent, step, trial);
      const double drift = std::min(options.nullspace_tolerance, simulation.singular_value_tolerance);
      double error = update(trial, false);
      for (int i = 0; i < options.correction_iterations && std::isfinite(error) && error > drift; ++i) {
        const auto correction = solver.solve(equalities, nullptr, simulation.singular_value_tolerance, &prefix);
        increment(*probe.model, correction.generalized_velocity, 1.0, trial);
        error = update(trial, false);
      }
      if (!(error <= drift) || !feasible(trial) || !(cost.sample(trial, roll).cost < local_cost)) {
        step *= 0.5;
        continue;
      }

      candidate.target = trial;
      candidate.path.push_back(trial);
      candidate.move = true;
      current = trial;
      if ((candidate.path.size() - 1) % options.screening_stride == 0) {
        screen();
        if (evaluations == options.max_candidates) {break;}
      }
    }
    if (!stop() && time_for_screening() && candidate.move && screened_size != candidate.path.size() &&
      evaluations < options.max_candidates)
    {screen();}

    std::sort(shortlist.begin(), shortlist.end());
    candidate.simulation = simulation;
    for (const auto & [cost, size] : shortlist) {
      if (stop()) {break;}
      // Each endpoint is a prefix of the same descending path.
      candidate.target = candidate.path[size - 1];
      try {
        PosturePlan finalist = candidate;
        finalist.path.resize(size);
        const auto report = recheck_posture(finalist, stop);
        if (report.outcome != report.SUCCESS || !std::isfinite(report.cost) ||
          !(report.cost < best.summary.cost)) {continue;}
        sura_manipulation_actions::copyStpikMetrics(report, finalist.summary);
        finalist.summary.level = "ip";
        finalist.summary.kept_reason.clear();
        describe_configuration(finalist.summary, *finalist.snapshot.model, finalist.target);
        best = std::move(finalist);
        break;
      } catch (const std::runtime_error &) {
        // A coarse pass is only a shortlist entry.
      }
    }
  } catch (const std::runtime_error &) {
    best.summary.kept_reason = "Initial posture refinement unavailable";
  }
  if (canceled && canceled()) {throw std::runtime_error("Posture search canceled");}
  if (!best.move && stop()) {best.summary.kept_reason = "Planning budget exhausted during posture search";}
  return best;
}
}  // namespace task_priority_kinematic_control
