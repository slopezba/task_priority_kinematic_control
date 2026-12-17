#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/end_effector_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "sura_manipulation_actions/facing_timing.hpp"
#include "sura_manipulation_actions/facing_progress_reference.hpp"
#include "sura_manipulation_actions/progress_nominal.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"
#include "sura_manipulation_actions/cartesian_pose_path.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <sstream>
#include <string_view>
#include <iomanip>
#include <utility>

namespace task_priority_kinematic_control
{

bool StpikTaskAccess::facing_equality(const FacingTaskCommon & task)
{
  if (const auto * pointing = dynamic_cast<const FacingPointingTask *>(&task)) {
    return pointing->mode() == FacingMode::Equality;
  }
  if (const auto * roll = dynamic_cast<const FacingRollTask *>(&task)) {
    return roll->mode() == FacingMode::Equality;
  }
  if (const auto * distance = dynamic_cast<const FacingDistanceTask *>(&task)) {
    return distance->mode() == FacingMode::Equality;
  }
  return true;  // Legacy combined facing task.
}

const FacingRollTask * StpikTaskAccess::facing_roll_task(const PostureCost::Tasks & tasks,
  const std::vector<std::string> & ordered_ids, const std::vector<std::string> & guards)
{
  const auto find_roll = [&](const std::string * id) -> const FacingRollTask * {
      for (const auto & task : tasks) {
        const auto * roll = dynamic_cast<const FacingRollTask *>(task.get());
        if (roll && roll->enabled() && (!id || roll->id() == *id) && !facing_guard(*roll, guards)) {
          return roll;
        }
      }
      return nullptr;
    };
  if (ordered_ids.empty()) {return find_roll(nullptr);}
  for (const auto & id : ordered_ids) {
    if (const auto * roll = find_roll(&id)) {return roll;}
  }
  return nullptr;
}

std::string StpikTaskAccess::roll_cost_id(const FacingRollTask * roll, const std::string & primary_id)
{
  return roll ? roll->id() : primary_id;
}

namespace
{
using Vector6 = Eigen::Matrix<double, 6, 1>;
Eigen::Matrix3d rotation(const WholeBodyState & state)
{
  return (Eigen::AngleAxisd(state.base_rpy.z(), Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(state.base_rpy.y(), Eigen::Vector3d::UnitY()) *
    Eigen::AngleAxisd(state.base_rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();
}
geometry_msgs::msg::Pose poseMessage(const Eigen::Isometry3d & pose)
{
  geometry_msgs::msg::Pose out;
  out.position.x = pose.translation().x(); out.position.y = pose.translation().y();
  out.position.z = pose.translation().z();
  const Eigen::Quaterniond q(pose.rotation());
  out.orientation.x = q.x(); out.orientation.y = q.y();
  out.orientation.z = q.z(); out.orientation.w = q.w(); return out;
}
Vector6 error(const Eigen::Isometry3d & desired, const Eigen::Isometry3d & measured,
  const Eigen::Matrix3d & reference, const Vector6 & activation = Vector6::Ones())
{
  return sura_manipulation_actions::cartesianTrackingError(desired, measured, reference, activation);
}
bool within(const Vector6 & value, const Vector6 & tolerance, double epsilon)
{return value.allFinite() && (value.cwiseAbs().array() <= tolerance.array() + epsilon).all();}
void recordState(StpikAction::Result & out, const WholeBodyState & state)
{
  if (state.joint_positions.size() > 0) {
    out.joint_positions.assign(state.joint_positions.data(),
      state.joint_positions.data() + state.joint_positions.size());
  } else {out.joint_positions.clear();}
  Eigen::Isometry3d base = Eigen::Isometry3d::Identity();
  base.translation() = state.base_position; base.linear() = rotation(state);
  out.base_pose = poseMessage(base);
}
}  // namespace

// Purely kinematic integration of the active base DOF and both arms.
bool integrate_kinematic_state(const WholeBodyModel & model, const Eigen::VectorXd & velocity, double step,
  WholeBodyState & state)
{
  Vector6 base_velocity = Vector6::Zero();
  const auto & axes_list = model.active_base_dofs();
  for (size_t i = 0; i < axes_list.size(); ++i) {base_velocity(axes_list[i]) = velocity(i);}
  state.base_position += step * base_velocity.head<3>();
  const Eigen::Vector3d increment = step * base_velocity.tail<3>();
  Eigen::Matrix3d next_rotation = rotation(state);
  if (increment.norm() > 0.0) {
    next_rotation = Eigen::AngleAxisd(increment.norm(), increment.normalized()).toRotationMatrix() * next_rotation;
  }
  // Recover ZYX Euler coordinates; angular commands themselves are spatial world rates.
  state.base_rpy.y() = std::asin(std::clamp(-next_rotation(2, 0), -1.0, 1.0));
  state.base_rpy.x() = std::atan2(next_rotation(2, 1), next_rotation(2, 2));
  state.base_rpy.z() = std::atan2(next_rotation(1, 0), next_rotation(0, 0));
  state.joint_velocities = velocity.tail(state.joint_positions.size());
  state.joint_positions += step * state.joint_velocities;
  return state.joint_positions.allFinite() && state.base_position.allFinite() && state.base_rpy.allFinite();
}

namespace
{
// The final command, including clamping and task stops, must retain the
// velocities already achieved by higher-priority rows.
std::optional<size_t> changed_prefix_task(const std::vector<TaskComputation> & computations,
  const HierarchySolver::Prefix & prefix, const Eigen::VectorXd & velocity, double tolerance)
{
  for (size_t i = 0; i < prefix.before_task; ++i) {
    const auto & task = computations[i];
    if (task.active && task.jacobian.rows() &&
      (task.jacobian * (velocity - prefix.particular)).lpNorm<Eigen::Infinity>() > tolerance)
    {return i;}
  }
  return std::nullopt;
}

// Every enabled facing task follows the progress path. The primary supplies the tracking geometry.
// Tracking rows are [left pointing(2), right pointing(2), roll, distance].
class RolloutMetrics
{
public:
  RolloutMetrics(const StpikSnapshot & snapshot, const StpikOptions & options,
    const WholeBodyState * origin, bool score, StpikAction::Result & out,
    std::string_view roll_task_id = {})
  : active_(snapshot.tasks.size(), false), indices_(snapshot.tasks.size(), snapshot.tasks.size())
  {
    if (!score) {return;}
    cost_.emplace(options.cost, origin ? *origin : snapshot.initial_state, snapshot.tasks,
      snapshot.model->active_base_dofs(), roll_task_id);
    StpikTaskAccess::joint_bounds(snapshot.tasks, lower_, upper_);
    out.set_based_tasks.reserve(snapshot.tasks.size());
    out.set_based_activations.reserve(snapshot.tasks.size());
    set_based_ids_.reserve(snapshot.tasks.size());
    for (const auto & task : snapshot.tasks) {
      set_based_ids_.push_back(task->id());
    }
    task_samples_.resize(cost_->task_count());
    task_metrics_.resize(cost_->task_count());
    out.task_costs.reserve(cost_->task_count());
    for (size_t i = 0; i < cost_->task_count(); ++i) {
      if (cost_->task_enabled(i)) {
        task_metrics_[i].report_index = out.task_costs.size();
        out.task_costs.emplace_back().task_id = cost_->task_id(i);
      }
    }
  }

  void sample(StpikAction::Result & out, const WholeBodyState & state,
    const std::vector<TaskComputation> & computations, double time, double roll = 0.0, bool score = true)
  {
    if (!cost_) {return;}
    const double dt = time - previous_time_;
    if (any_active_) {active_time_ += dt;}
    any_active_ = false;
    for (size_t i = 0; i < computations.size(); ++i) {
      const auto & c = computations[i];
      if (!c.structural_zero_rows) {continue;}
      // Some tasks only mark their set-based rows once they have evaluated the frame.
      if (indices_[i] == computations.size()) {
        indices_[i] = out.set_based_tasks.size();
        out.set_based_tasks.push_back(std::move(set_based_ids_[i]));
        out.set_based_activations.push_back(0);
      }
      const bool active = c.active;
      if (active && !active_[i]) {++out.set_based_activations[indices_[i]];}
      any_active_ |= active;
      active_[i] = active;
    }
    const auto sample = cost_->sample(state, roll, nullptr, {}, 0.0, task_samples_.data());
    if (score && cost_start_ < 0.0) {cost_start_ = time;}
    const double duration = cost_start_ >= 0.0 ? time - cost_start_ : 0.0;
    total_.add(sample, dt, duration, score);
    out.smooth_activation_seconds = total_.activation;
    out.cost = total_.cost;

    for (size_t i = 0; i < task_samples_.size(); ++i) {
      auto & task = task_metrics_[i];
      if (task.report_index == no_report) {continue;}
      task.integral.add(task_samples_[i], dt, duration, score);
      auto & report = out.task_costs[task.report_index];
      report.smooth_activation_seconds = task.integral.activation;
      report.cost = task.integral.cost;
    }
    previous_time_ = time;
    out.set_based_active_percent = time > 0.0 ? 100.0 * active_time_ / time : 0.0;
    out.peak_tilt = std::max(out.peak_tilt, state.base_rpy.head<2>().norm());
    if (lower_.size() && lower_.size() == state.joint_positions.size()) {
      out.minimum_joint_margin = std::min(out.minimum_joint_margin,
        std::min((state.joint_positions - lower_).minCoeff(),
          (upper_ - state.joint_positions).minCoeff()));
    }
  }

private:
  static constexpr size_t no_report = std::numeric_limits<size_t>::max();
  struct Integral
  {
    PostureCost::Sample previous;
    double margin_integral = 0.0, activation_cost = 0.0;
    double activation = 0.0, cost = 0.0;

    void add(const PostureCost::Sample & current, double dt, double duration, bool score)
    {
      activation += 0.5 * (previous.activation + current.activation) * dt;
      activation_cost += 0.5 * (previous.activation_cost_rate + current.activation_cost_rate) * dt;
      double mean = 0.0;
      if (score) {
        if (duration > 0.0) {
          margin_integral += 0.5 * (previous.cost + current.cost) * dt;
          mean = margin_integral / duration;
        } else {
          mean = current.cost;
        }
      }
      cost = mean + activation_cost;
      previous = current;
    }
  };
  struct TaskMetrics
  {
    size_t report_index = no_report;
    Integral integral;
  };
  std::optional<PostureCost> cost_;
  std::vector<PostureCost::Sample> task_samples_;
  std::vector<TaskMetrics> task_metrics_;
  std::vector<std::string> set_based_ids_;
  std::vector<bool> active_;
  std::vector<size_t> indices_;
  Eigen::VectorXd lower_, upper_;
  Integral total_;
  double previous_time_ = 0.0, active_time_ = 0.0;
  double cost_start_ = -1.0;
  bool any_active_ = false;
};

StpikAction::Result run_facing(
  StpikSnapshot & snapshot, const StpikAction::Goal & goal, const StpikOptions & options,
  const StpikCheck::Canceled & canceled, const StpikCheck::Progress & progress,
  const std::function<void(const WholeBodyState &, double)> & observe,
  const StpikCheck::ValidateTasks & validate_tasks, StpikCheck::Rollout * rollout,
  StpikAction::Result out, const WholeBodyState * cost_origin, bool observe_continuation)
{
  namespace facing = sura_manipulation_actions::facing;
  WholeBodyState state = snapshot.initial_state;
  const auto fail = [&](const std::string & code, const std::string & reason,
      uint8_t outcome = StpikAction::Result::FAIL) {
      out.outcome = outcome; out.code = code; out.message = reason;
      recordState(out, state); return out;
    };
  std::string reason;
  facing::PureAxis left_goal, right_goal;
  facing::Path path;
  if (!facing::fromMessage(goal.facing_path, left_goal, right_goal, path, reason))
  {return fail("INVALID_TRAJECTORY", reason);}
  const bool geometric = !goal.facing_timing.empty();
  const bool predictive = rollout && rollout->facing_phase;
  facing::Timing timing;
  sura_manipulation_actions::WholeBodyNominal nominal, transition;
  std::vector<Eigen::Index> nominal_columns, transition_columns;
  std::vector<double> times;
  const auto & values = goal.nominal_progress;
  const bool has_transition = !goal.transition_joints.points.empty() || !goal.transition_base.points.empty();
  const auto configure_nominal = [&](auto & trajectory, const auto & joints, const auto & base, auto & columns) {
      if (!trajectory.init(joints, base, reason)) {return false;}
      if (trajectory.frame() != snapshot.model->world_frame()) {
        reason = "Nominal trajectory must use the Task Priority world frame";
        return false;
      }
      for (const auto & name : snapshot.model->all_joint_names()) {
        const auto found = std::find(trajectory.joint_names().begin(), trajectory.joint_names().end(), name);
        if (found == trajectory.joint_names().end()) {
          reason = "Nominal trajectory is missing joint " + name;
          return false;
        }
        columns.push_back(static_cast<Eigen::Index>(found - trajectory.joint_names().begin()));
      }
      return true;
    };
  if (geometric) {
    if (!values.empty() || !goal.nominal_joints.points.empty() || !goal.nominal_base.points.empty()) {
      return fail("INVALID_TRAJECTORY", "Geometric tracking uses facing timing and a separate transition");
    }
    if (!timing.init(goal.facing_timing, reason)) {return fail("INVALID_TRAJECTORY", reason);}
  } else {
    if (!configure_nominal(nominal, goal.nominal_joints, goal.nominal_base, nominal_columns)) {
      return fail("INVALID_NOMINAL", reason);
    }
    for (const auto & point : goal.nominal_joints.points) {
      times.push_back(sura_manipulation_actions::baseTrajectorySeconds(point.time_from_start));
    }
    if (times.size() < 2 || values.size() != times.size()) {
      return fail("INVALID_TRAJECTORY", "Facing needs one progress value per nominal knot");
    }
    for (size_t i = 0; i < values.size(); ++i) {
      if (!std::isfinite(values[i]) || values[i] < 0.0 || values[i] > 1.0 ||
        (!predictive && i && values[i] < values[i - 1]))
      {return fail("INVALID_TRAJECTORY", "nominal_progress must be nondecreasing in [0, 1]");}
    }
  }
  if (has_transition &&
    (predictive || goal.transition_joints.points.size() < 2 ||
      !configure_nominal(transition, goal.transition_joints, goal.transition_base, transition_columns) ||
      !std::isfinite(goal.transition_joint_tolerance) || goal.transition_joint_tolerance <= 0.0 ||
      !std::isfinite(goal.transition_timeout) || goal.transition_timeout <= 0.0))
  {return fail("INVALID_NOMINAL", "Invalid facing transition: " + reason);}
  Vector6 path_tolerance, goal_tolerance;
  for (size_t i = 0; i < 6; ++i) {
    if (!std::isfinite(goal.path_tolerance[i]) || goal.path_tolerance[i] < 0.0 ||
      !std::isfinite(goal.goal_tolerance[i]) || goal.goal_tolerance[i] < 0.0)
    {return fail("INVALID_TOLERANCES", "Six finite nonnegative path/goal tolerances are required");}
    path_tolerance(i) = goal.path_tolerance[i];
    goal_tolerance(i) = goal.goal_tolerance[i];
  }
  if (!std::isfinite(goal.goal_time_tolerance) || goal.goal_time_tolerance < 0.0)
  {return fail("INVALID_TOLERANCES", "Invalid goal convergence allowance");}
  const auto tracking_parameters = facing::TrackingParameters::fromGoal(goal);
  if (!tracking_parameters.valid()) {
    return fail("INVALID_TOLERANCES", "Facing tracking parameters must be finite and nonnegative");
  }
  const Eigen::Index dofs = snapshot.model->total_dofs();
  Eigen::VectorXd limits = snapshot.solver.velocity_limits();
  if (limits.size() != dofs || !limits.allFinite() || (limits.array() <= 0.0).any()) {
    return fail("INVALID_VELOCITY_LIMITS", "Runtime controller needs finite positive generalized velocity limits");
  }
  if (!options.velocity_limits.empty()) {
    if (options.velocity_limits.size() != static_cast<size_t>(dofs)) {
      return fail("INVALID_VELOCITY_LIMITS", "Override must match active base + left + right controller order");
    }
    limits = limits.cwiseMin(Eigen::Map<const Eigen::VectorXd>(options.velocity_limits.data(), dofs));
  }
  const auto secondary = find_robot_nominal_task(snapshot.tasks);
  auto simulated_time = std::make_shared<std::chrono::steady_clock::time_point>(snapshot.captured);
  // Both references expire on the simulated monotonic time.
  TaskContext context{snapshot.model, snapshot.backend, {}, [simulated_time]() {return *simulated_time;}};
  for (auto & task : snapshot.tasks) {StpikTaskAccess::bind(*task, context);}
  if (goal.simulate_tasks_enabled) {
    for (const auto & task : snapshot.tasks) {
      if (std::find(goal.facing_disabled_tasks.begin(), goal.facing_disabled_tasks.end(), task->id()) !=
        goal.facing_disabled_tasks.end())
      {task->set_enabled(false);}
    }
  }
  std::shared_ptr<FacingTaskCommon> primary;
  size_t primary_index = 0;
  std::vector<std::pair<size_t, std::shared_ptr<FacingTaskCommon>>> facing_tasks;
  for (size_t i = 0; i < snapshot.tasks.size(); ++i) {
    const auto task = std::dynamic_pointer_cast<FacingTaskCommon>(snapshot.tasks[i]);
    if (!task) {continue;}
    const bool listed = task->id() == goal.task_id ||
      std::find(goal.facing_tasks.begin(), goal.facing_tasks.end(), task->id()) != goal.facing_tasks.end();
    if (!goal.facing_tasks.empty() && !listed) {continue;}
    if (goal.simulate_tasks_enabled && !task->enabled() && listed) {task->set_enabled(true);}
    if (!task->enabled()) {continue;}
    facing_tasks.emplace_back(i, task);
    if (task->id() == goal.task_id) {primary = task; primary_index = i;}
  }
  if (!primary) {return fail("FACING_TASK_UNAVAILABLE", "Selected task must be an enabled facing task");}
  for (const auto & id : goal.facing_guard_tasks) {
    if (std::find(goal.facing_tasks.begin(), goal.facing_tasks.end(), id) == goal.facing_tasks.end()) {
      return fail("INVALID_TRAJECTORY", "Facing guard '" + id + "' is missing from facing_tasks");
    }
  }
  for (const auto & id : goal.facing_tasks) {
    if (std::none_of(facing_tasks.begin(), facing_tasks.end(),
        [&id](const auto & entry) {return entry.second->id() == id;}))
    {return fail("FACING_TASK_UNAVAILABLE", "Expected an enabled facing task '" + id + "'");}
  }
  if (!geometric || has_transition) {
    if (goal.simulate_tasks_enabled && secondary && !secondary->enabled()) {secondary->set_enabled(true);}
    if (!secondary || !secondary->enabled()) {
      return fail("NOMINAL_TASK_UNAVAILABLE", "An enabled RobotNominalTask is required");
    }
  }
  std::vector<std::shared_ptr<FacingTaskCommon>> followers;
  std::vector<std::string> transition_followers;
  std::vector<size_t> required_active;
  const auto * roll_task = StpikTaskAccess::facing_roll_task(
    snapshot.tasks, goal.facing_tasks, goal.facing_guard_tasks);
  for (const auto & [index, task] : facing_tasks) {
    if (StpikTaskAccess::facing_guard(*task, goal.facing_guard_tasks)) {continue;}
    followers.push_back(task);
    if (has_transition) {transition_followers.push_back(task->id());}
    const auto * candidate = dynamic_cast<const FacingRollTask *>(task.get());
    if (!StpikTaskAccess::facing_equality(*task)) {continue;}
    if ((!geometric || has_transition) && secondary->priority() <= task->priority()) {
      return fail("NOMINAL_TASK_UNAVAILABLE", "RobotNominalTask must have lower priority than '" + task->id() + "'");
    }
    if (!candidate) {required_active.push_back(index);}
  }
  std::optional<double> roll_band;
  if (roll_task && roll_task->mode() == FacingMode::SetBased) {
    roll_band = roll_task->band().activate_at();
  }
  std::vector<TaskComputation> computations(snapshot.tasks.size());
  for (size_t i = 0; i < snapshot.tasks.size(); ++i) {snapshot.tasks[i]->prepare_computation(computations[i]);}
  RolloutMetrics metrics(snapshot, options, cost_origin, !rollout || !rollout->command,
    out, StpikTaskAccess::roll_cost_id(roll_task, goal.task_id));
  const auto wall_start = std::chrono::steady_clock::now();
  const int64_t initial_ns = state.ros_time_valid ? state.ros_time_ns : 1000000000LL;
  const double duration = geometric ? timing.duration() : times.back();
  double path_start = 0.0;
  bool transitioning = has_transition;
  std::optional<PostureCost> transition_cost;
  if (has_transition) {
    transition_cost.emplace(options.cost, cost_origin ? *cost_origin : snapshot.initial_state,
      snapshot.tasks, snapshot.model->active_base_dofs());
  }
  auto transition_target = state;
  double movement_cost = 0.0;
  const auto ramp = facing::rampFromMessage(goal.facing_path);
  facing::FacingTracking checker(tracking_parameters, ramp, path_tolerance, goal_tolerance,
    duration + goal.goal_time_tolerance, roll_band, options.numerical_tolerance);
  out.left_path.header.frame_id = out.right_path.header.frame_id = snapshot.model->world_frame();
  double next_sample = 0.0, last_sample = -1.0;
  const auto append_paths = [&](const FrameState & left, const FrameState & right, int64_t stamp) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header = out.left_path.header;
      const int64_t nanos = (stamp % 1000000000LL + 1000000000LL) % 1000000000LL;
      pose.header.stamp.sec = static_cast<int32_t>((stamp - nanos) / 1000000000LL);
      pose.header.stamp.nanosec = static_cast<uint32_t>(nanos);
      pose.pose = poseMessage(left.pose);
      out.left_path.poses.push_back(pose);
      pose.pose = poseMessage(right.pose);
      out.right_path.poses.push_back(pose);
    };
  const auto & held = path.knots().front().reference;
  const auto hold_reference = facing::referenceMessage(left_goal, right_goal, path, 0.0, 0.0);
  FrameState left, right;
  Eigen::VectorXd joint_target(state.joint_positions.size()), joint_rates(joint_target.size());
  std::vector<bool> transition_mask(6 + state.joint_positions.size(), false);
  std::fill(transition_mask.begin() + 6, transition_mask.end(), true);
  const auto nominal_index = std::find(snapshot.tasks.begin(), snapshot.tasks.end(), secondary) -
    snapshot.tasks.begin();
  sura_manipulation_actions::WholeBodyNominalSample sample;
  double time = 0.0;
  while (true) {
    out.time_from_start = time;
    if (canceled && canceled()) {return fail("CANCELED", "STPIK canceled", StpikAction::Result::CANCELED);}
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count() > options.wall_timeout) {
      return fail("CHECK_TIMEOUT", "Offline simulation exceeded wall-time budget; feasibility is unknown",
        StpikAction::Result::UNAVAILABLE);
    }
    state.ros_time_valid = true;
    state.ros_time_ns = initial_ns + static_cast<int64_t>(time * 1e9);
    *simulated_time = snapshot.captured + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(time));
    snapshot.backend->update(state);
    using Side = FacingTaskCommon::Side;
    const auto read_poses = [&]() {
        return primary->side_state(*snapshot.backend, Side::Left, left, reason) &&
          primary->side_state(*snapshot.backend, Side::Right, right, reason);
      };
    if (transitioning) {
      if (!read_poses()) {return fail("TRANSITION_TRACKING", reason);}
      const auto rows = facing::evaluate(left.pose, right.pose, {}, {}, left_goal, right_goal,
        held, primary->min_distance());
      if (!facing::withinTransition(rows, path_tolerance)) {
        return fail("TRANSITION_TRACKING", "Pointing or distance departed from the transition reference");
      }
      if (!transition.sample(time, sample, reason)) {return fail("INVALID_NOMINAL", reason);}
      double deviation = 0.0;
      for (Eigen::Index j = 0; j < joint_target.size(); ++j) {
        deviation = std::max(deviation,
          std::abs(sample.joints(transition_columns[j]) - state.joint_positions(j)));
      }
      if (time >= transition.duration() && deviation <= goal.transition_joint_tolerance) {
        for (Eigen::Index j = 0; j < joint_target.size(); ++j) {
          transition_target.joint_positions(j) = sample.joints(transition_columns[j]);
        }
        movement_cost = transition_cost->movement(transition_target);
        transitioning = false;
        if (geometric) {secondary->clear_reference();}
        path_start = time;
        next_sample = time;
      } else if (time >= goal.transition_timeout) {
        return fail("TRANSITION_TIMEOUT", "Joint transition timed out before reaching the proposed posture");
      }
    }
    if (transitioning || !geometric) {
      const auto & columns = transitioning ? transition_columns : nominal_columns;
      if (!transitioning && !geometric && !nominal.sample(time - path_start, sample, reason)) {
        return fail("INVALID_NOMINAL", reason);
      }
      for (Eigen::Index j = 0; j < joint_target.size(); ++j) {
        joint_target(j) = sample.joints(columns[j]);
        joint_rates(j) = sample.joint_velocities(columns[j]);
      }
      const bool accepted = transitioning ?
        (secondary->set_reference(sample.base, sample.base_rates, joint_target, joint_rates,
          reason, transition_mask) &&
        secondary->set_facing_transition(snapshot.tasks, transition_followers, hold_reference, reason)) :
        apply_robot_nominal_reference(snapshot.tasks, *secondary, sample.base, sample.base_rates,
          joint_target, joint_rates, reason, goal.nominal_activation);
      if (!accepted) {
        return fail("REFERENCE_REJECTED", "robot_nominal rejected its reference: " + reason);
      }
    }
    const double path_end = path_start + duration;
    const bool path_ended = time >= path_end;
    const double path_time = path_ended ? duration + (time - path_end) : time - path_start;
    double rate = 0.0;
    double s;
    if (predictive) {
      const auto phase = rollout->facing_phase(path_time);
      s = phase.s; rate = phase.rate;
    } else {
      s = geometric ? timing.progress(path_time, &rate) :
        facing::progressAtTime(times, values, path_time, &rate);
    }
    if (!transitioning) {
      const auto reference = facing::referenceMessage(left_goal, right_goal, path, s, rate);
      for (const auto & task : followers) {
        if (!task->set_facing_reference(reference, reason)) {
          out.task_id = task->id();
          return fail("REFERENCE_REJECTED", reason);
        }
      }
    }
    TaskManager::update_tasks_into(snapshot.tasks, computations, state, *snapshot.backend);
    if (transitioning && !computations[nominal_index].active) {
      out.task_id = secondary->id();
      return fail("FACING_TASK_INACTIVE", computations[nominal_index].status_message);
    }
    HierarchySolver::Diagnostic diagnostic;
    std::optional<WholeBodyCommand> initial_command;
    if (predictive) {
      for (auto & computation : computations) {
        if (computation.jacobian.cols() == dofs) {
          computation.jacobian.leftCols(snapshot.model->base_dofs()).setZero();
        }
      }
      if (time == 0.0 && rollout->inspect_initial) {
        initial_command = snapshot.solver.solve(computations, &diagnostic,
          options.singular_value_tolerance, &rollout->prefix);
        if (diagnostic.valid) {rollout->inspect_initial(state, computations, rollout->prefix);}
      }
    }
    for (const auto & task : snapshot.tasks) {
      if (!StpikTaskAccess::safety(*task, state, options.numerical_tolerance, out)) {
        return fail(out.code, out.message.empty() ?
          "Safety constraint violated: " + out.task_id + "/" + out.constraint : out.message);
      }
    }
    for (const size_t index : required_active) {
      if (!computations[index].active) {
        out.task_id = snapshot.tasks[index]->id();
        return fail("FACING_TASK_INACTIVE", "Facing task cannot be evaluated: " + computations[index].status_message);
      }
    }
    if (!read_poses()) {return fail("FACING_UNDEFINED", reason);}
    if (time >= next_sample) {
      append_paths(left, right, state.ros_time_ns);
      last_sample = time;
      next_sample = time + 0.2;
    }
    if (validate_tasks) {validate_tasks(computations);}
    if (observe && (!observe_continuation || !transitioning)) {
      observe(state, observe_continuation ? path_time : time);
    }
    const bool fixed_base = options.fixed_base || predictive;
    if (fixed_base && !predictive) {
      const auto base_dofs = snapshot.model->base_dofs();
      for (auto & computation : computations) {
        if (computation.jacobian.cols() == dofs) {
          computation.jacobian.leftCols(base_dofs).setZero();
        }
      }
    }
    auto command = initial_command ? std::move(*initial_command) :
      snapshot.solver.solve(computations, &diagnostic, options.singular_value_tolerance,
        predictive ? &rollout->prefix : nullptr);
    if (!diagnostic.valid) {
      if (diagnostic.failing_task < snapshot.tasks.size()) {
        out.task_id = snapshot.tasks[diagnostic.failing_task]->id();
      }
      return fail("SOLVER_FAILURE", diagnostic.message);
    }
    if (!transitioning) {
      out.minimum_singular_value = std::min(out.minimum_singular_value,
        diagnostic.minimum_singular_values[primary_index]);
    }
    const sura_manipulation_actions::ToolPoses measured{left.pose, right.pose};
    const auto rows = facing::evaluate(left.pose, right.pose, {}, {},
      left_goal, right_goal, transitioning ? held : path.sample(s), primary->min_distance());
    metrics.sample(out, state, computations, time, rows.roll_valid ? rows.error(4) : 0.0, !transitioning);
    out.cost += movement_cost;
    if (predictive) {
      if (rollout->observe_pose) {rollout->observe_pose(time, measured);}
      if (!rows.valid || !rows.error.allFinite()) {
        return fail("FACING_UNDEFINED", "Invalid facing tracking geometry");
      }
      rollout->command(time, state, computations, rows.error, measured, rollout->prefix, command);
    }
    TaskManager::finalize_tasks_command(snapshot.tasks, computations, *snapshot.model,
      command, state.ros_time_ns);
    auto & velocity = command.generalized_velocity;
    if (fixed_base && velocity.size() == dofs) {
      velocity.head(snapshot.model->base_dofs()).setZero();
    }
    if (velocity.size() != dofs || !velocity.allFinite()) {
      return fail("NONFINITE_COMMAND", "Invalid final generalized velocity");
    }
    if (predictive) {
      if (const auto failed = changed_prefix_task(computations, rollout->prefix, velocity,
          options.numerical_tolerance))
      {out.task_id = snapshot.tasks[*failed]->id(); return fail("PRIORITY_RESIDUAL", "Higher task velocity changed");}
    }
    for (Eigen::Index i = 0; i < dofs; ++i) {
      out.maximum_velocity_ratio = std::max(out.maximum_velocity_ratio, std::abs(velocity(i)) / limits(i));
      if (std::abs(velocity(i)) > limits(i) + options.numerical_tolerance) {
        out.constraint = "generalized_velocity[" + std::to_string(i) + "]";
        return fail("VELOCITY_LIMIT", "Final command exceeds validation/controller velocity cap");
      }
    }
    const double end = duration + goal.goal_time_tolerance;
    if (!transitioning) {
      std::copy(rows.error.data(), rows.error.data() + 6, out.tracking_error.begin());
      const auto tracking = checker.check(rows, s, !roll_task || roll_task->aligned(),
        path_time, path_ended && !predictive);
      const bool recovering_tracking = tracking.failure && rollout && rollout->recovering_tracking &&
        std::string_view(tracking.failure->code) == "PATH_TRACKING" &&
        std::string_view(tracking.failure->phase) != "distance drift" &&
        rollout->recovering_tracking(time);
      if (tracking.failure && !recovering_tracking) {
        out.task_id = goal.task_id;
        out.constraint = tracking.failure->phase;
        return fail(tracking.failure->code, tracking.failure->message());
      }
      if (rollout && rollout->observe_facing) {
        rollout->observe_facing(rows.error, checker.pathBands(rows, s));
      }
      const bool reached = predictive ?
        (rollout->stop_when ? rollout->stop_when(time, measured) : path_ended) : tracking.reached_goal;
      if (reached) {
        if (time != last_sample) {append_paths(left, right, state.ros_time_ns);}
        out.outcome = StpikAction::Result::SUCCESS; out.code = "SUCCESS";
        out.message = "Offline Task Priority simulation reached the facing goal within all constraints";
        recordState(out, state); return out;
      }
    }
    if (predictive && path_ended) {
      return fail("GOAL_TOLERANCE", "Facing rollout did not rejoin the path before its deadline");
    }
    if (progress) {progress(time, transitioning ? goal.transition_timeout + end : path_start + end);}
    const double boundary = transitioning ?
      (time < transition.duration() ? std::min(transition.duration(), goal.transition_timeout) : goal.transition_timeout) :
      (path_ended ? path_end + goal.goal_time_tolerance : path_end);
    const double next = boundary - (time + options.dt) < 1e-12 ? boundary : time + options.dt;
    const double step = next - time;
    if (!(step > 0.0)) {return fail("INVALID_TIME_STEP", "Simulation cannot advance time");}
    if (!integrate_kinematic_state(*snapshot.model, velocity, step, state))
    {return fail("NONFINITE_STATE", "Integrated state is not finite");}
    time = next;
  }
}
}

void StpikTrace::append(const WholeBodyState & state, double time)
{
  times.push_back(time);
  auto & sample = coordinates.emplace_back(6 + state.joint_positions.size());
  sample << state.base_position, state.base_rpy, state.joint_positions;
  if (coordinates.size() > 1) {
    // The integrator reports principal Euler angles. Interpolate through the wrap.
    const double turn = 2.0 * std::acos(-1.0);
    const auto & previous = coordinates[coordinates.size() - 2];
    for (int axis : {3, 5}) {
      sample(axis) = previous(axis) + std::remainder(sample(axis) - previous(axis), turn);
    }
  }
}

bool StpikOptions::valid(std::string & reason) const
{
  for (const auto & [name, member] : PostureCostOptions::parameters) {
    if (!std::isfinite(cost.*member) || cost.*member < 0.0 || cost.translation_scale <= 0.0) {
      reason = "Invalid posture cost parameter: " + std::string(name);
      return false;
    }
  }
  for (const auto & [name, member] : PostureCostOptions::task_parameters) {
    for (const auto & [id, weight] : cost.*member) {
      if (id.empty() || !std::isfinite(weight) || weight < 0.0) {
        reason = "Invalid posture cost parameter: " + std::string(name) + "." + id;
        return false;
      }
    }
  }
  for (double positive : {dt, screening_dt, stall_window, min_position_progress, min_orientation_progress,
      singular_value_tolerance, wall_timeout})
  {
    if (!std::isfinite(positive) || positive <= 0.0) {
      reason = "STPIK time steps, progress thresholds and timeout must be positive and finite"; return false;
    }
  }
  for (double nonnegative : {numerical_tolerance, snapshot_joint_tolerance,
      snapshot_position_tolerance, snapshot_orientation_tolerance,
      rejoin_position_tolerance, rejoin_orientation_tolerance})
  {
    if (!std::isfinite(nonnegative) || nonnegative < 0.0) {
      reason = "STPIK numerical, snapshot and rejoin tolerances must be finite and nonnegative"; return false;
    }
  }
  if (dt < 1e-6 || dt > stall_window || screening_dt < 1e-6)
  {reason = "Invalid STPIK dt (require 1e-6 <= dt <= stall_window)"; return false;}
  for (double limit : velocity_limits) {
    if (!std::isfinite(limit) || limit <= 0.0) {reason = "STPIK velocity limits must be positive"; return false;}
  }
  return true;
}

std::string StpikOptions::configuration_key() const
{
  std::ostringstream out;
  out << std::setprecision(17) << dt << ':' << screening_dt << ':' << stall_window << ':' << min_position_progress
      << ':' << min_orientation_progress << ':' << numerical_tolerance << ':'
      << singular_value_tolerance << ':' << wall_timeout << ':' << snapshot_joint_tolerance << ':'
      << snapshot_position_tolerance << ':' << snapshot_orientation_tolerance << ':'
      << rejoin_position_tolerance << ':' << rejoin_orientation_tolerance;
  for (const auto & entry : PostureCostOptions::parameters) {out << ':' << cost.*entry.second;}
  for (const auto & id : cost.prevention_exclude) {out << ':' << id.size() << ':' << id;}
  for (double limit : velocity_limits) {out << ':' << limit;}
  for (const auto & [name, member] : PostureCostOptions::task_parameters) {
    out << ':' << name;
    for (const auto & [id, weight] : cost.*member) {
      out << ':' << id.size() << ':' << id << ':' << weight;
    }
  }
  return out.str();
}

StpikAction::Result StpikCheck::run(StpikSnapshot snapshot, const StpikAction::Goal & goal,
  const StpikOptions & options, const Canceled & canceled, const Progress & progress,
  const std::function<void(const WholeBodyState &, double)> & observe,
  const std::function<void(const WholeBodyState &, double)> & reference_update,
  const ValidateTasks & validate_tasks, Rollout * rollout, const WholeBodyState * cost_origin,
  bool observe_continuation, const Completion & complete_cartesian)
{
  StpikAction::Result out;
  out.outcome = StpikAction::Result::FAIL;
  out.minimum_clearance = std::numeric_limits<double>::infinity();
  out.minimum_singular_value = std::numeric_limits<double>::infinity();
  out.minimum_joint_margin = std::numeric_limits<double>::infinity();
  WholeBodyState state = snapshot.initial_state;
  recordState(out, state);
  if (snapshot.model) {out.joint_names = snapshot.model->all_joint_names();}
  const auto fail = [&](const std::string & code, const std::string & reason,
      uint8_t outcome = StpikAction::Result::FAIL) {
      out.outcome = outcome; out.code = code; out.message = reason;
      recordState(out, state); return out;
    };
  std::string reason;
  if (!options.valid(reason)) {return fail("INVALID_OPTIONS", reason);}
  if (!snapshot.unavailable_reason.empty()) {
    // An unsupported/busy active task is an explicit rejection, never silently omitted.
    const bool unsupported = snapshot.unavailable_reason.find("UNSUPPORTED_ACTIVE_TASK") == 0;
    const bool busy = snapshot.unavailable_reason.find("ACTIVE_TASK_BUSY") == 0;
    return fail(unsupported ? "UNSUPPORTED_ACTIVE_TASK" : busy ? "ACTIVE_TASK_BUSY" : "SNAPSHOT_UNAVAILABLE",
      snapshot.unavailable_reason, unsupported || busy ? StpikAction::Result::FAIL : StpikAction::Result::UNAVAILABLE);
  }
  if (!snapshot.model || !snapshot.backend || !state.joints_valid || !state.navigation_valid ||
    !state.joint_positions.allFinite() || !state.joint_velocities.allFinite() ||
    !state.base_position.allFinite() || !state.base_rpy.allFinite() ||
    state.joint_positions.size() != static_cast<Eigen::Index>(snapshot.model->all_joint_names().size()))
  {return fail("INVALID_INITIAL_STATE", "Complete finite base and both-arm state is required");}
  out.joint_names = snapshot.model->all_joint_names();
  if (goal.trajectory.header.frame_id != snapshot.model->world_frame()) {
    return fail("FRAME_MISMATCH", "Trajectory must use the Task Priority world frame");
  }
  if (!goal.facing_path.points.empty()) {
    try {
      return run_facing(snapshot, goal, options, canceled, progress, observe, validate_tasks,
        rollout, out, cost_origin, observe_continuation);
    } catch (const std::exception & exception) {
      return fail("SIMULATION_ERROR", exception.what());
    }
  }
  sura_manipulation_actions::CartesianPosePath path;
  // Sampled requests use their own poses; otherwise the rest-to-rest profile is rebuilt.
  const bool valid = goal.samples.empty() ?
    path.initTimed(goal.trajectory, reason) : path.initSamples(goal.samples, reason);
  if (!valid) {return fail("INVALID_TRAJECTORY", reason);}
  Vector6 path_tolerance, goal_tolerance;
  for (size_t i = 0; i < 6; ++i) {
    if (!std::isfinite(goal.path_tolerance[i]) || goal.path_tolerance[i] < 0.0 ||
      !std::isfinite(goal.goal_tolerance[i]) || goal.goal_tolerance[i] < 0.0)
    {return fail("INVALID_TOLERANCES", "Six finite nonnegative path/goal tolerances are required");}
    path_tolerance(i) = goal.path_tolerance[i];
    goal_tolerance(i) = goal.goal_tolerance[i];
  }
  const auto & q = goal.tolerance_orientation;
  Eigen::Quaterniond reference(q.w, q.x, q.y, q.z);
  if (!reference.coeffs().allFinite() || std::abs(reference.norm() - 1.0) > 1e-6 ||
    !std::isfinite(goal.goal_time_tolerance) || goal.goal_time_tolerance < 0.0 ||
    !std::isfinite(path.duration() + goal.goal_time_tolerance))
  {return fail("INVALID_TOLERANCES", "Invalid tolerance frame or goal convergence allowance");}
  const Eigen::Matrix3d axes = reference.normalized().toRotationMatrix();
  const Eigen::Index dofs = snapshot.model->total_dofs();
  Eigen::VectorXd limits = snapshot.solver.velocity_limits();
  if (limits.size() != dofs || !limits.allFinite() || (limits.array() <= 0.0).any()) {
    return fail("INVALID_VELOCITY_LIMITS", "Runtime controller needs finite positive generalized velocity limits");
  }
  if (!options.velocity_limits.empty()) {
    if (options.velocity_limits.size() != static_cast<size_t>(dofs)) {
      return fail("INVALID_VELOCITY_LIMITS", "Override must match active base + left + right controller order");
    }
    limits = limits.cwiseMin(Eigen::Map<const Eigen::VectorXd>(options.velocity_limits.data(), dofs));
  }
  // The solver still uses its original runtime caps. Stricter check caps are evaluated below.
  std::shared_ptr<PoseTaskCommon> selected;
  size_t selected_index = 0;
  for (size_t i = 0; i < snapshot.tasks.size(); ++i) {
    if (snapshot.tasks[i]->id() == goal.task_id) {
      selected = std::dynamic_pointer_cast<PoseTaskCommon>(snapshot.tasks[i]); selected_index = i; break;
    }
  }
  if (!selected || !selected->enabled() ||
    (!std::dynamic_pointer_cast<FramePoseTask>(selected) &&
    !std::dynamic_pointer_cast<EndEffectorPoseTask>(selected)))
  {return fail("POSE_TASK_UNAVAILABLE", "Selected enabled task must implement the Pose backend");}
  Vector6 activation = Vector6::Ones();
  if (const auto frame = std::dynamic_pointer_cast<FramePoseTask>(selected)) {
    activation = frame->activation();
  }
  // Optional whole-body nominal, streamed to robot_nominal exactly like the Pose executor.
  sura_manipulation_actions::WholeBodyNominal nominal;
  std::shared_ptr<RobotNominalTask> nominal_task;
  std::vector<Eigen::Index> nominal_columns;
  if (!goal.nominal_joints.points.empty() || !goal.nominal_base.points.empty()) {
    if (!nominal.init(goal.nominal_joints, goal.nominal_base, reason)) {return fail("INVALID_NOMINAL", reason);}
    if (nominal.frame() != snapshot.model->world_frame()) {
      return fail("FRAME_MISMATCH", "Nominal trajectory must use the Task Priority world frame");
    }
    nominal_task = find_robot_nominal_task(snapshot.tasks);
    if (!nominal_task || !nominal_task->enabled()) {
      return fail("NOMINAL_TASK_UNAVAILABLE", "A nominal trajectory requires an enabled RobotNominalTask");
    }
    const auto names = snapshot.model->all_joint_names();
    for (const auto & name : names) {
      const auto found = std::find(nominal.joint_names().begin(), nominal.joint_names().end(), name);
      if (found == nominal.joint_names().end()) {
        return fail("INVALID_NOMINAL", "Nominal trajectory is missing joint " + name);
      }
      nominal_columns.push_back(static_cast<Eigen::Index>(found - nominal.joint_names().begin()));
    }
  }
  auto simulated_time = std::make_shared<std::chrono::steady_clock::time_point>(snapshot.captured);
  TaskContext context{snapshot.model, snapshot.backend, {}, [simulated_time]() {return *simulated_time;}};
  for (auto & task : snapshot.tasks) {StpikTaskAccess::bind(*task, context);}
  if (!selected->set_feedforward_option("auto_update_target_pose",
      rclcpp::Parameter("auto_update_target_pose", false), reason))
  {return fail("POSE_TASK_UNAVAILABLE", reason);}
  std::vector<TaskComputation> computations(snapshot.tasks.size());
  for (size_t i = 0; i < snapshot.tasks.size(); ++i) {snapshot.tasks[i]->prepare_computation(computations[i]);}
  RolloutMetrics metrics(snapshot, options, cost_origin, !rollout || !rollout->command, out);
  struct Observation {double time; Eigen::Isometry3d measured, desired; Vector6 tracking;};
  std::deque<Observation> history;
  const auto wall_start = std::chrono::steady_clock::now();
  const int64_t initial_ns = state.ros_time_valid ? state.ros_time_ns : 1000000000LL;
  const double end = path.duration() + goal.goal_time_tolerance;
  double time = 0.0;
  Eigen::VectorXd joint_target(nominal_columns.size()), joint_rates(joint_target.size());
  sura_manipulation_actions::WholeBodyNominalSample sample;
  bool rank_deficient = false;
  double position_stalled_since = -1.0, orientation_stalled_since = -1.0;
  try {
    while (true) {
      out.time_from_start = time;
      if (canceled && canceled()) {return fail("CANCELED", "STPIK canceled", StpikAction::Result::CANCELED);}
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count() > options.wall_timeout) {
        return fail("CHECK_TIMEOUT", "Offline simulation exceeded wall-time budget; feasibility is unknown",
          StpikAction::Result::UNAVAILABLE);
      }
      const long double offset_ns = static_cast<long double>(time) * 1e9L;
      if (offset_ns > static_cast<long double>(std::numeric_limits<int64_t>::max()) -
        std::max<int64_t>(0, initial_ns)) {
        return fail("INVALID_TIME", "Simulated ROS time overflows");
      }
      state.ros_time_valid = true; state.ros_time_ns = initial_ns + static_cast<int64_t>(offset_ns);
      *simulated_time = snapshot.captured + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time));
      auto desired = path.sample(time);
      auto feedforward = path.sampleVelocity(time);
      if (rollout) {rollout->target(time, desired, feedforward);}
      geometry_msgs::msg::PoseStamped target;
      target.header.frame_id = goal.trajectory.header.frame_id; target.pose = poseMessage(desired);
      if (!selected->set_pose_goal(target) ||
        !selected->set_feedforward(feedforward, selected->feedforward_epoch()))
      {return fail("REFERENCE_REJECTED", "Isolated Pose task rejected reference/feedforward");}
      if (nominal_task) {
        if (!nominal.sample(time, sample, reason)) {return fail("INVALID_NOMINAL", reason);}
        for (Eigen::Index j = 0; j < joint_target.size(); ++j) {
          joint_target(j) = sample.joints(nominal_columns[static_cast<size_t>(j)]);
          joint_rates(j) = sample.joint_velocities(nominal_columns[static_cast<size_t>(j)]);
        }
        if (!apply_robot_nominal_reference(snapshot.tasks, *nominal_task, sample.base,
          sample.base_rates, joint_target, joint_rates, reason))
        {return fail("REFERENCE_REJECTED", "robot_nominal rejected its reference: " + reason);}
      }
      if (reference_update) {reference_update(state, time);}
      snapshot.backend->update(state);
      TaskManager::update_tasks_into(snapshot.tasks, computations, state, *snapshot.backend);
      HierarchySolver::Diagnostic diagnostic;
      std::optional<WholeBodyCommand> initial_command;
      if (time == 0.0 && rollout && rollout->inspect_initial) {
        // Capture diagnostics even if initial safety or tracking subsequently rejects this trial.
        initial_command = snapshot.solver.solve(computations, &diagnostic,
          options.singular_value_tolerance, &rollout->prefix);
        if (diagnostic.valid) {rollout->inspect_initial(state, computations, rollout->prefix);}
      }
      const auto & pose_computation = computations[selected_index];
      if (!pose_computation.active || !pose_computation.has_frame_pose ||
        pose_computation.frame_id != goal.tip_frame || !pose_computation.frame_pose.matrix().allFinite())
      {return fail("POSE_TASK_INACTIVE", "Selected task cannot evaluate the requested end-effector frame");}
      const auto measured = pose_computation.frame_pose;
      if (rollout && rollout->observe_pose) {rollout->observe_pose(time, {measured});}
      const Vector6 raw_tracking = error(desired, measured, axes);
      const Vector6 tracking = error(desired, measured, axes, activation);
      std::copy(raw_tracking.data(), raw_tracking.data() + 6, out.tracking_error.begin());
      for (const auto & task : snapshot.tasks) {
        if (!StpikTaskAccess::safety(*task, state, options.numerical_tolerance, out)) {
          return fail(out.code, out.message.empty() ?
            "Safety constraint violated: " + out.task_id + "/" + out.constraint : out.message);
        }
      }
      if (validate_tasks) {validate_tasks(computations);}
      metrics.sample(out, state, computations, time);
      if (observe) {observe(state, time);}
      if (!tracking.allFinite()) {return fail("NONFINITE_TRACKING", "Invalid Cartesian tracking error");}
      if (time == 0.0 && !within(tracking, path_tolerance, options.numerical_tolerance) &&
        !(rollout && rollout->recovering_tracking))
      {
        return fail("INITIAL_STATE_MISMATCH", "Trajectory start does not match the controller snapshot");
      }
      auto command = initial_command ? std::move(*initial_command) :
        snapshot.solver.solve(computations, &diagnostic, options.singular_value_tolerance,
          rollout ? &rollout->prefix : nullptr);
      if (!diagnostic.valid) {
        if (diagnostic.failing_task < snapshot.tasks.size()) {
          out.task_id = snapshot.tasks[diagnostic.failing_task]->id();
        }
        return fail("SOLVER_FAILURE", diagnostic.message);
      }
      rank_deficient = diagnostic.rank_deficient[selected_index];
      out.minimum_singular_value = std::min(out.minimum_singular_value,
        diagnostic.minimum_singular_values[selected_index]);
      if (rollout) {rollout->command(time, state, computations, tracking, {measured}, rollout->prefix, command);}
      TaskManager::finalize_tasks_command(snapshot.tasks, computations, *snapshot.model,
        command, state.ros_time_ns);
      const auto & velocity = command.generalized_velocity;
      if (rollout) {
        if (const auto failed = changed_prefix_task(computations, rollout->prefix, velocity,
            options.numerical_tolerance))
        {out.task_id = snapshot.tasks[*failed]->id(); return fail("PRIORITY_RESIDUAL", "Higher task velocity changed");}
      }
      if (velocity.size() != dofs || !velocity.allFinite()) {
        return fail("NONFINITE_COMMAND", "Invalid final generalized velocity");
      }
      for (Eigen::Index i = 0; i < dofs; ++i) {
        out.maximum_velocity_ratio = std::max(out.maximum_velocity_ratio, std::abs(velocity(i)) / limits(i));
        if (std::abs(velocity(i)) > limits(i) + options.numerical_tolerance) {
          out.constraint = "generalized_velocity[" + std::to_string(i) + "]";
          return fail("VELOCITY_LIMIT", "Final command exceeds validation/controller velocity cap");
        }
      }
      if (time <= path.duration() && !within(tracking, path_tolerance, options.numerical_tolerance) &&
        !(rollout && rollout->recovering_tracking && rollout->recovering_tracking(time)))
      {
        out.task_id = goal.task_id;
        return fail(rank_deficient ? "TRACKING_SINGULARITY" : "PATH_TRACKING",
          "Cartesian path tolerance exceeded" + std::string(rank_deficient ? " with deficient projected Jacobian" : ""));
      }
      const bool reached = rollout && rollout->stop_when ? rollout->stop_when(time, {measured}) :
        time >= path.duration() && within(tracking, goal_tolerance, options.numerical_tolerance) &&
        (!complete_cartesian || complete_cartesian(state, time));
      if (reached) {
        out.outcome = StpikAction::Result::SUCCESS; out.code = "SUCCESS";
        out.message = "Offline Task Priority simulation reached the goal within all constraints";
        recordState(out, state); return out;
      }
      if (time >= end) {
        out.task_id = goal.task_id;
        if (complete_cartesian && within(tracking, goal_tolerance, options.numerical_tolerance)) {
          return fail("TRANSITION_TIMEOUT", "Posture did not settle within the configured allowance");
        }
        return fail(rank_deficient ? "GOAL_SINGULARITY" : "GOAL_TOLERANCE",
          "Goal not reached within the configured convergence allowance");
      }
      history.push_back({time, measured, desired, tracking});
      while (history.size() > 1 && time - history[1].time >= options.stall_window) {history.pop_front();}
      if (time - history.front().time >= options.stall_window) {
        const auto & old = history.front();
        const Vector6 movement = error(measured, old.measured, axes, activation);
        const Vector6 demand = error(desired, old.desired, axes, activation);
        // Only demand progress on error outside the per-axis goal tolerances.
        const Vector6 excess = (tracking.cwiseAbs() - goal_tolerance -
          Vector6::Constant(options.numerical_tolerance)).cwiseMax(0.0);
        const double position_excess = excess.head<3>().norm();
        const double orientation_excess = excess.tail<3>().norm();
        const bool position_requested = position_excess > 0.0;
        const bool orientation_requested = orientation_excess > 0.0;
        const double position_required = std::min(options.min_position_progress,
          std::max(options.numerical_tolerance, 0.1 * position_excess));
        const double orientation_required = std::min(options.min_orientation_progress,
          std::max(options.numerical_tolerance, 0.1 * orientation_excess));
        const bool position_progress = movement.head<3>().norm() >= position_required ||
          old.tracking.head<3>().norm() - tracking.head<3>().norm() >= position_required;
        const bool orientation_progress = movement.tail<3>().norm() >= orientation_required ||
          old.tracking.tail<3>().norm() - tracking.tail<3>().norm() >= orientation_required;
        const bool position_stalled = position_requested && !position_progress;
        const bool orientation_stalled = orientation_requested && !orientation_progress;
        if (!position_stalled) {position_stalled_since = -1.0;}
        else if (position_stalled_since < 0.0) {position_stalled_since = time;}
        if (!orientation_stalled) {orientation_stalled_since = -1.0;}
        else if (orientation_stalled_since < 0.0) {orientation_stalled_since = time;}
        // Confirm a stall over an additional full window, resetting on any progress.
        const bool position_confirmed = position_stalled_since >= 0.0 &&
          time - position_stalled_since + 1e-12 >= options.stall_window;
        const bool orientation_confirmed = orientation_stalled_since >= 0.0 &&
          time - orientation_stalled_since + 1e-12 >= options.stall_window;
        if (position_confirmed || orientation_confirmed) {
          out.task_id = goal.task_id;
          out.constraint = position_stalled && orientation_stalled ? "position_and_orientation" :
            position_stalled ? "position" : "orientation";
          std::ostringstream diagnostic;
          diagnostic << std::boolalpha << "Insufficient progress; stalled=" << out.constraint
            << "; position_stalled=" << position_stalled
            << "; orientation_stalled=" << orientation_stalled
            << "; window=[" << old.time << ", " << time << "] s"
            << "; position{requested=" << position_requested
            << ", reference_delta_m=" << demand.head<3>().norm()
            << ", measured_delta_m=" << movement.head<3>().norm()
            << ", error_reduction_m=" << old.tracking.head<3>().norm() - tracking.head<3>().norm()
            << ", minimum_progress_m=" << position_required
            << ", configured_maximum_progress_m=" << options.min_position_progress
            << ", error_outside_tolerance_m=" << position_excess << "}"
            << "; orientation{requested=" << orientation_requested
            << ", reference_delta_rad=" << demand.tail<3>().norm()
            << ", measured_delta_rad=" << movement.tail<3>().norm()
            << ", error_reduction_rad=" << old.tracking.tail<3>().norm() - tracking.tail<3>().norm()
            << ", minimum_progress_rad=" << orientation_required
            << ", configured_maximum_progress_rad=" << options.min_orientation_progress
            << ", error_outside_tolerance_rad=" << orientation_excess << "}";
          return fail(rank_deficient ? "STALLED_SINGULARITY" : "STALLED",
            diagnostic.str());
        }
      }
      if (progress) {progress(time, end);}
      const double boundary = time < path.duration() ? path.duration() : end;
      // Avoid an extra sub-nanosecond knot when repeated dt additions fall a
      // few ULPs below the exact end of the segment.
      const double next = boundary - (time + options.dt) < 1e-12 ?
        boundary : time + options.dt;
      const double step = next - time;
      if (!(step > 0.0) || time + step <= time) {return fail("INVALID_TIME_STEP", "Simulation cannot advance time");}
      if (!integrate_kinematic_state(*snapshot.model, velocity, step, state)) {
        return fail("NONFINITE_STATE", "Integrated state is not finite");
      }
      time = next;
    }
  } catch (const std::exception & exception) {
    return fail("SIMULATION_ERROR", exception.what());
  }
}
}  // namespace task_priority_kinematic_control
