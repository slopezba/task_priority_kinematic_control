#include "task_priority_kinematic_control/core/disturbance_io.hpp"

#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include "sura_manipulation_actions/base_trajectory_sampling.hpp"

#include <algorithm>
#include <cmath>

namespace task_priority_kinematic_control
{
namespace sm = sura_manipulation_actions;
namespace
{
constexpr double reference_gain = 8.0;
constexpr double position_tolerance = 0.00005;
constexpr double angle_tolerance = 0.0002;
constexpr auto admission_timeout = std::chrono::seconds(2);

Eigen::Vector3d rotation_error(const WholeBodyState & desired, const WholeBodyState & measured)
{
  return pose_math::quaternion_error(
    Eigen::Quaterniond(pose_math::base_pose_from_state(desired).linear()),
    Eigen::Quaterniond(pose_math::base_pose_from_state(measured).linear()));
}
}  // namespace

std::string disturbance_readiness_failures(std::initializer_list<std::pair<bool, const char *>> conditions)
{
  std::string failures;
  for (const auto & condition : conditions) {
    if (!condition.first) {
      if (!failures.empty()) {failures += ", ";}
      failures += condition.second;
    }
  }
  return failures;
}

std::string DisturbanceIO::unavailable_conditions() const
{
  auto failures = readiness_failures_ ? readiness_failures_() : std::string();
  if (!state_->ros_time_valid) {
    if (!failures.empty()) {failures += ", ";}
    failures += "state_.ros_time_valid";
  }
  return failures.empty() ? "readiness changed" : failures;
}

void DisturbanceSettling::reset(const WholeBodyState & state)
{
  previous_ = state;
  stationary_ = false;
  still_seconds_ = 0.0;
}

void DisturbanceSettling::observe(const WholeBodyState & state, double speed_limit)
{
  if (state.joint_positions.size() != previous_.joint_positions.size()) {
    reset(state);
    return;
  }
  const double dt = (state.ros_time_ns - previous_.ros_time_ns) * 1e-9;
  if (dt == 0.0) {return;}
  const double joint_motion = state.joint_positions.size() ?
    (state.joint_positions - previous_.joint_positions).lpNorm<Eigen::Infinity>() : 0.0;
  stationary_ = dt > 0.0 && joint_motion <= speed_limit * dt &&
    (state.base_position - previous_.base_position).norm() <= speed_limit * dt &&
    rotation_error(state, previous_).norm() <= speed_limit * dt;
  still_seconds_ = stationary_ ? still_seconds_ + dt : 0.0;
  previous_ = state;
}

void DisturbanceIO::call(const Service::Request & request, Service::Response & response)
{
  if (!enabled_) {response.message = "Disturbance injection is disabled"; return;}
  if (!valid_disturbance_request(request, response.message)) {return;}
  if (request.mode == "cancel") {
    if (!request_) {response.message = "No disturbance is armed"; return;}
    response.accepted = true;
    response.id = id_;
    response.message = "Disturbance canceled";
    finish(response.message, true, false);
    return;
  }
  if (request_ || worker_.valid()) {
    response.message = "A disturbance is already armed or winding down"; return;
  }

  request_ = request;
  ++id_;
  result_ = DisturbanceResult();
  result_.id = id_;
  result_.mode = request.mode;
  result_.relative_to_current = request.relative_to_current;
  result_.requested_tool_displacement = request.tool_displacement;
  result_.initial_tangent_norm = result_.initial_normal_norm = result_.initial_hierarchy_error_norm =
    std::numeric_limits<double>::quiet_NaN();
  result_.release_residual_norm = std::numeric_limits<double>::quiet_NaN();
  result_.trigger_progress = -1.0;
  result_.tangent_norm = result_.normal_norm = result_.hierarchy_error_norm =
    std::numeric_limits<double>::quiet_NaN();
  response.accepted = true;
  response.id = id_;
  response.message = "Armed for the predictive progress stream";
  Status status;
  status.id = id_;
  status.trigger_progress = request.trigger_progress;
  status.settle_timeout = request.relative_to_current ? settle_timeout_ : 0.0;
  status_pub_->publish(status);
}

void DisturbanceIO::receive(const DisturbanceAnchor & message)
{
  if (!request_ || message.id != id_) {return;}
  if (message.cancel) {
    finish("Predictive execution canceled during disturbance", true, false);
    return;
  }
  if (!std::isfinite(message.progress) || message.progress < 0 || message.progress > 1 ||
    (request_->trigger_progress >= 0 && message.progress < request_->trigger_progress))
  {return;}
  last_anchor_ = Clock::now();
  if (anchor_) {return;}
  anchor_ = message;
  result_.trigger_progress = message.progress;
  result_.header = message.command.header;
  // Give the frozen references a cycle to reach the live control loop before
  // taking ownership of its command. Kinematic replay has no plant latency.
  capture_at_ = kinematic_ ? Clock::now() : Clock::now() + std::chrono::milliseconds(100);
}

void DisturbanceIO::capture()
{
  try {
    const auto & message = *anchor_;
    const auto options = options_();
    StpikSnapshot snapshot;
    std::string unavailable;
    const auto capture_started = Clock::now();
    {
      std::scoped_lock lock(*mutex_);
      if (ready_() && state_->ros_time_valid) {
        holding_ = true;
        snapshot = StpikTaskAccess::capture(*state_, *model_, *backend_, *solver_,
          (*manager_)->tasks(), message.pose_task, Clock::now(), message.facing_tasks);
        captured_backend_ = snapshot.source_backend;
      } else {unavailable = unavailable_conditions();}
    }
    if (!captured_backend_) {
      finish("Controller is not ready to capture a disturbance: " +
        (unavailable.empty() ? "kinematics backend unavailable" : unavailable), false, true);
      return;
    }
    if (request_->relative_to_current) {last_anchor_ += Clock::now() - capture_started;}
    planning_started_ = Clock::now();
    canceled_ = std::make_shared<std::atomic_bool>(false);
    worker_ = std::async(std::launch::async,
      [snapshot = std::move(snapshot), message, options, request = *request_,
      token = canceled_, live = !kinematic_, hierarchy_ratio = hierarchy_ratio_, norm_ratio = norm_ratio_]() mutable {
        Prepared prepared;
        const auto started = Clock::now();
        try {
          prepared.planner = std::make_unique<DisturbancePlanner>(std::move(snapshot), message, options,
            hierarchy_ratio, norm_ratio);
          prepared.plan = prepared.planner->plan(request, live, [token] {return token->load();});
        } catch (const std::exception & exception) {prepared.reason = exception.what();}
        prepared.plan_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        return prepared;
      });
  } catch (const std::exception & exception) {finish(exception.what(), false, true);}
}

bool DisturbanceIO::start(Prepared & prepared, std::string & reason)
{
  std::scoped_lock lock(*mutex_);
  if (end_ != End::None || backend_->get() != captured_backend_) {
    std::string changed = "Measured state changed during preflight: controller or backend changed";
    if (!ready_()) {changed += ", " + unavailable_conditions();}
    throw std::runtime_error(changed);
  }
  if (!ready_() || (request_->relative_to_current && !state_->ros_time_valid)) {
    reason = "Measured state changed during preflight: " + unavailable_conditions();
    return false;
  }
  const auto & initial = prepared.plan.path.front();
  if (request_->relative_to_current) {
    const auto started = Clock::now();
    planner_->rebase(prepared.plan, *state_, *request_, !kinematic_);
    // Revalidation holds the host mutex and this callback group. Do not count
    // its time against the frozen-anchor receipt watchdog.
    last_anchor_ += Clock::now() - started;
  } else if ((state_->joint_positions - initial.joint_positions).lpNorm<Eigen::Infinity>() > angle_tolerance ||
    (!prepared.plan.fixed_base && ((state_->base_position - initial.base_position).norm() > position_tolerance ||
    rotation_error(*state_, initial).norm() > angle_tolerance)))
  {reason = "Measured state changed during preflight"; return false;}
  if (!request_->relative_to_current) {planner_->record_absolute_start(*state_);}
  else {motion_.reset(*state_);}
  start_ns_ = state_->ros_time_ns;
  plan_ = std::move(prepared.plan);
  applying_ = !request_->relative_to_current;
  start_drift_limit_ = 2.0 * std::max(request_->tangent_norm, request_->normal_norm);
  admission_deadline_ = Clock::now() + admission_timeout;
  simulated_command_.setZero();
  return true;
}

void DisturbanceIO::poll()
{
  if (worker_.valid() && worker_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    auto prepared = worker_.get();
    if (request_) {
      result_.plan_seconds = prepared.plan_seconds;
      planner_ = std::move(prepared.planner);
      if (!prepared.reason.empty()) {finish(prepared.reason, false, true); return;}
      // The norm that realises a requested tool displacement sets the later tolerances.
      request_->normal_norm = prepared.plan.request.normal_norm;
      prepared_ = std::move(prepared);
      admission_deadline_ = Clock::now() + admission_timeout;
    }
  }
  if (!request_ || !anchor_) {return;}
  if (Clock::now() - last_anchor_ > std::chrono::seconds(2)) {
    finish("Frozen progress stream timed out", false, true); return;
  }
  if (prepared_) {
    std::string reason;
    try {
      if (!start(*prepared_, reason)) {
        if (!request_->relative_to_current || Clock::now() >= admission_deadline_) {
          finish(reason, false, true);
        }
        return;
      }
      prepared_.reset();
      // A lengthy rebase can make the cached navigation sample stale while
      // the control loop is blocked on the mutex. Wait for a fresh update.
      if (request_->relative_to_current) {return;}
    } catch (const std::exception & exception) {finish(exception.what(), false, true); return;}
  }

  if (!worker_.valid() && !planner_ && Clock::now() >= capture_at_) {
    if (request_->relative_to_current) {
      bool can_capture = false;
      bool available;
      std::string unavailable;
      {
        std::scoped_lock lock(*mutex_);
        available = ready_() && state_->ros_time_valid && end_ == End::None;
        if (available) {
          if (!settling_) {
            // Stop the command while the executor keeps sending the frozen anchor.
            holding_ = settling_ = true;
            settle_started_ = Clock::now();
            motion_.reset(*state_);
          }
          result_.settle_wait_seconds = std::chrono::duration<double>(Clock::now() - settle_started_).count();
          can_capture = motion_.ready(settle_window_, settle_timeout_, result_.settle_wait_seconds);
          if (can_capture) {
            result_.settled_before_capture = motion_.settled(settle_window_);
            settling_ = false;
          }
        } else {
          if (end_ != End::None) {unavailable = "controller clock or motion ownership changed";}
          if (!ready_() || !state_->ros_time_valid) {
            if (!unavailable.empty()) {unavailable += ", ";}
            unavailable += unavailable_conditions();
          }
        }
      }
      if (!available) {finish("Controller state became stale or changed before capture: " + unavailable, false, true); return;}
      if (!can_capture) {return;}
    }
    capture();
    return;
  }
  End end;
  std::string unavailable;
  {
    std::scoped_lock lock(*mutex_);
    end = end_;
    if (request_->relative_to_current && !applying_) {
      if (end == End::None && captured_backend_ && backend_->get() != captured_backend_) {end = End::Changed;}
      // The worker is isolated from live observations. Readiness is checked
      // again at admission, and the first actual control update must be ready.
      if (end == End::None && !plan_.path.empty() && Clock::now() >= admission_deadline_) {
        end = End::Unavailable;
        unavailable = ready_() ? "no fresh control update after preflight" : unavailable_conditions();
      }
    } else if (!ready_()) {
      end = End::Unavailable;
      unavailable = unavailable_conditions();
    }
  }
  switch (end) {
    case End::Reached: finish("Disturbance applied", false, false); break;
    case End::Released: finish("Disturbance released after reference tracking timeout", false, false); break;
    case End::Unsafe: finish("Measured state violated a safety boundary", false, true); break;
    case End::Hierarchy: finish("Measured state left the in-manifold hierarchy tolerance", false, true); break;
    case End::Timeout: finish("Measured state did not reach the disturbed reference", false, true); break;
    case End::Unavailable: finish("Controller state became stale or unavailable: " + unavailable, false, true); break;
    case End::Changed: finish("Controller clock or motion ownership changed during application", false, true); break;
    case End::Drift: finish("Measured state changed during preflight", false, true); break;
    case End::None: break;
  }
}

void DisturbanceIO::finish(const std::string & reason, bool canceled, bool infeasible)
{
  if (canceled_) {canceled_->store(true);}
  if (worker_.valid()) {result_.plan_seconds = std::chrono::duration<double>(Clock::now() - planning_started_).count();}
  WholeBodyState measured;
  bool moved;
  DisturbancePlan retired;
  {
    std::scoped_lock lock(*mutex_);
    moved = moved_;
    measured = *state_;
    retired = std::move(plan_);
    plan_ = {};
    result_.reference_reached = end_ == End::Reached && !canceled && !infeasible;
    holding_ = moved_ = settling_ = applying_ = false;
    end_ = End::None;
  }
  result_.reason = reason;
  result_.infeasible = infeasible;
  result_.canceled = canceled;
  if (planner_) {
    try {
      planner_->measure(measured, result_);
      if (!canceled && !infeasible && !retired.release_feasible(result_, *request_))
      {
        result_.infeasible = true;
        result_.reason = "Measured terminal norms or hierarchy error missed their tolerances";
      }
    } catch (const std::exception & exception) {
      result_.infeasible = infeasible || (!canceled && !request_->relative_to_current);
      result_.reason += std::string(". Diagnostics unavailable: ") + exception.what();
    }
  }
  if (!moved) {
    result_.joint_names = (*model_)->all_joint_names();
    result_.delta_joints.assign(result_.joint_names.size(), 0.0);
    result_.delta_base.fill(0.0);
    result_.achieved_tangent_norm = result_.achieved_normal_norm = 0.0;
    result_.achieved_tool_displacement = 0.0;
    result_.release_residual_norm = std::numeric_limits<double>::quiet_NaN();
  }
  if (result_pub_) {result_pub_->publish(result_);}

  Status status;
  status.id = id_;
  status.trigger_progress = result_.trigger_progress;
  status.finished = true;
  status.applied = moved;
  if (status_pub_) {status_pub_->publish(status);}
  request_.reset();
  anchor_.reset();
  planner_.reset();
  prepared_.reset();
  captured_backend_ = nullptr;
}

bool DisturbanceIO::begin_application(const WholeBodyState & state, int64_t now_ns)
{
  if (applying_) {return true;}
  if (backend_->get() != captured_backend_) {end_ = End::Changed; return false;}
  if (!ready_() || !state.ros_time_valid) {return false;}
  // The chosen path was safety-checked at the measured rebase state. Reject
  // substantial drift while waiting for the first fresh controller update.
  planner_->difference(state, plan_.path.front(), residual_);
  if (!(residual_.norm() <= start_drift_limit_)) {end_ = End::Drift; return false;}
  start_ns_ = now_ns;
  motion_.reset(state);
  applying_ = true;
  return true;
}

void DisturbanceIO::simulate(WholeBodyState & state, int64_t now_ns)
{
  if (!kinematic_) {return;}
  if (!holding_) {
    if (simulated_ && now_ns > state.ros_time_ns) {
      integrate_kinematic_state(**model_, simulated_command_,
        std::min(0.1, (now_ns - state.ros_time_ns) * 1e-9), state);
    }
    return;
  }
  if (plan_.path.empty() || end_ != End::None) {return;}
  if (plan_.relative_to_current && !begin_application(state, now_ns)) {return;}
  if (now_ns < start_ns_) {end_ = End::Changed; return;}
  const double fraction = std::min(1.0, (now_ns - start_ns_) * 1e-9 / plan_.duration);
  const double point = fraction * (plan_.path.size() - 1);
  const auto i = std::min(static_cast<size_t>(point), plan_.path.size() - 2);
  const double u = point - i;
  const auto & from = plan_.path[i];
  const auto & to = plan_.path[i + 1];
  state.joint_positions = (1 - u) * from.joint_positions + u * to.joint_positions;
  state.joint_velocities.setZero();
  if (!plan_.fixed_base) {
    state.base_position = (1 - u) * from.base_position + u * to.base_position;
    const Eigen::Quaterniond a(pose_math::base_pose_from_state(from).linear());
    const Eigen::Quaterniond b(pose_math::base_pose_from_state(to).linear());
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = a.slerp(u, b).toRotationMatrix();
    state.base_rpy = sm::baseCoordinates(pose).tail<3>();
  }
  simulated_ = moved_ = true;
  if (fraction == 1.0 && !plan_.relative_to_current) {end_ = End::Reached;}
}

void DisturbanceIO::command(const WholeBodyState & state,
  const TaskManager & manager, Eigen::VectorXd & velocity)
{
  if (!holding_) {return;}
  velocity.setZero();
  if (end_ != End::None) {return;}
  if (settling_ || plan_.relative_to_current) {motion_.observe(state, settle_speed_);}
  if (plan_.path.empty()) {return;}
  if (kinematic_ && !plan_.relative_to_current) {return;}
  if (backend_->get() != captured_backend_) {end_ = End::Changed; return;}
  if (manager.arm_motion_stopped() || !manager.collision_clearance_safe() || (state.joint_positions.array() < plan_.lower.array()).any() ||
    (state.joint_positions.array() > plan_.upper.array()).any())
  {end_ = End::Unsafe; return;}

  if (plan_.preserve_hierarchy) {
    double squared_error = 0.0;
    const auto & computations = manager.computations();
    if (computations.size() < plan_.prefix_size) {end_ = End::Changed; return;}
    for (size_t i = 0; i < plan_.prefix_size; ++i) {
      const auto & task = computations[i];
      if (!task.active) {continue;}
      for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
        if (task.structural_zero_rows && task.jacobian.row(row).isZero(0.0)) {continue;}
        if (row >= task.error.size()) {end_ = End::Hierarchy; return;}
        squared_error += task.error(row) * task.error(row);
      }
    }
    if (!std::isfinite(squared_error) ||
      squared_error > plan_.hierarchy_tolerance * plan_.hierarchy_tolerance)
    {end_ = End::Hierarchy; return;}
  }

  if (plan_.relative_to_current && !begin_application(state, state.ros_time_ns)) {return;}
  const double elapsed = (state.ros_time_ns - start_ns_) * 1e-9;
  if (elapsed < 0) {end_ = End::Changed; return;}
  if (plan_.relative_to_current) {
    if (elapsed >= plan_.duration) {
      planner_->difference(plan_.path.back(), state, residual_);
      const auto completion = plan_.relative_completion(elapsed, residual_.norm(), motion_.stationary());
      if (completion != DisturbanceCompletion::Tracking) {
        end_ = completion == DisturbanceCompletion::Reached ? End::Reached : End::Released;
        return;
      }
    }
    if (kinematic_) {return;}
  } else if (elapsed > plan_.duration + disturbance_settle_time) {end_ = End::Timeout; return;}
  const double point = std::min(1.0, elapsed / plan_.duration) * (plan_.path.size() - 1);
  const auto i = std::min(static_cast<size_t>(point), plan_.path.size() - 2);
  const double u = point - i;
  const auto & a = plan_.path[i];
  const auto & b = plan_.path[i + 1];
  const auto & axes = (*model_)->active_base_dofs();
  const double rate = elapsed < plan_.duration ? (plan_.path.size() - 1) / plan_.duration : 0.0;
  const auto joints = state.joint_positions.size();
  velocity.tail(joints) = reference_gain *
    (a.joint_positions + u * (b.joint_positions - a.joint_positions) - state.joint_positions);
  double position_error = 0.0, angle_error = 0.0;
  if (!plan_.fixed_base) {
    const Eigen::Vector3d step = b.base_position - a.base_position;
    const Eigen::Vector3d p = a.base_position + u * step - state.base_position;
    const Eigen::Vector3d angular_step = rotation_error(b, a);
    const Eigen::Vector3d w = (1 - u) * rotation_error(a, state) + u * rotation_error(b, state);
    for (size_t j = 0; j < axes.size(); ++j) {
      const auto axis = axes[j];
      if (axis < 3) {
        velocity(j) = reference_gain * p(axis) + rate * step(axis);
        position_error = std::max(position_error, std::abs(p(axis)));
      } else {
        velocity(j) = reference_gain * w(axis - 3) + rate * angular_step(axis - 3);
        angle_error = std::max(angle_error, std::abs(w(axis - 3)));
      }
    }
  }
  if (!plan_.relative_to_current && elapsed >= plan_.duration && velocity.tail(joints).lpNorm<Eigen::Infinity>() <= reference_gain * angle_tolerance &&
    position_error <= position_tolerance && angle_error <= angle_tolerance)
  {
    velocity.setZero();
    end_ = End::Reached;
    return;
  }
  velocity.tail(joints) += rate * (b.joint_positions - a.joint_positions);
  for (Eigen::Index j = 0; j < velocity.size(); ++j) {
    velocity(j) = std::clamp(velocity(j), -plan_.velocity_limits(j), plan_.velocity_limits(j));
  }
  moved_ = true;
}
}  // namespace task_priority_kinematic_control
