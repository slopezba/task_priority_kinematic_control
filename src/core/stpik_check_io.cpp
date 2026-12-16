#include "task_priority_kinematic_control/core/stpik_check_io.hpp"
#include "task_priority_kinematic_control/core/local_prediction.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"

namespace task_priority_kinematic_control
{
bool StpikCheckIO::same_request(const StpikAction::Goal & a, const StpikAction::Goal & b)
{
  return a.prediction == b.prediction && a.trajectory == b.trajectory && a.samples == b.samples &&
    a.nominal_joints == b.nominal_joints && a.nominal_base == b.nominal_base && a.task_id == b.task_id && a.tip_frame == b.tip_frame &&
    a.tolerance_orientation == b.tolerance_orientation && a.path_tolerance == b.path_tolerance &&
    a.goal_tolerance == b.goal_tolerance && a.goal_time_tolerance == b.goal_time_tolerance &&
    a.facing_path == b.facing_path && a.facing_timing == b.facing_timing &&
    (a.facing_path.points.empty() ||
    (a.facing_recovery_time == b.facing_recovery_time && a.roll_window_margin == b.roll_window_margin &&
    a.roll_window_time == b.roll_window_time && a.distance_settle_time == b.distance_settle_time &&
    a.distance_drift_limit == b.distance_drift_limit &&
    a.roll_band_margin == b.roll_band_margin)) &&
    a.transition_joints == b.transition_joints && a.transition_base == b.transition_base &&
    a.transition_joint_tolerance == b.transition_joint_tolerance &&
    a.transition_timeout == b.transition_timeout &&
    a.facing_disabled_tasks == b.facing_disabled_tasks &&
    a.nominal_progress == b.nominal_progress &&
    a.nominal_activation == b.nominal_activation && a.simulate_tasks_enabled == b.simulate_tasks_enabled &&
    a.facing_tasks == b.facing_tasks && a.facing_guard_tasks == b.facing_guard_tasks;
}

std::optional<StpikPlanningSeed> StpikCheckIO::planning_seed(
  const StpikAction::Goal & goal, const StpikOptions & options)
{
  std::scoped_lock lock(mutex_);
  if (!goal.validation_id || goal.validation_id != validated_id_ || !validated_snapshot_ ||
    !validated_request_.planning_only || !same_request(goal, validated_request_) ||
    options.configuration_key() != validated_settings_.configuration_key())
  {return std::nullopt;}
  return StpikPlanningSeed{*validated_snapshot_, planning_report_, planning_trace_};
}

bool StpikCheckIO::facing_ready(
  const std::vector<std::shared_ptr<TaskBase>> & tasks,
  const FacingReadiness::Request & request, std::string & message)
{
  const auto find = [&tasks](const std::string & id) -> std::shared_ptr<TaskBase> {
      for (const auto & task : tasks) {if (task->id() == id) {return task;}}
      return nullptr;
    };
  const auto facing = std::dynamic_pointer_cast<FacingTaskCommon>(find(request.facing_task));
  if (!facing || !facing->enabled()) {
    message = "Enable the facing task '" + request.facing_task + "'"; return false;
  }
  if (facing->left_frame() != request.left_frame || facing->right_frame() != request.right_frame) {
    message = "Facing task frames must be the planner left/right tool frames"; return false;
  }
  using Side = FacingTaskCommon::Side;
  if (facing->offset(Side::Left).use() != request.use_left_offset) {
    message = "Facing task use_left_offset differs from the planned value"; return false;
  }
  if (facing->offset(Side::Right).use() != request.use_right_offset) {
    message = "Facing task use_right_offset differs from the planned value"; return false;
  }
  if (facing->min_distance() > request.min_distance + 1e-9) {
    message = "Facing task min_distance exceeds the planner minimum distance"; return false;
  }
  if (!request.nominal_task.empty()) {
    const auto nominal = std::dynamic_pointer_cast<RobotNominalTask>(find(request.nominal_task));
    if (!nominal || !nominal->enabled()) {
      message = "Enable the RobotNominalTask '" + request.nominal_task + "'"; return false;
    }
    if (StpikTaskAccess::facing_equality(*facing) && nominal->priority() <= facing->priority()) {
      message = "'" + request.nominal_task + "' must have lower priority than '" + request.facing_task + "'";
      return false;
    }
  }
  for (const auto & id : request.disabled_tasks) {
    const auto task = find(id);
    if (task && task->enabled()) {message = "Disable task '" + id + "'"; return false;}
  }
  message = "Facing hierarchy is ready";
  return true;
}

std::vector<std::string> StpikCheckIO::streamedFacingTasks(
  const StpikAction::Goal & goal, const std::vector<std::shared_ptr<TaskBase>> & tasks)
{
  std::vector<std::string> streamed;
  for (const auto & task : tasks) {
    const auto * facing = dynamic_cast<const FacingTaskCommon *>(task.get());
    if (facing && task->enabled() && !StpikTaskAccess::facing_guard(*facing, goal.facing_guard_tasks) &&
      (goal.facing_tasks.empty() || task->id() == goal.task_id ||
      std::find(goal.facing_tasks.begin(), goal.facing_tasks.end(), task->id()) != goal.facing_tasks.end()))
    {streamed.push_back(task->id());}
  }
  return streamed;
}

void StpikCheckIO::accept(const std::shared_ptr<Handle> & handle)
{
  const auto request_time = std::chrono::steady_clock::now();
  std::scoped_lock lock(mutex_);
  handle_ = handle; cancel_.store(handle->is_canceling());
  StpikAction::Result result;
  result.outcome = StpikAction::Result::UNAVAILABLE;
  try {
    request_ = *handle->get_goal(); settings_ = options_();
    if (request_.validation_id != 0) {
      std::string reason;
      if (request_.validation_id != validated_id_ || !validated_snapshot_ ||
        !same_request(request_, validated_request_) ||
        settings_.configuration_key() != validated_settings_.configuration_key() ||
        !validate_(*validated_snapshot_, validated_request_, validated_settings_, reason))
      {
        result.code = "STALE_SNAPSHOT";
        result.message = reason.empty() ? "Validation token does not match this request" : reason;
      } else {
        result.outcome = StpikAction::Result::SUCCESS; result.code = "SUCCESS";
        result.message = "STPIK snapshot remains valid immediately before execution";
        result.validation_id = validated_id_;
      }
      complete(std::move(result)); return;
    }
    validated_snapshot_.reset(); validated_id_ = 0;
    visualization_epoch_.fetch_add(1);
    pending_visualization_ = {};
    auto snapshot = capture_(request_, request_time);
    // Retain the original task state for admission and further candidate planning.
    snapshot_ = StpikTaskAccess::clone(snapshot);
    progress_time_.store(0.0); progress_total_.store(1.0);
    const auto goal = request_;
    auto settings = settings_;
    if (!std::isfinite(goal.budget) || goal.budget < 0.0) {
      throw std::invalid_argument("Invalid STPIK planning budget");
    }
    if (goal.budget > 0.0) {settings.wall_timeout = std::min(settings.wall_timeout, goal.budget);}
    worker_ = std::async(std::launch::async,
      [this, snapshot = std::move(snapshot), goal, settings]() mutable {
        Work work;
        if (!goal.prediction.global_progress.empty()) {
          work.decision = predict_local_segment(snapshot, goal, settings,
            [this]() {return cancel_.load();}, &work.visualize);
          if (!goal.prediction.visualization_id) {work.visualize = {};}
          return work;
        }
        StpikCheck::Observer observe;
        if (goal.planning_only) {
          observe = [&](const WholeBodyState & state, double time) {work.trace.append(state, time);};
        }
        work.decision = StpikCheck::run(std::move(snapshot), goal, settings,
          [this]() {return cancel_.load();}, [this](double time, double total) {
            progress_time_.store(time); progress_total_.store(total);
          }, observe, {}, {}, nullptr, nullptr, true);
        return work;
      });
  } catch (const std::exception & exception) {
    result.code = "CHECK_UNAVAILABLE"; result.message = exception.what(); complete(std::move(result));
  }
}

void StpikCheckIO::complete(StpikAction::Result result)
{
  if (!handle_) {busy_.store(false); return;}
  auto response = std::make_shared<StpikAction::Result>(std::move(result));
  if (response->outcome == StpikAction::Result::FAIL && !handle_->is_canceling()) {
    auto feedback = std::make_shared<StpikAction::Feedback>();
    feedback->time_from_start = response->time_from_start;
    double duration = request_.samples.empty() ?
      request_.trajectory.duration : request_.samples.back().time_from_start;
    if (!request_.facing_timing.empty()) {
      duration = 0.0;
      for (const auto & phase : request_.facing_timing) {duration += phase.duration;}
    } else if (!request_.facing_path.points.empty() && !request_.nominal_joints.points.empty()) {
      const auto & last = request_.nominal_joints.points.back().time_from_start;
      duration = last.sec + 1e-9 * last.nanosec;
    }
    const double total = duration + request_.goal_time_tolerance;
    feedback->progress = total > 0.0 ? std::clamp(response->time_from_start / total, 0.0, 1.0) : 1.0;
    feedback->message = response->code + ": " + response->message;
    handle_->publish_feedback(feedback);
  }
  if (handle_->is_canceling()) {
    response->outcome = StpikAction::Result::CANCELED;
    response->code = "CANCELED"; handle_->canceled(response);
  } else if (response->outcome == StpikAction::Result::SUCCESS) {handle_->succeed(response);}
  else {handle_->abort(response);}
  handle_.reset(); snapshot_.reset(); busy_.store(false);
}

void StpikCheckIO::poll()
{
  std::scoped_lock lock(mutex_);
  if (visualization_worker_.valid() &&
    visualization_worker_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    try {visualization_worker_.get();} catch (const std::exception &) {}
  }
  if (!visualization_worker_.valid() && pending_visualization_) {
    visualization_worker_ = std::async(std::launch::async, std::move(pending_visualization_));
    pending_visualization_ = {};
  }
  if (!handle_ || !worker_.valid()) {return;}
  if (worker_.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
    if (cancel_.load()) {return;}
    auto feedback = std::make_shared<StpikAction::Feedback>();
    feedback->time_from_start = progress_time_.load();
    const double total = progress_total_.load();
    feedback->progress = total > 0.0 ? std::clamp(feedback->time_from_start / total, 0.0, 1.0) : 1.0;
    feedback->message = "Simulating isolated Task Priority hierarchy";
    handle_->publish_feedback(feedback); return;
  }
  StpikAction::Result result;
  try {
    auto work = worker_.get();
    result = std::move(work.decision);
    if (cancel_.load()) {
      result.outcome = StpikAction::Result::CANCELED;
      result.code = "CANCELED"; result.message = "STPIK canceled before admission to execution";
    } else if (result.outcome == StpikAction::Result::SUCCESS ||
      (!request_.prediction.global_continuation.progress.empty() && result.nominal_checked))
    {
      std::string reason;
      if (!snapshot_ || options_().configuration_key() != settings_.configuration_key() ||
        (!request_.planning_only && !validate_(*snapshot_, request_, settings_, reason))) {
        result.outcome = StpikAction::Result::UNAVAILABLE;
        result.code = "STALE_SNAPSHOT"; result.message = reason.empty() ? "STPIK settings changed during simulation" : reason;
      } else {
        validated_snapshot_ = std::move(snapshot_); validated_request_ = request_;
        validated_settings_ = settings_; validated_id_ = ++next_id_;
        result.validation_id = validated_id_;
        if (request_.planning_only) {
          planning_report_ = result;
          planning_trace_ = std::move(work.trace);
        }
        if (work.visualize) {
          pending_visualization_ = [this, publisher = visualization_publisher_,
              id = request_.prediction.visualization_id, epoch = visualization_epoch_.load(),
              visualize = std::move(work.visualize)] {
              const auto canceled = [this, epoch] {return visualization_epoch_.load() != epoch;};
              auto paths = visualize(canceled);
              if (canceled()) {return;}
              Visualization message;
              message.id = id;
              message.explored_paths = std::move(paths.explored_paths);
              message.left_path = std::move(paths.left_path);
              message.right_path = std::move(paths.right_path);
              publisher->publish(message);
            };
        }
      }
    }
  } catch (const std::exception & exception) {
    result.outcome = StpikAction::Result::UNAVAILABLE;
    result.code = "CHECK_UNAVAILABLE"; result.message = exception.what();
  }
  complete(std::move(result));
}

void StpikCheckIO::stop()
{
  cancel_.store(true);
  visualization_epoch_.fetch_add(1);
  timer_.reset(); server_.reset(); facing_service_.reset();
  std::scoped_lock lock(mutex_);
  if (worker_.valid()) {
    worker_.wait();
    try {worker_.get();} catch (const std::exception &) {}
  }
  if (handle_) {
    StpikAction::Result result; result.outcome = StpikAction::Result::UNAVAILABLE;
    result.code = "CHECK_UNAVAILABLE"; result.message = "STPIK host stopped";
    complete(std::move(result));
  }
  pending_visualization_ = {};
  if (visualization_worker_.valid()) {
    try {visualization_worker_.get();} catch (const std::exception &) {}
  }
  visualization_publisher_.reset();
  snapshot_.reset(); validated_snapshot_.reset(); validated_id_ = 0; busy_.store(false);
}
}  // namespace task_priority_kinematic_control
