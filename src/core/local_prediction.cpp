#include "task_priority_kinematic_control/core/local_prediction.hpp"
#include "task_priority_kinematic_control/core/exploration_strategy.hpp"
#include "task_priority_kinematic_control/core/progress_reference.hpp"
#include "task_priority_kinematic_control/core/recovery_diagnostics.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/self_collision_avoidance_task.hpp"

#include <Eigen/SVD>
#include <array>
#include <optional>
#include <map>
#include <set>

namespace task_priority_kinematic_control
{
namespace
{
namespace sm = sura_manipulation_actions;
using Segment = sm::msg::LocalSegment;
using Clock = std::chrono::steady_clock;
using Vector = Eigen::VectorXd;

const std::vector<std::string> default_strategies{"nominal", "physical_progress", "axis"};

void unsetDiagnostics(sm::msg::RecoveryDiagnostics & message)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  message.e_h_norm = message.e_g_norm = message.e_t_norm = message.e_n_norm = nan;
  message.operational_coupling = message.progress_predictor = message.d_rec = nan;
  message.rho = message.r_g = message.sigma_min = nan;
}

geometry_msgs::msg::Pose poseMessage(const Eigen::Isometry3d & pose)
{
  geometry_msgs::msg::Pose out;
  out.position.x = pose.translation().x();
  out.position.y = pose.translation().y();
  out.position.z = pose.translation().z();
  const Eigen::Quaterniond orientation(pose.rotation());
  out.orientation.x = orientation.x();
  out.orientation.y = orientation.y();
  out.orientation.z = orientation.z();
  out.orientation.w = orientation.w();
  return out;
}

struct RecoverySample
{
  Eigen::MatrixXd jacobian, basis;
  Vector e_h;
  WholeBodyState state;
  double progress;
  double r_g;
};

struct ExploredPath
{
  sm::msg::LocalCandidatePath path;
  std::optional<StpikSnapshot> endpoint;
  std::optional<RecoverySample> first_diagnostics, last_diagnostics;
  double progress = 0.0;
  double rate = 0.0;
};

struct Trial
{
  Segment segment;
  StpikAction::Result report;
  std::string strategy;
  Eigen::MatrixXd initial_basis;
  std::vector<RecoverySample> diagnostics;
  double exploration_cost = 0;
  double first_error = 0.0;
  size_t path_index = 0;
  double cost = std::numeric_limits<double>::infinity();
  bool rejoined = false;
};

struct BlockingTask
{
  size_t index;
  std::string reason;
  Eigen::MatrixXd jacobian;
};

class Search
{
public:
  Search(
    StpikSnapshot snapshot, StpikAction::Goal request, const StpikOptions & options,
    const StpikCheck::Canceled & canceled)
  : start_(std::move(snapshot)), goal_(std::move(request)), p_(goal_.prediction),
    budget_(p_.in_recovery ? p_.recovery_budget : p_.budget),
    progress_policy_(parseProgressPolicy(p_.progress_policy)),
    options_(options), validation_options_(options), canceled_(canceled)
  {
    options_.dt = p_.dt;
    const auto & start = start_;
    const auto & goal = goal_;
    std::string reason;
    if (!start.unavailable_reason.empty() || !start.model || !start.backend) {
      throw std::runtime_error("Snapshot unavailable: " + start.unavailable_reason);
    }
    const bool facing = !goal.facing_path.points.empty();
    sm::CartesianPosePath path;
    sm::ProgressNominal global;
    if (!options_.valid(reason) || !validation_options_.valid(reason) ||
      (!facing && !path.initTimed(goal.trajectory, reason)) ||
      !global.init(goal.nominal_joints, goal.nominal_base, p_.global_progress, reason, facing))
    {throw std::invalid_argument(reason);}
    names_ = start.model->all_joint_names();
    if (goal.nominal_joints.joint_names != names_ ||
      goal.nominal_base.header.frame_id != start.model->world_frame())
    {
      throw std::invalid_argument("Global nominal must use controller joint order and world frame");
    }
    for (double limit : {p_.horizon, p_.budget, p_.recovery_budget, p_.position_scale, p_.angle_scale}) {
      if (!std::isfinite(limit) || limit <= 0) {
        throw std::invalid_argument("Invalid prediction limits");
      }
    }
    for (double value :
      {p_.progress_rate_scale, p_.retreat_window, p_.gain, p_.amplitude, p_.recovery_threshold,
        p_.improvement, p_.visualization_budget})
    {
      if (!std::isfinite(value) || value < 0) {
        throw std::invalid_argument("Invalid recovery parameters");
      }
    }
    for (double w : p_.weights) {
      if (!std::isfinite(w) || w < 0) {throw std::invalid_argument("Invalid prediction weights");}
    }
    if (p_.weights.size() != 6 && p_.weights.size() != 8) {
      throw std::invalid_argument("Prediction requires six or eight weights");
    }
    std::copy(p_.weights.begin(), p_.weights.end(), weights_.begin());
    if (std::any_of(p_.posture_offsets.begin(), p_.posture_offsets.end(),
      [](double offset) {return !std::isfinite(offset) || offset < 0;}))
    {throw std::invalid_argument("Posture offsets must be finite and nonnegative");}
    for (const auto & name : p_.strategies) {
      if (name != "nominal" && name != "physical_progress" && name != "axis" &&
        name != "forward_posture" && name != "backward_posture" && name != "free_random" &&
        name != "free_combination" && name != "svd" && name != "cost_gradient")
      {throw std::invalid_argument("Unknown exploration strategy: " + name);}
      if (std::count(p_.strategies.begin(), p_.strategies.end(), name) != 1) {
        throw std::invalid_argument("Duplicate exploration strategy: " + name);
      }
    }
    if (p_.strategy_names.size() != p_.strategy_successes.size()) {
      throw std::invalid_argument("Prediction strategy history arrays must have the same size");
    }
    for (const auto & name : p_.strategies) {
      const auto it = std::find(p_.strategy_names.begin(), p_.strategy_names.end(), name);
      successes_.push_back(it == p_.strategy_names.end() ? 0 :
        p_.strategy_successes[it - p_.strategy_names.begin()]);
    }
    if (!(0 <= p_.start_progress && p_.start_progress <= p_.maximum_progress &&
      p_.maximum_progress <= 1) ||
      !std::isfinite(p_.incumbent_elapsed) || p_.incumbent_elapsed < 0 ||
      p_.horizon / options_.dt > 10000 || p_.horizon / validation_options_.dt > 10000)
    {throw std::invalid_argument("Invalid prediction horizon or progress");}
    if (!p_.streamed_prefix.progress.empty()) {
      sm::WholeBodyNominal prefix;
      if (!std::isfinite(p_.blend_time) || p_.blend_time <= 0.0 ||
        p_.streamed_prefix.progress.size() != p_.streamed_prefix.joints.points.size() ||
        p_.streamed_prefix.progress.size() < 2 ||
        !prefix.init(p_.streamed_prefix.joints, p_.streamed_prefix.base, reason) ||
        !prefix.sample(p_.application_offset, splice_reference_, reason))
      {throw std::invalid_argument("Invalid prediction splice: " + reason);}
      splice_phase_ = sm::segmentPhase(p_.streamed_prefix, p_.application_offset);
    }
    const auto task = find_robot_nominal_task(start.tasks);
    const auto cut = std::find(start.tasks.begin(), start.tasks.end(), task);
    if (!task || !task->enabled()) {
      throw std::invalid_argument("Enabled robot_nominal is required");
    }
    cut_ = cut - start.tasks.begin();
    auto selected = std::find_if(
      start.tasks.begin(), cut, [&](const auto & t) {
        return t->id() == goal.task_id;
      });
    if (selected == cut) {
      throw std::invalid_argument(facing ? "Facing reference task must precede robot_nominal" :
        "Tip task must precede robot_nominal");
    }
    primary_ = selected - start.tasks.begin();
    if (const auto * frame = dynamic_cast<const FramePoseTask *>(selected->get())) {
      activation_ = frame->activation();
    }
    if (!p_.incumbent.progress.empty()) {
      if (p_.incumbent.progress.size() < 2 ||
        p_.incumbent.progress.size() != p_.incumbent.joints.points.size() ||
        p_.incumbent.joints.joint_names != names_ ||
        !incumbent_.init(p_.incumbent.joints, p_.incumbent.base, reason))
      {throw std::invalid_argument("Invalid incumbent: " + reason);}
      for (double s : p_.incumbent.progress) {
        if (!(s >= 0 && s <= 1)) {throw std::invalid_argument("Invalid incumbent progress");}
      }
    }
    const auto & joints = start.backend->joint_metadata();
    if (!joints.empty() && joints.size() != names_.size()) {
      throw std::invalid_argument("Joint metadata must use controller joint order");
    }
    scales_ = recoveryScales(*start.model, joints, p_.position_scale, p_.angle_scale);
    for (size_t j = 0; j < joints.size(); ++j) {
      if (joints[j].continuous) {continuous_.push_back(j);}
    }
    global.unwrapContinuous(continuous_);
    if (facing) {
      const auto primary = dynamic_cast<const FacingTaskCommon *>(selected->get());
      if (!primary || !primary->enabled()) {throw std::invalid_argument("Enabled facing reference task is required");}
      std::optional<double> roll_band;
      size_t roll_order = goal.facing_tasks.size();
      for (size_t i = 0; i < start.tasks.size(); ++i) {
        const auto follower = dynamic_cast<const FacingTaskCommon *>(start.tasks[i].get());
        if (!follower || !follower->enabled()) {continue;}
        const auto listed = std::find(goal.facing_tasks.begin(), goal.facing_tasks.end(), follower->id());
        if (!goal.facing_tasks.empty() && listed == goal.facing_tasks.end() &&
          follower->id() != goal.task_id) {continue;}
        if (i >= cut_) {
          throw std::invalid_argument("Facing task must precede robot_nominal: " + follower->id());
        }
        if (StpikTaskAccess::facing_guard(*follower, goal.facing_guard_tasks)) {continue;}
        reference_tasks_.push_back(i);
        const auto roll = dynamic_cast<const FacingRollTask *>(follower);
        if (roll && (goal.facing_tasks.empty() ? roll_order == 0 :
          static_cast<size_t>(listed - goal.facing_tasks.begin()) < roll_order))
        {
          roll_order = goal.facing_tasks.empty() ? 1 : listed - goal.facing_tasks.begin();
          if (roll->mode() == FacingMode::SetBased) {roll_band = roll->band().activate_at();}
          else {roll_band.reset();}
        }
      }
      if (std::find(reference_tasks_.begin(), reference_tasks_.end(), primary_) == reference_tasks_.end()) {
        throw std::invalid_argument("The primary facing reference must be a follower");
      }
      nominal_activation_ = goal.nominal_activation;
      if (nominal_activation_.empty()) {nominal_activation_.assign(6 + names_.size(), true);}
      if (nominal_activation_.size() != 6 + names_.size()) {
        throw std::invalid_argument("Facing nominal activation must include six base rows and both arms");
      }
      std::fill_n(nominal_activation_.begin(), 6, false);
      auto reference = std::make_unique<FacingReference>(goal, options, primary->min_distance(),
        roll_band, std::move(global));
      facing_reference_ = reference.get();
      nominal_backend_ = start.backend->clone();
      if (!nominal_backend_) {throw std::runtime_error("Cannot clone facing nominal kinematics");}
      task_reference_ = std::move(reference);
    } else {
      auto reference = std::make_unique<FramePoseReference>(
        std::move(path), goal, options, selected->get(), std::move(global));
      pose_reference_ = reference.get();
      task_reference_ = std::move(reference);
    }
    global_ = task_reference_->wholeBodyNominal();
    const double duration = task_reference_->duration();
    const double rate = duration > 0 ? 1.0 / duration : 0.0;
    advance_ = std::min(1.0, rate * p_.horizon * p_.progress_rate_scale);
  }

  StpikAction::Result run()
  {
    const ExplorationStrategy::Expired budget_expired = [this] {return expired();};
    ExplorationCandidate nominal_candidate{};
    NominalStrategy().generate(
      [&](const ExplorationCandidate & candidate) {nominal_candidate = candidate;},
      budget_expired);
    const bool supervising = !p_.global_continuation.progress.empty();
    Segment continuation = supervising ? p_.global_continuation : reference(nominal_candidate.progress);
    if (supervising) {
      std::string error;
      if (continuation.progress.size() < 2 ||
        continuation.progress.size() != continuation.joints.points.size() ||
        continuation.joints.joint_names != names_ ||
        !timed_nominal_.init(continuation.joints, continuation.base, error) ||
        std::abs(timed_nominal_.duration() - p_.horizon) > 1e-8 ||
        std::abs(continuation.progress.front() - p_.start_progress) > 1e-6 ||
        std::any_of(continuation.progress.begin(), continuation.progress.end(),
          [](double s) {return !(s >= 0.0 && s <= 1.0);}))
      {throw std::invalid_argument("Invalid timed nominal continuation: " + error);}
    }
    constrainMonotone(continuation);
    const bool nominal_enabled =
      std::find(p_.strategies.begin(), p_.strategies.end(), "nominal") != p_.strategies.end();
    const bool inspect_only = !nominal_enabled && !supervising && !p_.in_recovery;
    Trial incumbent = simulate(continuation, nominal_candidate, "nominal",
      inspect_only ? RolloutMode::Inspect : RolloutMode::Nominal);
    const bool nominal_feasible = std::isfinite(incumbent.cost);
    const bool nominal_unavailable = incumbent.report.outcome == StpikAction::Result::UNAVAILABLE;
    const double continuation_cost = incumbent.cost;
    const bool nominal_checked = nominal_feasible || incumbent.report.outcome == StpikAction::Result::FAIL;
    const bool recovering = (incumbent.report.configuration_error > p_.recovery_threshold &&
      incumbent.report.configuration_error >= 0.9 * incumbent.first_error) || p_.force_recovery;
    const bool stalled = !supervising && advance_ > 0 &&
      continuation.progress.back() <= p_.start_progress && p_.start_progress < 1;
    const bool recovery_required = !nominal_feasible || recovering || stalled;
    const bool hysteresis = (nominal_enabled || supervising) && p_.rejoin_periods &&
      !p_.incumbent_strategy.empty() && p_.incumbent_strategy != "nominal";
    const uint32_t rejoin_streak = hysteresis && nominal_feasible && (!supervising || !recovering) ?
      std::min(p_.rejoin_streak, p_.rejoin_periods - 1) + 1 : 0;
    const bool rejoining = hysteresis && rejoin_streak >= p_.rejoin_periods;
    visualize_ = recovery_required || p_.in_recovery || hysteresis;
    recovery_progress_policy_ = progress_policy_ == ProgressPolicy::Hold && !visualize_ ?
      ProgressPolicy::Full : progress_policy_;
    Trial best;
    if (recovery_progress_policy_ == ProgressPolicy::Hold) {
      // The moving forecast is used for admission and rejoin. Only the held
      // rollouts are recovery candidates.
      explored_.clear();
      trials_ = 0;
      applyProgressPolicy(recovery_progress_policy_, nominal_candidate.progress);
      continuation = reference(nominal_candidate.progress);
      if (nominal_enabled || supervising) {
        best = simulate(continuation, nominal_candidate, "nominal", RolloutMode::Nominal);
      } else {
        best = std::move(incumbent);
      }
    } else if (!hysteresis || rejoining || !nominal_feasible) {
      best = std::move(incumbent);
    }
    if (p_.explore && !rejoining && visualize_ && !expired() &&
      (!nominal_unavailable || p_.in_recovery || hysteresis))
    {
      if (!p_.adaptive && p_.strategies == default_strategies) {
        // Keep the original order and each guide's own initial basis for the default search.
        PhysicalProgressStrategy(advance_, recovery_progress_policy_).generate(
          [&](const ExplorationCandidate & candidate) {
            const Segment guide = reference(candidate.progress);
            auto shot = simulate(guide, candidate, "physical_progress", RolloutMode::Shoot);
            consider(shot, candidate, best);
            AxisStrategy(candidate.progress, shot.initial_basis, p_.amplitude).generate(
              [&](const ExplorationCandidate & probe) {
                consider(simulate(guide, probe, "axis", RolloutMode::Shoot), probe, best);
              }, budget_expired);
          }, budget_expired);
      } else {
        explore(continuation, best);
      }
    }
    if (recovery_progress_policy_ != ProgressPolicy::Hold &&
      hysteresis && !rejoining && nominal_feasible && !std::isfinite(best.cost))
    {
      best = std::move(incumbent);
    }
    if (supervising && std::isfinite(best.cost) &&
      (best.strategy != "nominal" || recovery_progress_policy_ == ProgressPolicy::Hold) && !isCanceled())
    {
      // Replay the selected, blended prefix with the controller's validation step.
      // Exploration has its own budget. This replay is bounded by the check timeout.
      auto validated = simulate(best.segment, {}, best.strategy, RolloutMode::Validate);
      best.report = std::move(validated.report);
      best.diagnostics = std::move(validated.diagnostics);
      best.rejoined = validated.rejoined;
      if (!std::isfinite(validated.cost)) {
        best.cost = validated.cost;
        best.report.message = "Recovery prefix failed fine-step validation: " + best.report.message;
        best.report.code = "LOCAL_REVALIDATION_FAILED";
      }
    }
    auto out = std::move(best.report);
    out.continuation_cost = continuation_cost;
    out.segment_cost = best.cost;
    out.candidates = trials_;
    out.compute_seconds = elapsed();
    if (isCanceled()) {
      out.outcome = out.CANCELED; out.code = "CANCELED";
    } else if (std::isfinite(best.cost)) {
      out.outcome = out.SUCCESS; out.code = "SUCCESS"; out.segment = std::move(best.segment);
      out.message = "Kinematic continuation validated by closed-loop replay";
      out.selected_strategy = best.strategy;
      const auto strategy = std::find(p_.strategies.begin(), p_.strategies.end(), best.strategy);
      if (strategy != p_.strategies.end()) {
        auto & successes = successes_[strategy - p_.strategies.begin()];
        if (successes < std::numeric_limits<uint32_t>::max()) {++successes;}
      }
    } else if (out.code != "LOCAL_REVALIDATION_FAILED" &&
      !(p_.in_recovery && out.outcome == out.UNAVAILABLE))
    {
      const bool timed_out = !p_.in_recovery && (expired() || out.code == "CHECK_TIMEOUT");
      out.outcome = timed_out ? out.UNAVAILABLE : out.FAIL;
      out.message = out.code + ": " + out.message;
      out.code = timed_out ? "PREDICTION_TIMEOUT" : "NO_LOCAL_CONTINUATION";
    }
    out.rho = rho_;
    out.rho_progress = rho_progress_;
    out.projected_singular_values = singular_values_;
    out.null_space_dimension = initial_basis_.cols();
    out.prefix_rank = initial_rank_;
    out.blocking_task = blocking_task_;
    out.blocking_reason = blocking_reason_;
    out.strategy_names = p_.strategies;
    out.strategy_successes = successes_;
    out.rejoin_streak = rejoin_streak;
    out.recovery_required = recovery_required;
    out.nominal_checked = nominal_checked;
    out.segment_rejoined = out.outcome == out.SUCCESS && best.rejoined;
    out.rejoin_position_tolerance = options_.rejoin_position_tolerance;
    out.rejoin_orientation_tolerance = options_.rejoin_orientation_tolerance;
    if (visualize_ && facing_reference_ && out.outcome == out.SUCCESS) {selected_path_ = best.path_index;}
    // Factor the diagnostic Jacobians after the timed search and validation.
    if (decision_sample_) {
      fillDiagnostics(*decision_sample_, out.decision_diagnostics);
    } else {
      unsetDiagnostics(out.decision_diagnostics);
    }
    for (size_t i = 0; i < best.diagnostics.size(); ++i) {
      fillDiagnostics(best.diagnostics[i], out.trace[i]);
    }
    return out;
  }

  bool hasVisualization() const {return visualize_ && !isCanceled();}

  void visualize(StpikAction::Result & out, const StpikCheck::Canceled & canceled)
  {
    if (canceled && canceled()) {return;}
    // Draw continuations with a separate budget, after the execution decision.
    const double visualization_budget = p_.visualization_budget > 0.0 ?
      p_.visualization_budget : p_.budget;
    const auto recovery_deadline = Clock::now() +
      std::chrono::duration<double>(visualization_budget);
    const auto extend = [&](ExploredPath & candidate, const auto & deadline) {
        if (!candidate.endpoint || Clock::now() >= deadline || (canceled && canceled())) {return;}
        try {
          recover(candidate, [&] {return Clock::now() >= deadline || (canceled && canceled());});
        } catch (const std::exception &) {
          // Keep the sampled prefix when this visualization cannot continue.
        }
      };
    auto * selected = selected_path_ ? &explored_[*selected_path_] : nullptr;
    if (selected) {
      const auto prefix_size = selected->path.poses.size();
      extend(*selected, recovery_deadline);
      if (canceled && canceled()) {return;}
      // The executed prefix and the visualization-only recovery share their endpoint.
      out.left_path.poses.clear();
      out.right_path.poses.clear();
      const auto append = [](auto & path, const auto & pose) {
          auto & sample = path.poses.emplace_back();
          sample.header = path.header;
          sample.pose = pose;
        };
      for (const auto & sample : out.trace) {
        append(out.left_path, sample.tip_pose);
        append(out.right_path, sample.right_tool_pose);
      }
      for (size_t i = prefix_size; i < selected->path.poses.size(); ++i) {
        append(out.left_path, selected->path.poses[i]);
        append(out.right_path, selected->path.right_poses[i]);
      }
    }
    size_t pending = std::count_if(explored_.begin(), explored_.end(),
      [selected](const auto & candidate) {return &candidate != selected && candidate.endpoint;});
    for (auto & candidate : explored_) {
      if (canceled && canceled()) {return;}
      if (&candidate != selected && candidate.endpoint) {
        const auto now = Clock::now();
        const auto deadline = facing_reference_ ? recovery_deadline :
          now + (recovery_deadline - now) / static_cast<double>(pending--);
        extend(candidate, deadline);
      }
      out.explored_paths.push_back(std::move(candidate.path));
    }
    for (size_t i = 0; i < explored_.size(); ++i) {
      const auto & candidate = explored_[i];
      if (candidate.first_diagnostics) {
        fillDiagnostics(*candidate.first_diagnostics, out.explored_paths[i].first_diagnostics);
        fillDiagnostics(*candidate.last_diagnostics, out.explored_paths[i].last_diagnostics);
      }
    }
  }

private:
  double elapsed() const {return std::chrono::duration<double>(Clock::now() - started_).count();}
  bool isCanceled() const {return canceled_ && canceled_();}
  bool expired() const {return isCanceled() || elapsed() >= budget_;}
  bool strategyExpired() const
  {
    return isCanceled() || elapsed() >= std::min(budget_, strategy_deadline_);
  }

  void explore(const Segment & continuation, Trial & best)
  {
    std::vector<StrategyShare> order;
    if (p_.adaptive) {
      const auto forward = rho_.empty() ? rho_.end() : rho_.begin() + 1;
      const auto backward = forward + (rho_.empty() ? 0 : p_.posture_offsets.size());
      const double forward_rho = forward == backward ? 0.0 : *std::max_element(forward, backward);
      const double backward_rho = backward == rho_.end() ? 0.0 :
        *std::max_element(backward, rho_.end());
      const double sigma = singular_values_.empty() ?
        (blocking_task_.empty() ? std::numeric_limits<double>::infinity() : 0.0) :
        singular_values_.back();
      order = adaptiveStrategyOrder(p_.strategies, successes_, forward_rho, backward_rho,
          sigma, options_.singular_value_tolerance);
    } else {
      for (size_t i = 0; i < p_.strategies.size(); ++i) {
        if (p_.strategies[i] != "nominal") {order.push_back({i, 1.0});}
      }
    }
    double weights_left = 0;
    for (const auto & share : order) {weights_left += share.weight;}
    const ExplorationStrategy::Expired time_up = [this] {return strategyExpired();};
    for (const auto & [index, weight] : order) {
      if (expired()) {break;}
      if (p_.adaptive) {
        // Divide remaining wall time proportionally. Unused slices pass to the remaining strategies.
        const double now = elapsed();
        strategy_deadline_ = now + (budget_ - now) * weight / weights_left;
        weights_left -= weight;
      }
      const auto & name = p_.strategies[index];
      const ExplorationStrategy::Visit visit = [&](const ExplorationCandidate & candidate) {
          auto progress = candidate.progress;
          if (!applyProgressPolicy(recovery_progress_policy_, progress)) {return;}
          if (progress.follow_incumbent) {
            consider(simulate(continuation, candidate, name, RolloutMode::Shoot), candidate, best);
            return;
          }
          const Segment guide = reference(progress);
          consider(simulate(guide, candidate, name, RolloutMode::Shoot), candidate, best);
        };
      if (name == "physical_progress") {
        PhysicalProgressStrategy(advance_, recovery_progress_policy_).generate(visit, time_up);
      } else if (name == "axis") {
        AxisStrategy({1.0, true}, initial_basis_, p_.amplitude).generate(visit, time_up);
      } else if (name == "forward_posture" || name == "backward_posture") {
        PostureStrategy(p_.posture_offsets, name == "forward_posture" ? 1.0 : -1.0)
        .generate(visit, time_up);
      } else if (name == "free_random") {
        FreeRandomStrategy(initial_basis_, p_.amplitude, p_.random_count, p_.random_seed)
        .generate(visit, time_up);
      } else if (name == "free_combination") {
        FreeCombinationStrategy(initial_basis_, p_.amplitude, p_.combination_count)
        .generate(visit, time_up);
      } else if (name == "svd") {
        SvdStrategy(svd_directions_, p_.amplitude, p_.svd_count).generate(visit, time_up);
      } else if (name == "cost_gradient") {
        CostGradientStrategy([&] {return descentDirection(continuation);}, p_.amplitude)
        .generate(visit, time_up);
      }
    }
    strategy_deadline_ = std::numeric_limits<double>::infinity();
  }

  std::optional<BlockingTask> blocking(
    const WholeBodyState & state, const std::vector<std::shared_ptr<TaskBase>> & tasks,
    const std::vector<TaskComputation> & computations) const
  {
    double smallest_margin = std::numeric_limits<double>::infinity();
    double largest_error = -1.0;
    std::optional<BlockingTask> constraint, prefix_task;
    for (size_t i = 0; i < computations.size(); ++i) {
      const auto & task = computations[i];
      if (!task.active || task.jacobian.cols() != scales_.size()) {continue;}
      Eigen::MatrixXd rows(task.jacobian.rows(), scales_.size());
      Eigen::Index used = 0;
      double error = 0;
      for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
        const double norm = task.jacobian.row(row).norm();
        if (task.structural_zero_rows && norm == 0) {continue;}
        rows.row(used++) = task.jacobian.row(row);
        if (row < task.error.size()) {
          // Normalize each residual by how much one unit of scaled tangent motion can change it.
          const double scale = task.jacobian.row(row).cwiseProduct(scales_.transpose()).norm();
          error = std::max(error, std::abs(task.error(row)) / std::max(1e-6, scale));
        }
      }
      if (!used) {continue;}
      if (task.structural_zero_rows) {
        const auto margin = StpikTaskAccess::active_set_margin(*tasks[i], state, task.jacobian);
        if (margin && *margin < smallest_margin) {
          smallest_margin = *margin;
          constraint = BlockingTask{i, "smallest_active_constraint_margin", rows.topRows(used)};
        }
      }
      if (i < cut_ && error > largest_error) {
        largest_error = error;
        prefix_task = BlockingTask{i, "largest_normalized_prefix_error", rows.topRows(used)};
      }
    }
    return constraint ? std::move(constraint) : std::move(prefix_task);
  }

  Eigen::MatrixXd projectedJacobian(
    const BlockingTask & task, const HierarchySolver::Prefix & prefix) const
  {
    // Task Jacobians take physical velocities, while Z is in scaled coordinates.
    return task.jacobian * scales_.asDiagonal() * prefix.basis;
  }

  double postureRho(double progress, const WholeBodyState & state, const Eigen::MatrixXd & basis) const
  {
    return projectionRatio(basis, tangent(global_->sample(progress, 0), state, false));
  }

  void updateRecoveryMargin(
    double & minimum, const PreventiveMargin & margin, Eigen::Index free_dofs) const
  {
    // Both numerator and gradient are normalized by the preventive band width.
    // Use the local slope in scaled, unlocked configuration coordinates for L_i.
    // Signed distance to activation in band widths: 1 - deficit.
    const double activation_margin = 1.0 - margin.deficit;
    if (margin.gradient.size() != scales_.size() || !std::isfinite(activation_margin)) {
      return;
    }
    const double slope = margin.gradient.tail(free_dofs).cwiseProduct(
      scales_.tail(free_dofs).transpose()).norm();
    if (std::isfinite(slope) && slope > 0.0) {
      minimum = std::min(minimum, activation_margin / slope);
    }
  }

  RecoverySample captureRecoverySample(
    double progress, const WholeBodyState & state, const std::vector<TaskComputation> & computations,
    const HierarchySolver::Prefix & prefix, double margin) const
  {
    const Eigen::Index dofs = scales_.size() - prefix.locked_leading_dofs;
    Eigen::Index capacity = 0;
    for (size_t i = 0; i < cut_; ++i) {
      if (computations[i].active) {capacity += computations[i].jacobian.rows();}
    }
    RecoverySample sample{
      Eigen::MatrixXd(capacity, dofs), prefix.basis.bottomRows(dofs), Vector(capacity), state,
      progress, std::isfinite(margin) ? margin : std::numeric_limits<double>::quiet_NaN()};
    Eigen::Index count = 0;
    for (size_t i = 0; i < cut_; ++i) {
      const auto & task = computations[i];
      if (!task.active) {continue;}
      for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
        if (task.structural_zero_rows && task.jacobian.row(row).isZero(0.0)) {continue;}
        sample.jacobian.row(count) = task.jacobian.row(row).tail(dofs).cwiseProduct(
          scales_.tail(dofs).transpose());
        sample.e_h(count++) = row < task.error.size() ?
          task.error(row) : std::numeric_limits<double>::quiet_NaN();
      }
    }
    sample.jacobian.conservativeResize(count, Eigen::NoChange);
    sample.e_h.conservativeResize(count);
    return sample;
  }

  template<typename Message>
  void fillDiagnostics(const RecoverySample & sample, Message & message) const
  {
    constexpr double step = 1e-5;
    const double low = std::max(0.0, sample.progress - step);
    const double high = std::min(1.0, sample.progress + step);
    const auto before = global_->sample(low, 0.0);
    const auto after = global_->sample(high, 0.0);
    WholeBodyState nominal_before = sample.state;
    nominal_before.base_position = before.pose.translation();
    nominal_before.base_rpy = before.base.tail<3>();
    nominal_before.joint_positions = before.joints;
    const Eigen::Index dofs = sample.jacobian.cols();
    const Vector derivative = tangent(after, nominal_before, false).tail(dofs) / (high - low);
    const Vector e_g = tangent(global_->sample(sample.progress, 0.0), sample.state, false).tail(dofs);
    const auto result = recoveryDiagnostics(sample.jacobian, sample.e_h, e_g, derivative, sample.basis);
    message.e_h_norm = result.e_h_norm;
    message.e_g_norm = result.e_g_norm;
    message.e_t_norm = result.e_t_norm;
    message.e_n_norm = result.e_n_norm;
    message.operational_coupling = result.operational_coupling;
    message.progress_predictor = result.progress_predictor;
    message.d_rec = result.d_rec;
    message.rho = result.rho;
    message.r_g = sample.r_g;
    message.sigma_min = result.sigma_min;
  }

  void measureInitial(
    const WholeBodyState & state, const std::vector<std::shared_ptr<TaskBase>> & tasks,
    const std::vector<TaskComputation> & computations, const HierarchySolver::Prefix & prefix)
  {
    initial_basis_ = prefix.basis;
    initial_rank_ = prefix.rank;
    double margin = std::numeric_limits<double>::infinity();
    for (const auto & task : tasks) {
      for (const auto & m : StpikTaskAccess::preventive_margins(*task, state)) {
        updateRecoveryMargin(margin, m, scales_.size() - prefix.locked_leading_dofs);
      }
    }
    decision_sample_ = captureRecoverySample(p_.start_progress, state, computations, prefix, margin);
    const auto collect = [&](double s) {
        if (isCanceled()) {throw std::runtime_error("Local prediction canceled");}
        rho_progress_.push_back(std::clamp(s, 0.0, 1.0));
        rho_.push_back(postureRho(rho_progress_.back(), state, initial_basis_));
      };
    collect(p_.start_progress);
    for (double offset : p_.posture_offsets) {collect(p_.start_progress + offset);}
    for (double offset : p_.posture_offsets) {collect(p_.start_progress - offset);}
    if (const auto task = blocking(state, tasks, computations)) {
      blocking_task_ = tasks[task->index]->id();
      blocking_reason_ = task->reason;
      if (prefix.basis.cols()) {
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(projectedJacobian(*task, prefix), Eigen::ComputeThinV);
        const auto & values = svd.singularValues();
        singular_values_.assign(values.data(), values.data() + values.size());
        svd_directions_ = prefix.basis * svd.matrixV();
      }
    } else {
      blocking_reason_ = "no_active_prefix_task";
    }
  }

  double manipulabilityCost(
    const WholeBodyState & state, const std::vector<std::shared_ptr<TaskBase>> & tasks,
    const std::vector<TaskComputation> & computations, const HierarchySolver::Prefix & prefix) const
  {
    const auto task = blocking(state, tasks, computations);
    if (!task) {return 0;}
    double sigma_min = 0.0;
    if (prefix.basis.cols()) {
      const Eigen::JacobiSVD<Eigen::MatrixXd> svd(projectedJacobian(*task, prefix));
      sigma_min = svd.singularValues().tail<1>()(0);
    }
    // The projected rows of a strict prefix task can be exactly zero.
    return -std::log(std::clamp(sigma_min, 1e-6, 1.0));
  }

  Segment knots(
    const std::vector<double> & times, const std::vector<double> & progress,
    const std::vector<sm::BaseCoordinates> & base, const std::vector<Vector> & joints) const
  {
    Segment out;
    std::string reason;
    if (!sm::buildWholeBodyNominal(
        times, base, joints, names_, start_.model->world_frame(),
        out.joints, out.base, reason)) {throw std::runtime_error(reason);}
    out.progress = progress;
    return out;
  }

  void constrainMonotone(Segment & segment) const
  {
    if (progress_policy_ != ProgressPolicy::Monotone) {return;}
    const bool has_rates = segment.progress_rates.size() == segment.progress.size();
    for (size_t i = 1; i < segment.progress.size(); ++i) {
      segment.progress[i] = std::max(segment.progress[i], segment.progress[i - 1]);
      if (!has_rates) {continue;}
      const double dt = sm::baseTrajectorySeconds(segment.joints.points[i].time_from_start) -
        sm::baseTrajectorySeconds(segment.joints.points[i - 1].time_from_start);
      // Bound the Hermite tangents by the secant on both adjacent intervals.
      const double limit = 1.5 * (segment.progress[i] - segment.progress[i - 1]) / dt;
      for (size_t knot : {i - 1, i}) {
        auto & rate = segment.progress_rates[knot];
        rate = std::isfinite(rate) ? std::clamp(rate, 0.0, limit) : 0.0;
      }
    }
  }

  Segment reference(const ProgressProfile & profile) const
  {
    const int count = std::max(2, static_cast<int>(std::ceil(p_.horizon / options_.dt)));
    const double retreat_window = progress_policy_ == ProgressPolicy::Monotone ? 0.0 :
      p_.retreat_window;
    const double low = std::max(0.0, p_.maximum_progress - retreat_window);
    std::vector<double> times, progress;
    std::vector<sm::BaseCoordinates> base;
    std::vector<Vector> joints;
    sm::WholeBodyNominalSample splice;
    std::string error;
    if (!incumbent_.empty() && !incumbent_.sample(p_.incumbent_elapsed, splice, error)) {
      throw std::runtime_error(error);
    }
    for (int i = 0; i <= count; ++i) {
      if (isCanceled()) {throw std::runtime_error("Local prediction canceled");}
      const double u = static_cast<double>(i) / count, t = p_.horizon * u;
      double s = profile.at(p_.start_progress, advance_, u, low);
      sm::WholeBodyNominalSample sample;
      if (profile.follow_incumbent && !incumbent_.empty() &&
        p_.incumbent_elapsed + t < incumbent_.duration())
      {
        const double local = p_.incumbent_elapsed + t;
        s = sm::segmentPhase(p_.incumbent, local).s;
        std::string error;
        if (!incumbent_.sample(local, sample, error)) {throw std::runtime_error(error);}
      } else {
        if (profile.follow_incumbent && !incumbent_.empty()) {
          const double extra = p_.incumbent_elapsed + t - incumbent_.duration();
          const double end = p_.incumbent.progress.back();
          s = std::clamp(end + advance_ * extra / p_.horizon, 0.0, 1.0);
        }
        sample = global_->sample(s, 0.0);
      }
      if (!incumbent_.empty() &&
        (i == 0 || (profile.follow_incumbent && p_.incumbent_elapsed + t >= incumbent_.duration())))
      {
        // Join the previous segment continuously. Replay validates the entire
        // transition back to the global reference and its following interval.
        const double extra = std::max(0.0, p_.incumbent_elapsed + t - incumbent_.duration());
        const double blend = i == 0 ? 0.0 : std::clamp(extra / (0.5 * p_.horizon), 0.0, 1.0);
        sm::WholeBodyNominalSample join = splice;
        if (i && !incumbent_.sample(incumbent_.duration(), join, error)) {
          throw std::runtime_error(error);
        }
        sample.joints = (1 - blend) * join.joints + blend * sample.joints;
        sample.pose.translation() = (1 - blend) * join.pose.translation() + blend *
          sample.pose.translation();
        sample.pose.linear() = Eigen::Quaterniond(join.pose.rotation()).slerp(
          blend, Eigen::Quaterniond(sample.pose.rotation())).toRotationMatrix();
        sample.base = sm::baseCoordinates(sample.pose);
      }
      if (i == 0 && incumbent_.empty() && !p_.streamed_prefix.progress.empty()) {sample = splice_reference_;}
      times.push_back(t); progress.push_back(s); joints.push_back(sample.joints);
      base.push_back(base.empty() ? sample.base : sm::baseCoordinates(sample.pose, base.back()));
    }
    auto segment = knots(times, progress, base, joints);
    constrainMonotone(segment);
    return segment;
  }

  Vector tangent(
    const sm::WholeBodyNominalSample & sample, const WholeBodyState & state,
    bool velocity) const
  {
    sm::BaseCoordinates base;
    if (velocity) {
      base << sm::baseLinearVector(sample.twist), sm::baseAngularVector(sample.twist);
    } else {
      base = sm::cartesianTrackingError(
        sample.pose, pose_math::base_pose_from_state(
          state), Eigen::Matrix3d::Identity());
    }
    Vector out(scales_.size());
    const auto & axes = start_.model->active_base_dofs();
    for (size_t i = 0; i < axes.size(); ++i) {out(i) = base(axes[i]);}
    if (facing_reference_) {out.head(axes.size()).setZero();}
    out.tail(state.joint_positions.size()) = velocity ? sample.joint_velocities :
      (sample.joints - state.joint_positions).eval();
    if (!velocity) {
      for (auto j : continuous_) {
        const auto index = static_cast<Eigen::Index>(axes.size() + j);
        out(index) = std::remainder(out(index), 2.0 * std::acos(-1.0));
      }
    }
    return out.cwiseQuotient(scales_);
  }

  void checkJointLimits(const WholeBodyState & state, const WholeBodyCommand & command) const
  {
    const auto & joints = start_.backend->joint_metadata();
    const auto velocity = command.generalized_velocity.tail(state.joint_positions.size());
    const double tolerance = options_.numerical_tolerance;
    for (size_t j = 0; j < joints.size(); ++j) {
      if (state.joint_positions(j) < joints[j].lower - tolerance ||
        state.joint_positions(j) > joints[j].upper + tolerance)
      {throw std::runtime_error("Controller joint position bound exceeded: " + names_[j]);}
      if (std::abs(velocity(j)) > joints[j].velocity + tolerance) {
        throw std::runtime_error("Controller joint velocity bound exceeded: " + names_[j]);
      }
    }
  }

  double clearanceCost(double clearance) const
  {
    return 1.0 / (1.0 + std::max(0.0, clearance) / p_.position_scale);
  }

  static double taskClearance(const TaskBase & task)
  {
    const auto * collision = dynamic_cast<const SelfCollisionAvoidanceTask *>(&task);
    return collision && task.enabled() ? collision->minimum_clearance() :
      std::numeric_limits<double>::infinity();
  }

  double instantaneousCost(
    const WholeBodyState & state, const sm::WholeBodyNominalSample & nominal,
    const sm::WholeBodyNominalSample & streamed, const sm::PathPhase & phase) const
  {
    double cost = weights_[0] * tangent(nominal, state, false).squaredNorm();
    if (!weights_[1] && !weights_[3] && !weights_[6]) {return cost;}
    // Independent samples keep safety latches and backend caches out of the gradient.
    auto snap = StpikTaskAccess::capture(state, start_.model, start_.backend, start_.solver, start_.tasks);
    if (!snap.unavailable_reason.empty()) {return std::numeric_limits<double>::quiet_NaN();}
    const TaskContext context{snap.model, snap.backend, {}, [this] {return start_.captured;}};
    std::vector<TaskComputation> computations(snap.tasks.size());
    for (size_t i = 0; i < snap.tasks.size(); ++i) {
      StpikTaskAccess::bind(*snap.tasks[i], context);
      snap.tasks[i]->prepare_computation(computations[i]);
    }
    const auto task = find_robot_nominal_task(snap.tasks);
    Eigen::Isometry3d desired;
    std::string reason;
    if (facing_reference_) {
      const auto reference = facing_reference_->geometry().command(phase.s, phase.rate);
      for (const auto i : reference_tasks_) {
        auto & follower = static_cast<FacingTaskCommon &>(*snap.tasks[i]);
        if (!follower.set_facing_reference(reference, reason)) {
          return std::numeric_limits<double>::quiet_NaN();
        }
      }
    } else {
      const auto tip = std::dynamic_pointer_cast<PoseTaskCommon>(snap.tasks[primary_]);
      sm::BaseCoordinates feedforward;
      pose_reference_->sample(phase.s, phase.rate, desired, feedforward);
      geometry_msgs::msg::PoseStamped target;
      target.header.frame_id = start_.model->world_frame();
      target.pose = poseMessage(desired);
      if (!tip || !tip->set_feedforward_option("auto_update_target_pose",
          rclcpp::Parameter("auto_update_target_pose", false), reason) ||
        !tip->set_pose_goal(target) || !tip->set_feedforward(feedforward, tip->feedforward_epoch()))
      {return std::numeric_limits<double>::quiet_NaN();}
    }
    if (!task || !apply_robot_nominal_reference(snap.tasks, *task, streamed.base, streamed.base_rates,
        streamed.joints, streamed.joint_velocities, reason, nominal_activation_))
    {return std::numeric_limits<double>::quiet_NaN();}
    snap.backend->update(state);
    TaskManager::update_tasks_into(snap.tasks, computations, state, *snap.backend);
    if (facing_reference_) {
      for (auto & computation : computations) {
        if (computation.jacobian.cols() == scales_.size()) {
          computation.jacobian.leftCols(start_.model->base_dofs()).setZero();
        }
      }
    }
    if (weights_[1]) {
      sm::BaseCoordinates error;
      if (facing_reference_) {
        const auto & primary = static_cast<const FacingTaskCommon &>(*snap.tasks[primary_]);
        using Side = FacingTaskCommon::Side;
        FrameState left, right;
        if (!primary.side_state(*snap.backend, Side::Left, left, reason) ||
          !primary.side_state(*snap.backend, Side::Right, right, reason))
        {return std::numeric_limits<double>::quiet_NaN();}
        const auto rows = facing_reference_->geometry().error(phase.s, {left.pose, right.pose});
        if (!rows.valid) {return std::numeric_limits<double>::quiet_NaN();}
        error = rows.error;
      } else {
        if (!computations[primary_].has_frame_pose) {return std::numeric_limits<double>::quiet_NaN();}
        const auto & q = goal_.tolerance_orientation;
        const auto axes = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
        error = sm::cartesianTrackingError(desired, computations[primary_].frame_pose, axes, activation_);
      }
      cost += weights_[1] * task_reference_->normalizedErrorSquared(phase.s, error);
    }
    if (weights_[3]) {
      double margin = 0.0;
      double clearance = std::numeric_limits<double>::infinity();
      for (const auto & task : snap.tasks) {
        clearance = std::min(clearance, taskClearance(*task));
        for (const auto & m : StpikTaskAccess::preventive_margins(*task, state)) {
          margin += std::pow(std::max(0.0, m.deficit), 2);
        }
      }
      cost += weights_[3] * (margin + clearanceCost(clearance));
    }
    if (weights_[6]) {
      HierarchySolver::Prefix prefix;
      prefix.before_task = cut_;
      prefix.locked_leading_dofs = facing_reference_ ? start_.model->base_dofs() : 0;
      prefix.scales = scales_;
      snap.solver.solve(computations, nullptr, options_.singular_value_tolerance, &prefix);
      cost += weights_[6] * manipulabilityCost(state, snap.tasks, computations, prefix);
    }
    return cost;
  }

  Vector descentDirection(const Segment & continuation) const
  {
    const auto phase = sm::segmentPhase(continuation, 0.0);
    const auto nominal = global_->sample(phase.s, phase.rate);
    sm::WholeBodyNominal reference;
    sm::WholeBodyNominalSample streamed;
    std::string reason;
    if (!reference.init(continuation.joints, continuation.base, reason) ||
      !reference.sample(0.0, streamed, reason))
    {return {};}
    const auto cost_at = [&](const Vector & delta) {
        auto state = start_.initial_state;
        auto pose = pose_math::base_pose_from_state(state);
        Eigen::Vector3d rotation = Eigen::Vector3d::Zero();
        const auto & axes = start_.model->active_base_dofs();
        for (size_t i = 0; i < axes.size(); ++i) {
          if (axes[i] < 3) {pose.translation()(axes[i]) += delta(i);}
          else {rotation(axes[i] - 3) = delta(i);}
        }
        const double angle = rotation.norm();
        if (angle > 0) {
          pose.linear() = Eigen::AngleAxisd(angle, rotation / angle) * pose.linear();
        }
        state.base_position = pose.translation();
        state.base_rpy = sm::baseCoordinates(pose).tail<3>();
        state.joint_positions += delta.tail(state.joint_positions.size());
        try {
          return instantaneousCost(state, nominal, streamed, phase);
        } catch (const std::exception &) {
          // A perturbed state can leave a task's kinematic domain.
          return std::numeric_limits<double>::quiet_NaN();
        }
      };
    // Central differences along Z directly estimate Z^T grad(c), so no
    // evaluations are spent on constrained coordinates. Bound scene evaluations.
    constexpr double step = 1e-3;
    Vector descent = Vector::Zero(initial_basis_.cols());
    const Eigen::Index directions = std::min<Eigen::Index>(descent.size(), 12);
    for (Eigen::Index i = 0; i < directions && !strategyExpired(); ++i) {
      const Vector delta = step * scales_.cwiseProduct(initial_basis_.col(i));
      const double plus = cost_at(delta);
      if (strategyExpired()) {break;}
      const double minus = cost_at(-delta);
      if (std::isfinite(plus) && std::isfinite(minus)) {descent(i) = (minus - plus) / (2 * step);}
    }
    return initial_basis_ * descent;
  }

  void appendToolPoses(sm::msg::LocalCandidatePath & path, const sm::ToolPoses & measured) const
  {
    path.poses.push_back(poseMessage(measured.left));
    if (facing_reference_) {path.right_poses.push_back(poseMessage(measured.right));}
  }

  bool rejoined(double progress, const sm::ToolPoses & measured) const
  {
    if (!task_reference_->rejoined(progress, measured)) {return false;}
    if (!facing_reference_) {return true;}

    // Facing constraints are relative between the tools. Evaluate the global
    // arm posture at the same progress and at the base pose locked by the rollout.
    auto state = start_.initial_state;
    state.joint_positions = global_->sample(progress, 0.0).joints;
    nominal_backend_->update(state);
    const auto & primary = static_cast<const FacingTaskCommon &>(*start_.tasks[primary_]);
    using Side = FacingTaskCommon::Side;
    FrameState left, right;
    std::string reason;
    const auto close = [&](const Eigen::Isometry3d & nominal, const Eigen::Isometry3d & pose) {
        return (nominal.translation() - pose.translation()).norm() <= options_.rejoin_position_tolerance &&
          Eigen::Quaterniond(nominal.rotation()).angularDistance(Eigen::Quaterniond(pose.rotation())) <=
          options_.rejoin_orientation_tolerance;
      };
    return primary.side_state(*nominal_backend_, Side::Left, left, reason) &&
      primary.side_state(*nominal_backend_, Side::Right, right, reason) &&
      close(left.pose, measured.left) && close(right.pose, measured.right);
  }

  void recover(ExploredPath & candidate, const StpikCheck::Canceled & canceled)
  {
    auto & endpoint = *candidate.endpoint;
    const double nominal_rate = recovery_progress_policy_ == ProgressPolicy::Hold ?
      0.0 : advance_ / p_.horizon;
    const double rate = facing_reference_ && candidate.rate > 0.0 ?
      std::min(nominal_rate, candidate.rate) : nominal_rate;
    const double traversal = rate > 0 ? (1.0 - candidate.progress) / rate : 0.0;
    const double duration = std::max(p_.horizon, traversal + goal_.goal_time_tolerance);
    const auto progress = [&](double time) {return std::min(1.0, candidate.progress + rate * time);};
    const auto initial_pose = pose_math::base_pose_from_state(endpoint.initial_state);
    const auto initial_base = sm::baseCoordinates(initial_pose);
    const Vector initial_joints = endpoint.initial_state.joint_positions;
    const double blend_time = 0.5 * p_.horizon;
    // Sampling the reference is bounded independently of the integration step.
    const int count = static_cast<int>(std::clamp(std::ceil(duration / options_.dt), 2.0, 10000.0));
    std::vector<double> times, phases;
    std::vector<sm::BaseCoordinates> base;
    std::vector<Vector> joints;
    for (int i = 0; i <= count; ++i) {
      if (canceled()) {return;}
      const double time = duration * (static_cast<double>(i) / count);
      const double s = progress(time);
      auto sample = global_->sample(s, 0.0);
      for (auto j : continuous_) {
        sample.joints(j) = initial_joints(j) +
          std::remainder(sample.joints(j) - initial_joints(j), 2.0 * std::acos(-1.0));
      }
      const double u = std::min(1.0, time / blend_time);
      const double blend = u * u * (3.0 - 2.0 * u);
      auto pose = sample.pose;
      pose.translation() = (1.0 - blend) * initial_pose.translation() + blend * pose.translation();
      pose.linear() = Eigen::Quaterniond(initial_pose.rotation()).slerp(
        blend, Eigen::Quaterniond(sample.pose.rotation())).toRotationMatrix();
      times.push_back(time);
      phases.push_back(s);
      base.push_back(sm::baseCoordinates(pose, base.empty() ? initial_base : base.back()));
      joints.push_back((1.0 - blend) * initial_joints + blend * sample.joints);
    }
    auto ref = knots(times, phases, base, joints);
    auto tracking = goal_;
    tracking.samples.clear();
    tracking.trajectory.duration = duration;
    tracking.goal_time_tolerance = 0.0;
    StpikCheck::Rollout rollout;
    rollout.prefix.scales = scales_;
    if (facing_reference_) {
      rollout.prefix.before_task = cut_;
      rollout.prefix.locked_leading_dofs = start_.model->base_dofs();
      rollout.facing_phase = [&](double time) {
          const double s = progress(time);
          return sm::PathPhase{s, s < 1.0 ? rate : 0.0};
        };
      tracking.facing_timing.clear();
      tracking.nominal_activation = nominal_activation_;
      tracking.nominal_progress = ref.progress;
    } else {
      rollout.target = [&](double time, Eigen::Isometry3d & pose, sm::BaseCoordinates & velocity) {
          const double s = progress(time);
          pose_reference_->sample(s, s < 1.0 ? rate : 0.0, pose, velocity);
        };
    }
    tracking.nominal_joints = std::move(ref.joints);
    tracking.nominal_base = std::move(ref.base);
    rollout.command = [&](double, const WholeBodyState & state,
        const std::vector<TaskComputation> &, const sm::BaseCoordinates &,
        const sm::ToolPoses &, const HierarchySolver::Prefix &, WholeBodyCommand & command) {
        checkJointLimits(state, command);
      };
    rollout.stop_when = [&](double time, const sm::ToolPoses & pose) {
        if (time > 0.0) {appendToolPoses(candidate.path, pose);}
        return rejoined(progress(time), pose);
      };
    auto result = StpikCheck::run(
      std::move(endpoint), tracking, options_, canceled, {}, {}, {}, {}, &rollout);
    candidate.path.rejoined = result.outcome == result.SUCCESS;
  }

  enum class RolloutMode {Nominal, Replay, Shoot, Inspect, Validate};

  Trial simulate(
    const Segment & ref, const ExplorationCandidate & candidate, const std::string & strategy,
    RolloutMode mode)
  {
    const bool shooting = mode == RolloutMode::Shoot;
    const bool validating = mode == RolloutMode::Validate;
    const bool inspect_only = mode == RolloutMode::Inspect;
    Trial trial;
    trial.strategy = strategy;
    if (isCanceled()) {
      trial.report.outcome = trial.report.CANCELED;
      trial.report.code = "CANCELED";
      return trial;
    }
    if (!inspect_only && !validating) {++trials_;}
    auto snap = StpikTaskAccess::capture(
      start_.initial_state, start_.model, start_.backend,
      start_.solver, start_.tasks);
    snap.captured = start_.captured;
    const auto tasks = snap.tasks;
    auto tracking = goal_;
    tracking.samples.clear();
    tracking.trajectory.duration = p_.horizon;
    tracking.goal_time_tolerance = 0;
    tracking.goal_tolerance = tracking.path_tolerance;
    tracking.nominal_joints = ref.joints; tracking.nominal_base = ref.base;
    StpikCheck::Rollout rollout;
    rollout.prefix.before_task = cut_; rollout.prefix.scales = scales_;
    if (facing_reference_) {
      tracking.facing_timing.clear();
      tracking.nominal_activation = nominal_activation_;
      tracking.nominal_progress = ref.progress;
      rollout.prefix.locked_leading_dofs = start_.model->base_dofs();
      rollout.facing_phase = [&](double time) {return sm::segmentPhase(ref, time);};
    } else {
      rollout.target = [&](double time, Eigen::Isometry3d & pose, sm::BaseCoordinates & velocity) {
          const auto phase = sm::segmentPhase(ref, time);
          pose_reference_->sample(phase.s, phase.rate, pose, velocity);
        };
    }
    if (rho_.empty()) {
      rollout.inspect_initial = [&](const WholeBodyState & state,
          const std::vector<TaskComputation> & computations, const HierarchySolver::Prefix & prefix) {
          measureInitial(state, tasks, computations, prefix);
        };
    }
    if (inspect_only) {
      rollout.command = [](double, const WholeBodyState &, const std::vector<TaskComputation> &,
          const sm::BaseCoordinates &, const sm::ToolPoses &, const HierarchySolver::Prefix &,
          WholeBodyCommand &) {};
      rollout.stop_when = [](double, const sm::ToolPoses &) {return true;};
      trial.report = StpikCheck::run(
        std::move(snap), tracking, options_, [this] {return expired();}, {}, {}, {}, {}, &rollout);
      if (trial.report.outcome == trial.report.SUCCESS) {
        trial.report.code = "NO_FEASIBLE_EXPLORATION";
        trial.report.message = "No enabled exploration strategy found a continuation";
      }
      return trial;
    }
    double sum = 0, terminal = 0, terminal_cartesian = 0;
    double continuability = 0;
    double last_time = 0, confirmed = p_.start_progress;
    Vector previous;
    size_t rank = 0;
    std::set<std::string> active;
    // Distance outside each region that the rollout may still have, by task index.
    std::map<size_t, double> region_allowance;
    std::vector<sm::msg::PredictionSample> trace;
    std::vector<double> times, phases;
    std::vector<sm::BaseCoordinates> base;
    std::vector<Vector> joints;
    ExploredPath explored;
    explored.path.strategy = strategy;
    unsetDiagnostics(explored.path.first_diagnostics);
    unsetDiagnostics(explored.path.last_diagnostics);
    explored.path.mean_progress_rate_sign = std::numeric_limits<double>::quiet_NaN();
    size_t rejoin_sample = 1;
    sm::ToolPoses terminal_poses;
    double initial_tracking_error = 0.0, tracking_error = 0.0;
    if (p_.force_recovery &&
      (strategy != "nominal" || recovery_progress_policy_ == ProgressPolicy::Hold))
    {
      rollout.recovering_tracking = [&](double time) {
          return time < p_.horizon - 1e-9 &&
            tracking_error <= initial_tracking_error + options_.numerical_tolerance;
        };
    }
    rollout.observe_pose = [&](double time, const sm::ToolPoses & pose) {
        appendToolPoses(explored.path, pose);
        terminal_poses = pose;
        if (!facing_reference_ && !rejoined(sm::segmentPhase(ref, time).s, pose)) {
          rejoin_sample = explored.path.poses.size() + 1;
        }
      };
    rollout.command = [&](double time, const WholeBodyState & state,
        const std::vector<TaskComputation> & computations,
        const sm::BaseCoordinates & tip_error, const sm::ToolPoses & measured,
        const HierarchySolver::Prefix & prefix,
        WholeBodyCommand & cmd) {
        const auto phase = sm::segmentPhase(ref, time);
        auto nominal = global_->sample(phase.s, phase.rate);
        if (strategy == "nominal" && !timed_nominal_.empty() &&
          recovery_progress_policy_ != ProgressPolicy::Hold)
        {
          std::string error;
          if (!timed_nominal_.sample(time, nominal, error)) {throw std::runtime_error(error);}
        }
        const Vector deviation = tangent(nominal, state, false);
        if (time == 0) {trial.initial_basis = prefix.basis; trial.first_error = deviation.norm();}
        rank = prefix.rank;
        const double dt = time - last_time;
        last_time = time;
        confirmed = task_reference_->measuredProgress(confirmed, measured);
        tracking_error = task_reference_->normalizedErrorSquared(phase.s, tip_error);
        if (time == 0.0) {initial_tracking_error = tracking_error;}
        try {
          task_reference_->checkTrackingTube(phase.s, confirmed, p_.start_progress);
        } catch (const std::runtime_error &) {
          if (!rollout.recovering_tracking || !rollout.recovering_tracking(time)) {throw;}
        }
        double effort = 0;
        if (shooting) {
          Vector particular = prefix.particular.cwiseQuotient(scales_);
          Vector bias = tangent(nominal, state, true) + p_.gain * deviation - particular;
          if (candidate.posture_offset != 0.0) {
            const double target = phase.s + candidate.posture_offset;
            const double s = std::clamp(target, 0.0, 1.0);
            const bool saturated = target != s || (s == 0.0 && phase.rate < 0.0) ||
              (s == 1.0 && phase.rate > 0.0);
            const double rate = saturated ? 0.0 : phase.rate;
            const auto posture = global_->sample(s, rate);
            bias = tangent(posture, state, true) + p_.gain * tangent(posture, state, false) -
              particular;
          }
          if (candidate.perturbation) {
            bias += *candidate.perturbation;
            effort = (prefix.basis.transpose() * *candidate.perturbation).squaredNorm();
          }
          cmd.generalized_velocity =
            scales_.cwiseProduct(particular + prefix.basis * (prefix.basis.transpose() * bias));
          const auto pose = pose_math::base_pose_from_state(state);
          base.push_back(
            base.empty() ? sm::baseCoordinates(pose) : sm::baseCoordinates(
              pose,
              base.back()));
          times.push_back(time); phases.push_back(phase.s); joints.push_back(state.joint_positions);
        }
        checkJointLimits(state, cmd);
        double clearance = std::numeric_limits<double>::infinity();
        double margin = 0.0;
        double recovery_margin = std::numeric_limits<double>::infinity();
        std::vector<std::string> active_now;
        for (size_t i = 0; i < tasks.size(); ++i) {
          if (!tasks[i]->enabled()) {continue;}
          clearance = std::min(clearance, taskClearance(*tasks[i]));
          for (const auto & m : StpikTaskAccess::preventive_margins(*tasks[i], state)) {
            if (weights_[3]) {
              margin += std::pow(std::max(0.0, m.deficit), 2);
            }
            updateRecoveryMargin(recovery_margin, m, scales_.size() - prefix.locked_leading_dofs);
          }
          PostureRegion region;
          if (i < cut_ &&
            StpikTaskAccess::posture_region(*tasks[i], region) && !region.always_active)
          {
            const double excess = std::max(0.0, region.radial ? region.error.norm() - region.limit(0) :
              (region.error.cwiseAbs() - region.limit).maxCoeff());
            if (time == 0.0) {region_allowance[i] = p_.allow_region_recovery ? excess : 0.0;}
            double & allowance = region_allowance[i];
            if (excess > allowance + options_.numerical_tolerance) {
              throw std::runtime_error("Priority region exceeded: " + tasks[i]->id());
            }
            if (excess == 0.0) {allowance = 0.0;}
          }
          if (computations[i].active && computations[i].structural_zero_rows &&
            !computations[i].jacobian.isZero())
          {
            active.insert(tasks[i]->id()); active_now.push_back(tasks[i]->id());
          }
        }
        const Vector normalized = cmd.generalized_velocity.cwiseQuotient(scales_);
        double smooth = previous.size() &&
          dt > 0 ? ((normalized - previous) / dt).squaredNorm() : 0;
        previous = normalized;
        terminal = deviation.norm();
        terminal_cartesian = tracking_error;
        sm::msg::PredictionSample record;
        record.tip_pose = poseMessage(measured.left);
        if (facing_reference_) {record.right_tool_pose = poseMessage(measured.right);}
        record.elapsed = time; record.progress = phase.s; record.confirmed_progress = confirmed;
        record.hierarchy_rank = rank; record.configuration_error = terminal;
        record.active_constraints = std::move(active_now); record.clearance = clearance;
        std::copy_n(tip_error.data(), 6, record.cartesian_error.begin());
        trace.push_back(std::move(record));
        trial.diagnostics.push_back(captureRecoverySample(
          phase.s, state, computations, prefix, recovery_margin));
        trial.exploration_cost += dt * weights_[5] * effort / p_.horizon;
        sum += dt * (weights_[0] * deviation.squaredNorm() + weights_[1] * terminal_cartesian +
          weights_[3] * (margin + clearanceCost(clearance)) + weights_[4] * smooth + weights_[5] * effort);
        if (weights_[6] && dt > 0) {
          sum += dt * weights_[6] * manipulabilityCost(state, tasks, computations, prefix);
        }
        if (weights_[7] && time >= p_.horizon) {
          // Use the first configured lookahead as the terminal continuability target.
          const double offset = p_.posture_offsets.empty() ? 0.0 : p_.posture_offsets.front();
          continuability = 1.0 - postureRho(std::min(1.0, phase.s + offset), state, prefix.basis);
        }
      };
    const auto & settings = validating ? validation_options_ : options_;
    // Complete the first recovery rollout and the fine replay under the hard check timeout.
    const bool honor_search_budget = !validating && !(p_.in_recovery && mode == RolloutMode::Nominal);
    WholeBodyState terminal_state;
    trial.report = StpikCheck::run(
      snap, tracking, settings, [this, honor_search_budget] {
        return honor_search_budget ? strategyExpired() : isCanceled();
      }, {},
      [&](const WholeBodyState & state, double time) {
        if (time >= p_.horizon - (facing_reference_ ? 1e-9 : 0.0)) {terminal_state = state;}
      }, {}, {}, &rollout);
    trial.report.trace = std::move(trace);
    trial.report.hierarchy_rank = rank;
    trial.report.configuration_error = terminal;
    trial.report.active_constraints.assign(active.begin(), active.end());
    if (trial.report.outcome == trial.report.SUCCESS) {
      trial.rejoined = rejoined(ref.progress.back(), terminal_poses);
      if (validating) {
        trial.cost = 0.0;
        return trial;
      }
      if (facing_reference_ && trial.rejoined) {
        explored.path.rejoined = true;
      } else if (!facing_reference_ && rejoin_sample <= explored.path.poses.size()) {
        explored.path.poses.resize(rejoin_sample);
        explored.path.rejoined = true;
      } else {
        snap.initial_state = std::move(terminal_state);
        snap.captured += std::chrono::duration_cast<Clock::duration>(
          std::chrono::duration<double>(p_.horizon));
        explored.endpoint = std::move(snap);
        explored.progress = ref.progress.back();
        explored.rate = (explored.progress - ref.progress.front()) / p_.horizon;
      }
      if (shooting && !incumbent_.empty() && p_.streamed_prefix.progress.empty()) {
        sm::WholeBodyNominalSample splice;
        std::string reason;
        if (!incumbent_.sample(p_.incumbent_elapsed, splice, reason)) {throw std::runtime_error(reason);}
        const sm::BaseCoordinates delta =
          sm::baseCoordinates(splice.pose, base.front()) - base.front();
        const Vector shift = splice.joints - joints.front();
        for (size_t k = 0; k < times.size(); ++k) {
          const double remaining = std::max(0.0, 1.0 - 2 * times[k] / p_.horizon);
          const double blend = remaining * remaining * (3.0 - 2.0 * remaining);
          base[k] += blend * delta; joints[k] += blend * shift;
        }
      }
      trial.segment = shooting ? knots(times, phases, base, joints) : ref;
      if (shooting && !p_.global_continuation.progress.empty()) {
        auto & rates = trial.segment.progress_rates;
        rates.resize(phases.size(), 0.0);
        for (size_t i = 1; i + 1 < phases.size(); ++i) {
          const double before = (phases[i] - phases[i - 1]) / (times[i] - times[i - 1]);
          const double after = (phases[i + 1] - phases[i]) / (times[i + 1] - times[i]);
          if (before * after > 0.0) {rates[i] = 2.0 * before * after / (before + after);}
        }
        if (!p_.streamed_prefix.progress.empty()) {blendSplice(trial.segment);}
        constrainMonotone(trial.segment);
      }
      const double missed = std::min(1.0, p_.start_progress + advance_) - ref.progress.back();
      trial.cost = sum / p_.horizon + weights_[2] *
        (terminal * terminal + terminal_cartesian + missed * missed);
      if (weights_[7]) {trial.cost += weights_[7] * continuability;}
    }
    if (validating || isCanceled()) {return trial;}
    explored.path.cost = trial.cost;
    if (!trial.diagnostics.empty()) {
      explored.first_diagnostics = trial.diagnostics.front();
      explored.last_diagnostics = trial.diagnostics.back();
      const auto & first = trial.report.trace.front();
      const auto & last = trial.report.trace.back();
      if (last.elapsed > first.elapsed) {
        explored.path.mean_progress_rate_sign =
          (last.progress > first.progress) - (last.progress < first.progress);
      }
    }
    explored.path.rho = std::numeric_limits<double>::quiet_NaN();
    if (!rho_.empty()) {
      const double target = std::clamp(ref.progress.front() + candidate.posture_offset, 0.0, 1.0);
      const auto cached = std::find(rho_progress_.begin(), rho_progress_.end(), target);
      explored.path.rho = cached == rho_progress_.end() ?
        postureRho(target, start_.initial_state, initial_basis_) :
        rho_[cached - rho_progress_.begin()];
    }
    trial.path_index = explored_.size();
    explored_.push_back(std::move(explored));
    return trial;
  }

  void blendSplice(Segment & segment) const
  {
    sm::WholeBodyNominal sampler;
    sm::WholeBodyNominalSample first;
    std::string error;
    if (!sampler.init(segment.joints, segment.base, error) ||
      !sampler.sample(0.0, first, error)) {throw std::runtime_error(error);}
    const auto joint_delta = (splice_reference_.joints - first.joints).eval();
    const auto joint_rate_delta = (splice_reference_.joint_velocities - first.joint_velocities).eval();
    const auto base_delta = (sm::baseCoordinates(splice_reference_.pose, first.base) - first.base).eval();
    const auto base_rate_delta = (splice_reference_.base_rates - first.base_rates).eval();
    const double phase_delta = splice_phase_.s - segment.progress.front();
    const double rate_delta = splice_phase_.rate - segment.progress_rates.front();
    const double duration = std::min(p_.blend_time, sampler.duration());
    for (size_t i = 0; i < segment.progress.size(); ++i) {
      if (isCanceled()) {return;}
      auto & joint = segment.joints.points[i];
      const double time = sm::baseTrajectorySeconds(joint.time_from_start);
      if (time >= duration) {break;}
      const auto [p, d, pd, dd] = sm::spliceWeights(time, duration);
      sm::WholeBodyNominalSample sample;
      if (!sampler.sample(time, sample, error)) {throw std::runtime_error(error);}
      for (Eigen::Index j = 0; j < joint_delta.size(); ++j) {
        joint.positions[j] += p * joint_delta(j) + d * joint_rate_delta(j);
        joint.velocities[j] += pd * joint_delta(j) + dd * joint_rate_delta(j);
      }
      segment.base.points[i] = sm::baseTrajectoryPoint(sample.base + p * base_delta + d * base_rate_delta,
        sample.base_rates + pd * base_delta + dd * base_rate_delta, sm::BaseCoordinates::Zero(),
        joint.time_from_start);
      segment.base.points[i].accelerations.clear();
      if (recovery_progress_policy_ != ProgressPolicy::Full) {continue;}
      segment.progress[i] += p * phase_delta + d * rate_delta;
      segment.progress_rates[i] += pd * phase_delta + dd * rate_delta;
      if (segment.progress[i] < 0.0 || segment.progress[i] > 1.0) {
        segment.progress[i] = std::clamp(segment.progress[i], 0.0, 1.0);
        segment.progress_rates[i] = 0.0;
      }
    }
  }

  void consider(const Trial & shot, const ExplorationCandidate & candidate, Trial & best)
  {
    if (!std::isfinite(shot.cost) || strategyExpired()) {return;}
    auto replay = simulate(shot.segment, candidate, shot.strategy, RolloutMode::Replay);
    replay.cost += shot.exploration_cost;
    if (isCanceled()) {return;}
    explored_.back().path.cost = replay.cost;
    if (!std::isfinite(replay.cost)) {return;}
    // Exploration energy also belongs to the reference being ranked on replay.
    if (std::isfinite(best.cost) && !(replay.cost < best.cost - p_.improvement)) {return;}
    best = std::move(replay);
  }

  const StpikSnapshot start_;
  const StpikAction::Goal goal_;
  const sm::msg::LocalPrediction & p_;
  const double budget_;
  const ProgressPolicy progress_policy_;
  ProgressPolicy recovery_progress_policy_ = ProgressPolicy::Full;
  std::array<double, 8> weights_{};
  StpikOptions options_;
  const StpikOptions validation_options_;
  bool visualize_ = false;
  StpikCheck::Canceled canceled_;
  Clock::time_point started_ = Clock::now();
  double strategy_deadline_ = std::numeric_limits<double>::infinity();
  std::unique_ptr<ProgressReference> task_reference_;
  const FramePoseReference * pose_reference_ = nullptr;
  const FacingReference * facing_reference_ = nullptr;
  const sm::ProgressNominal * global_ = nullptr;
  KinematicsBackendPtr nominal_backend_;
  std::vector<size_t> reference_tasks_;
  std::vector<bool> nominal_activation_;
  sm::WholeBodyNominal incumbent_, timed_nominal_;
  sm::WholeBodyNominalSample splice_reference_;
  sm::PathPhase splice_phase_{};
  size_t cut_ = 0, primary_ = 0;
  unsigned trials_ = 0;
  std::vector<ExploredPath> explored_;
  std::optional<size_t> selected_path_;
  std::vector<std::string> names_;
  std::vector<size_t> continuous_;
  Vector scales_;
  sm::BaseCoordinates activation_ = sm::BaseCoordinates::Ones();
  Eigen::MatrixXd initial_basis_, svd_directions_;
  size_t initial_rank_ = 0;
  std::optional<RecoverySample> decision_sample_;
  std::vector<double> rho_, rho_progress_, singular_values_;
  std::string blocking_task_, blocking_reason_;
  std::vector<uint32_t> successes_;
  double advance_ = 0;
};
}

bool project_streamed_state(WholeBodyState & state, const sm::msg::LocalPrediction & prediction,
  int64_t from_ns, double to, const std::vector<std::string> & names, std::string & error)
{
  const auto & prefix = prediction.streamed_prefix;
  if (prefix.progress.empty()) {return true;}
  sm::WholeBodyNominal sampler;
  const int64_t stamp = int64_t(prediction.streamed_stamp.sec) * 1000000000 +
    prediction.streamed_stamp.nanosec;
  const double from = (from_ns - stamp) * 1e-9;
  sm::WholeBodyNominalSample before, after;
  if (prefix.joints.joint_names != names || state.joint_positions.size() !=
    static_cast<Eigen::Index>(names.size()) || !sampler.init(prefix.joints, prefix.base, error) ||
    !std::isfinite(to) || to < 0.0 ||
    std::max(from, to) > sampler.duration() + 1e-6 ||
    !sampler.sample(from, before, error) || !sampler.sample(to, after, error))
  {
    if (error.empty()) {error = "Streamed reference no longer covers the controller snapshot";}
    return false;
  }
  // Carry the measured tracking offset forward with the reference motion.
  state.joint_positions += after.joints - before.joints;
  state.joint_velocities = after.joint_velocities;
  state.base_position += after.pose.translation() - before.pose.translation();
  auto pose = pose_math::base_pose_from_state(state);
  pose.linear() = after.pose.rotation() * before.pose.rotation().transpose() * pose.rotation();
  const auto angles = sm::baseCoordinates(pose);
  state.base_rpy = angles.tail<3>();
  return true;
}

StpikAction::Result predict_local_segment(
  const StpikSnapshot & start, const StpikAction::Goal & goal,
  const StpikOptions & options, const StpikCheck::Canceled & canceled,
  PredictionVisualization * visualization)
{
  if (visualization) {*visualization = {};}
  try {
    if (canceled && canceled()) {throw std::runtime_error("Local prediction canceled");}
    auto projected = start;
    std::string error;
    if (!goal.prediction.streamed_prefix.progress.empty() &&
      (!start.model || !project_streamed_state(projected.initial_state, goal.prediction,
        start.initial_state.ros_time_ns, goal.prediction.application_offset,
        start.model->all_joint_names(), error)))
    {throw std::runtime_error("Cannot project local prediction start: " + error);}
    if (!goal.prediction.streamed_prefix.progress.empty()) {
      projected.initial_state.ros_time_ns = rclcpp::Time(goal.prediction.streamed_stamp).nanoseconds() +
        static_cast<int64_t>(goal.prediction.application_offset * 1e9);
    }
    auto search = std::make_shared<Search>(std::move(projected), goal, options, canceled);
    auto decision = search->run();
    if (!search->hasVisualization()) {return decision;}
    if (visualization) {
      StpikAction::Result paths;
      paths.trace = decision.trace;
      paths.left_path = decision.left_path;
      paths.right_path = decision.right_path;
      *visualization = [search, paths = std::move(paths)](
          const StpikCheck::Canceled & stop) mutable {
          search->visualize(paths, stop);
          return std::move(paths);
        };
    } else {
      search->visualize(decision, canceled);
    }
    return decision;
  } catch (const std::exception & e) {
    StpikAction::Result out;
    unsetDiagnostics(out.decision_diagnostics);
    const bool stopped = canceled && canceled();
    out.outcome = stopped ? out.CANCELED : out.UNAVAILABLE;
    out.code = stopped ? "CANCELED" : "PREDICTION_UNAVAILABLE";
    out.message = e.what(); return out;
  }
}
}
