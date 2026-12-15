#include "task_priority_kinematic_control/core/nominal_trajectory.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "sura_manipulation_actions/facing_tracking.hpp"
#include "sura_manipulation_actions/facing_timing.hpp"
#include "sura_manipulation_actions/cartesian_pose_path.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"

#include <Eigen/Sparse>
#include <osqp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <set>

namespace task_priority_kinematic_control
{
namespace
{
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Triplet = Eigen::Triplet<double>;
namespace facing = sura_manipulation_actions::facing;
constexpr double kInfinity = 1e20;
constexpr double kQpTolerance = 1e-6;
constexpr double kSlackFreezeTolerance = 1e-5;
constexpr double kPreventionTolerance = 1e-7;
constexpr double kFeasibilityTolerance = 1e-3;
constexpr double kConvergenceStep = 1e-4;
using sura_manipulation_actions::NominalPreference;
using sura_manipulation_actions::preferNominal;
using sura_manipulation_actions::stage1Activation;

// ----------------------------------------------------------------------------
// Sparse OSQP helper (the dense helper does not scale to all knots at once).
bool solve_sparse_qp(
  int n, const std::vector<Triplet> & p_entries, const V & q,
  int m, const std::vector<Triplet> & a_entries, const V & lower, const V & upper, V & solution, bool require_optimum, double time_left)
{
  if (time_left <= 0.0 || !q.allFinite() || !lower.allFinite() || !upper.allFinite()) {return false;}
  Eigen::SparseMatrix<double> full(n, n);
  full.setFromTriplets(p_entries.begin(), p_entries.end());
  Eigen::SparseMatrix<double> p = full.triangularView<Eigen::Upper>();
  for (int i = 0; i < n; ++i) {p.coeffRef(i, i) += 1e-9;}
  p.makeCompressed();
  Eigen::SparseMatrix<double> a(m, n);
  a.setFromTriplets(a_entries.begin(), a_entries.end());
  a.makeCompressed();
  const auto convert = [](const Eigen::SparseMatrix<double> & s, std::vector<c_float> & x,
      std::vector<c_int> & i, std::vector<c_int> & col, csc & out) {
      x.assign(s.valuePtr(), s.valuePtr() + s.nonZeros());
      i.assign(s.innerIndexPtr(), s.innerIndexPtr() + s.nonZeros());
      col.assign(s.outerIndexPtr(), s.outerIndexPtr() + s.cols() + 1);
      out.nzmax = static_cast<c_int>(x.size());
      out.m = static_cast<c_int>(s.rows()); out.n = static_cast<c_int>(s.cols());
      out.p = col.data(); out.i = i.data(); out.x = x.data(); out.nz = -1;
    };
  std::vector<c_float> px, ax, qv(q.data(), q.data() + n), lv(lower.data(), lower.data() + m),
  uv(upper.data(), upper.data() + m);
  std::vector<c_int> pi, pp, ai, ap;
  csc pm{}, am{};
  convert(p, px, pi, pp, pm);
  convert(a, ax, ai, ap, am);
  for (auto & value : lv) {value = std::max<c_float>(value, -OSQP_INFTY);}
  for (auto & value : uv) {value = std::min<c_float>(value, OSQP_INFTY);}
  OSQPData data{};
  data.n = n; data.m = m; data.P = &pm; data.A = &am;
  data.q = qv.data(); data.l = lv.data(); data.u = uv.data();
  OSQPSettings settings;
  osqp_set_default_settings(&settings);
  settings.verbose = 0;
  settings.polish = 1;
  settings.max_iter = 8000;
  settings.eps_abs = kQpTolerance;
  settings.eps_rel = kQpTolerance;
#ifdef PROFILING
  settings.time_limit = time_left;
#endif
  OSQPWorkspace * workspace = nullptr;
  if (osqp_setup(&workspace, &data, &settings) != 0 || !workspace) {
    if (workspace) {osqp_cleanup(workspace);}
    return false;
  }
  const auto status = osqp_solve(workspace);
  const bool solved = status == 0 && workspace->info && workspace->solution && workspace->solution->x &&
    (workspace->info->status_val == OSQP_SOLVED ||
    workspace->info->status_val == OSQP_SOLVED_INACCURATE ||
    (!require_optimum && workspace->info->status_val == OSQP_MAX_ITER_REACHED));
  if (solved) {
    solution.resize(n);
    for (int i = 0; i < n; ++i) {solution(i) = workspace->solution->x[i];}
  }
  osqp_cleanup(workspace);
  if (!solved || !solution.allFinite()) {return false;}
  // In particular, a max-iteration exit can contain an infeasible iterate.
  const V actual = a * solution;
  return ((lower - actual).array() <= kQpTolerance * (1.0 + actual.cwiseAbs().array())).all() &&
         ((actual - upper).array() <= kQpTolerance * (1.0 + actual.cwiseAbs().array())).all();
}

// Quadratic cost builder: minimizes 1/2 x'Px + q'x.
struct Cost
{
  std::vector<Triplet> p;
  V q;
  explicit Cost(int n) : q(V::Zero(n)) {}
  // w * (c + sum a_i x_i)^2
  void square(const std::vector<std::pair<int, double>> & terms, double c, double w)
  {
    if (w <= 0.0) {return;}
    for (const auto & [i, ai] : terms) {
      if (ai == 0.0) {continue;}
      q(i) += 2.0 * w * c * ai;
      for (const auto & [j, aj] : terms) {if (aj != 0.0) {p.emplace_back(i, j, 2.0 * w * ai * aj);}}
    }
  }
};

struct Constraints
{
  std::vector<Triplet> a;
  std::vector<double> lower, upper;
  void row(const std::vector<std::pair<int, double>> & terms, double l, double u)
  {
    const int r = static_cast<int>(lower.size());
    for (const auto & [i, value] : terms) {if (value != 0.0) {a.emplace_back(r, i, value);}}
    lower.push_back(std::min(l, u)); upper.push_back(std::max(l, u));
  }
};

// ω = E(rpy) * d(rpy)/dt for ZYX Euler coordinates (as in the posture search).
Eigen::Matrix3d spatial(const Eigen::Vector3d & rpy)
{
  Eigen::Matrix3d out;
  const Eigen::AngleAxisd yaw(rpy.z(), Eigen::Vector3d::UnitZ());
  const Eigen::AngleAxisd pitch(rpy.y(), Eigen::Vector3d::UnitY());
  out.col(0) = yaw * pitch * Eigen::Vector3d::UnitX();
  out.col(1) = yaw * Eigen::Vector3d::UnitY();
  out.col(2) = Eigen::Vector3d::UnitZ();
  return out;
}

// Allowed new error e' = e - jΔ in [lo, hi].
struct Row
{
  Eigen::RowVectorXd j;
  double e = 0.0, lo = 0.0, hi = 0.0;
  bool physical = false;
  double residual() const {return e - std::clamp(e, lo, hi);}
};

struct Knot
{
  M tip_j;
  Vector6 tip_e = Vector6::Zero();
  std::vector<Row> hard;
  struct PreventiveRow {Eigen::RowVectorXd gradient; double excess; size_t task;};
  std::vector<PreventiveRow> preventive;
  size_t hard_count = 0, cost_count = 0, preventive_count = 0;
  struct Residual {Eigen::RowVectorXd gradient; double value, weight;};
  std::vector<Residual> costs;
};

struct Evaluation
{
  std::vector<Knot> knots;
  double cost = std::numeric_limits<double>::infinity();
  double violation = std::numeric_limits<double>::infinity();
  bool safe = true;
  double prevention = 0.0;
  bool feasible() const {return safe && violation <= kFeasibilityTolerance;}
  bool improves(const Evaluation & current) const
  {
    if (!current.feasible()) {return feasible() || violation < current.violation;}
    return feasible() && (prevention < current.prevention - kPreventionTolerance ||
      (prevention <= current.prevention + kPreventionTolerance && cost < current.cost));
  }
};

class Planner
{
public:
  Planner(const PosturePlan & posture,
    const NominalOptions & options, const StpikCheck::Canceled & canceled,
    const NominalFeedback & feedback, const WholeBodyState * cost_origin, const NominalValidation & validate,
    std::optional<double> incumbent_cost)
  : posture_(posture), start_(posture.snapshot), goal_(posture.request), simulation_(posture.simulation),
    options_(options),
    canceled_(canceled), feedback_(feedback), validate_(validate),
    cost_origin_(cost_origin ? *cost_origin : start_.initial_state), incumbent_cost_(incumbent_cost)
  {
    if (!start_.unavailable_reason.empty() || !start_.model || !start_.backend) {
      throw std::runtime_error("Nominal planning snapshot unavailable: " + start_.unavailable_reason);
    }
    const auto & model = *start_.model;
    joints_ = static_cast<int>(model.all_joint_names().size());
    n_ = 6 + joints_;
    std::string reason;
    facing_ = !goal_.facing_path.points.empty();
    double duration = 0.0;
    if (facing_) {
      if (!facing::fromMessage(goal_.facing_path, left_goal_, right_goal_, facing_path_, reason)) {
        throw std::runtime_error("Invalid facing path: " + reason);
      }
      if (!facing_timing_.init(goal_.facing_timing, reason)) {throw std::runtime_error(reason);}
      base_locked_ = true;
      for (int i = 0; i < 6; ++i) {
        if (!std::isfinite(goal_.path_tolerance[i]) || goal_.path_tolerance[i] < 0.0) {
          throw std::runtime_error("Facing path tolerances must be finite and nonnegative");
        }
        band_(i) = goal_.path_tolerance[i];
      }
      ramp_ = facing::rampFromMessage(goal_.facing_path);
      duration = facing_timing_.duration();
    } else {
      if (goal_.trajectory.header.frame_id != model.world_frame() || !path_.initTimed(goal_.trajectory, reason)) {
        throw std::runtime_error("Invalid nominal tool path: " + (reason.empty() ? "frame mismatch" : reason));
      }
      band_ = Eigen::Map<const Vector6>(goal_.path_tolerance.data());
      duration = path_.duration();
    }
    if (duration == 0.0) {duration = options.knot_dt;}
    const int count = static_cast<int>(std::clamp(std::ceil(duration / options.knot_dt), 2.0, options.max_knots));
    for (int k = 0; k <= count; ++k) {times_.push_back(duration * k / count);}
    dt_ = duration / count;
    total_ = duration;
    current_ = coords(start_.initial_state);
    base_locked_ |= simulation_.fixed_base;
  }

  NominalPlan plan()
  {
    NominalPlan best;
    best.times = times_;
    best.facing_path = goal_.facing_path;
    best.method = "stpik_rollout";
    deadline_ = std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(options_.budget));
    report("Nominal: STPIK rollout seed");
    size_t reached_knots = 0;
    const auto seed_started = std::chrono::steady_clock::now();
    best.validation = rollout(posture_.path, best.knots, reached_knots);
    validation_estimate_ = (std::chrono::steady_clock::now() - seed_started) *
      std::max(1.0, std::min(simulation_.screening_dt, simulation_.stall_window) / simulation_.dt);
    const bool seed_valid = best.validation.outcome == best.validation.SUCCESS;
    best.cost = incumbent_cost_.value_or(
      seed_valid ? best.validation.cost : std::numeric_limits<double>::infinity());
    // A failed rollout can supply a feasible prefix when there is no incumbent.
    // The SQP must validate the complete replacement before returning commands.
    if (!seed_valid && (std::isfinite(best.cost) || best.validation.outcome != best.validation.FAIL ||
      reached_knots < 2)) {
      throw std::runtime_error(best.validation.code + ": " + best.validation.message);
    }
    if (options_.budget == 0.0) {
      best.kept_reason = "Nominal optimization budget is zero";
      return best;
    }
    best.kept_reason = std::isfinite(best.cost) ? "No validated nominal improved stage-1 activation or broke the tie on cost" :
      "No nominal refinement passed STPIK";
    try {
      if (expired()) {throw std::runtime_error("Nominal optimization budget exhausted");}
      classify();
      start_space_.emplace(posture_);
      best.prevention_task_ids = prevention_ids_;
      best.incumbent_activation = best.planned_activation = stage1Activation(
        posture_.summary.level.empty() ? best.validation.task_costs : posture_.summary.task_costs,
        prevention_ids_);
      best.selection_reason = best.kept_reason;
      incumbent_cost_value_ = best.cost;
      incumbent_activation_ = best.incumbent_activation;
      refine(best, best.knots, posture_.path, true);
      if (best.joints.points.empty() && !expired() && !posture_.sampled_path.empty() &&
        (coords(posture_.sampled_path.back()) - coords(posture_.target)).lpNorm<Eigen::Infinity>() >
        simulation_.numerical_tolerance)
      {
        report("Nominal: SQP from the best sampled posture");
        std::vector<V> seed;
        const auto result = rollout(posture_.sampled_path, seed, reached_knots);
        if (result.outcome == result.SUCCESS || (result.outcome == result.FAIL && reached_knots >= 2)) {
          refine(best, seed, posture_.sampled_path, false);
        }
      }
    } catch (const std::runtime_error & error) {
      if (best.joints.points.empty()) {best.kept_reason = error.what();}
    }
    if (canceled_ && canceled_()) {throw std::runtime_error("Nominal trajectory planning canceled");}
    if (best.joints.points.empty() && expired()) {
      best.kept_reason = "Nominal optimization budget exhausted";
    }
    if (best.joints.points.empty()) {best.selection_reason = best.kept_reason;}
    return best;
  }

private:
  // --------------------------------------------------------------------------
  // Setup
  void classify()
  {
    if (start_.model->active_base_dofs() != std::vector<int>({0, 1, 2, 3, 4, 5})) {
      throw std::runtime_error("Nominal refinement requires all six base coordinates");
    }
    if (!goal_.nominal_activation.empty() && goal_.nominal_activation.size() != static_cast<size_t>(n_)) {
      throw std::runtime_error("nominal_activation needs six base rows plus every joint");
    }
    if (!StpikTaskAccess::joint_bounds(start_.tasks, lower_, upper_) || lower_.size() != joints_) {
      throw std::runtime_error("Nominal refinement requires enabled finite joint limits");
    }
    has_tilt_bounds_ = StpikTaskAccess::tilt_bounds(start_.tasks, tilt_lower_, tilt_upper_);
    velocity_ = start_.solver.velocity_limits();
    if (!simulation_.velocity_limits.empty()) {
      velocity_ = velocity_.cwiseMin(Eigen::Map<const V>(simulation_.velocity_limits.data(), n_));
    }
    velocity_ *= options_.velocity_fraction;

    auto probe = clone();
    if (facing_) {
      prepare_tasks(probe.tasks, *probe.model, goal_);
      if (auto nominal = find_robot_nominal_task(probe.tasks)) {nominal->set_enabled(true);}
    }
    const auto robot = find_robot_nominal_task(probe.tasks);
    const auto selected = std::find_if(probe.tasks.begin(), probe.tasks.end(),
      [&](const auto & task) {return task->id() == goal_.task_id;});
    if (selected == probe.tasks.end()) {throw std::runtime_error("Selected tool task is unavailable: " + goal_.task_id);}
    if (!robot || !robot->enabled()) {throw std::runtime_error("An enabled RobotNominalTask is required");}
    if (std::find(probe.tasks.begin(), probe.tasks.end(), robot) < selected) {
      throw std::runtime_error("robot_nominal must have lower priority than " + goal_.task_id);
    }
    prevention_weights_.resize(probe.tasks.size());
    const auto & excluded_prevention = simulation_.cost.prevention_exclude;
    for (size_t i = 0; i < probe.tasks.size(); ++i) {
      const auto & task = *probe.tasks[i];
      if (!task.enabled() || !StpikTaskAccess::prevention_task(task) ||
        std::find(excluded_prevention.begin(), excluded_prevention.end(), task.id()) != excluded_prevention.end())
      {continue;}
      prevention_ids_.push_back(task.id());
      prevention_weights_[i] = simulation_.cost.prevention_weight(task.id());
    }
    selected_ = static_cast<int>(selected - probe.tasks.begin());
    std::set<std::string> excluded(robot->sync_tasks().begin(), robot->sync_tasks().end());
    excluded.insert({"base_pose", "left_arm_nominal", "right_arm_nominal"});
    for (size_t i = 0; i < probe.tasks.size(); ++i) {
      const auto & task = probe.tasks[i];
      if (facing_ && (listed_facing(task->id()) || task->id() == goal_.task_id)) {
        const auto * follower = dynamic_cast<const FacingTaskCommon *>(task.get());
        if (follower && !StpikTaskAccess::facing_guard(*follower, goal_.facing_guard_tasks)) {
          followers_.push_back(i);
        }
      } else if (i < static_cast<size_t>(selected_) && !excluded.count(task->id())) {
        considered_.push_back(i);
      }
    }
  }
  bool listed_facing(const std::string & id) const
  {
    return std::find(goal_.facing_tasks.begin(), goal_.facing_tasks.end(), id) != goal_.facing_tasks.end();
  }
  void set_facing_references(StpikSnapshot & probe, double time) const
  {
    if (followers_.empty()) {return;}
    const auto reference = facing::referenceMessage(
      left_goal_, right_goal_, facing_path_, progress_at(time), 0.0);
    for (const size_t index : followers_) {
      auto & task = static_cast<FacingTaskCommon &>(*probe.tasks[index]);
      std::string reason;
      if (!task.set_facing_reference(reference, reason)) {throw std::runtime_error(reason);}
    }
  }
  StpikSnapshot clone() const
  {
    auto out = StpikTaskAccess::clone(start_);
    if (!out.unavailable_reason.empty()) {throw std::runtime_error(out.unavailable_reason);}
    return out;
  }
  bool expired() const {return (canceled_ && canceled_()) || std::chrono::steady_clock::now() >= deadline_;}
  void report(const std::string & message) const {if (feedback_) {feedback_(message);}}
  V coords(const WholeBodyState & s) const
  {
    V x(n_);
    x << s.base_position, s.base_rpy, s.joint_positions;
    return x;
  }
  M to_coordinates(M j, const V & x) const
  {
    if (j.cols() != n_) {throw std::runtime_error("Unexpected task Jacobian width");}
    j.middleCols(3, 3) = j.middleCols(3, 3) * spatial(x.segment<3>(3));
    return j;
  }
  // Geometric progress at a knot time: the timed tool path, or the facing rest-to-rest profile.
  double progress_at(double time) const
  {
    return facing_ ? facing_timing_.progress(time) : path_.timedProgress(time);
  }
  // Accepted primary task error at a knot time. Facing pointing follows the ramp.
  Vector6 band(double time) const
  {
    if (!facing_) {return band_;}
    const double s = progress_at(time);
    const double distance = facing_path_.sample(s).distance;
    Vector6 out = band_;
    for (int i = 0; i < 4; ++i) {
      out(i) = std::max(1e-4, ramp_.apply(goal_.path_tolerance[static_cast<size_t>(i)], distance, s));
    }
    return out;
  }
  // Primary task error (desired - measured) and Jacobian in coordinates. False when the facing
  // geometry is undefined.
  bool primary(const WholeBodyState & s, const V & x, double time, StpikSnapshot & probe,
    Vector6 & error, M & jacobian, Eigen::RowVectorXd & roll_gradient) const
  {
    if (!facing_) {
      const auto frame = pose_math::compute_tip_state(*probe.backend, s, goal_.tip_frame,
        probe.tasks[static_cast<size_t>(selected_)].get());
      jacobian = to_coordinates(frame.jacobian, x);
      error = tip_error(path_.sample(time), frame.pose);
      if (const auto * task = dynamic_cast<const FramePoseTask *>(probe.tasks[selected_].get())) {
        for (int i = 0; i < 6; ++i) {
          if (task->activation()(i) == 0.0) {error(i) = 0.0; jacobian.row(i).setZero();}
        }
      }
      return true;
    }
    const auto & task = static_cast<const FacingTaskCommon &>(*probe.tasks[static_cast<size_t>(selected_)]);
    FrameState left, right;
    std::string reason;
    if (!task.side_state(*probe.backend, FacingTaskCommon::Side::Left, left, reason) ||
      !task.side_state(*probe.backend, FacingTaskCommon::Side::Right, right, reason))
    {return false;}
    const auto rows = facing::evaluate(left.pose, right.pose, left.jacobian, right.jacobian,
      left_goal_, right_goal_, facing_path_.sample(progress_at(time)), task.min_distance());
    if (!rows.valid) {return false;}
    error = rows.error;
    roll_gradient = -rows.jacobian.row(4);
    jacobian = to_coordinates(rows.jacobian, x);
    lock_base(jacobian);
    return true;
  }
  // With a held base the base columns cannot contribute.
  void lock_base(M & j) const {if (base_locked_ && j.cols() == n_) {j.leftCols(6).setZero();}}
  Vector6 tip_error(const Eigen::Isometry3d & desired, const Eigen::Isometry3d & measured) const
  {
    Vector6 e;
    const Eigen::AngleAxisd rotation(desired.linear() * measured.linear().transpose());
    e << desired.translation() - measured.translation(), rotation.axis() * rotation.angle();
    return e;
  }

  // --------------------------------------------------------------------------
  // Seeds
  StpikAction::Result rollout(const std::vector<WholeBodyState> & path, std::vector<V> & seed, size_t & reached_knots)
  {
    seed.assign(times_.size(), V(n_));
    seed[0] = path.empty() ? current_ : coords(path.back());
    size_t next = 1;
    const auto stop = [&] {return options_.budget > 0.0 ? expired() : canceled_ && canceled_();};
    const auto observe = [&](const WholeBodyState & state, double time) {
        while (next < times_.size() && time + simulation_.numerical_tolerance >= times_[next]) {
          auto & knot = seed[next++];
          knot << state.base_position, state.base_rpy, state.joint_positions;
          if (base_locked_) {knot.head<6>() = current_.head<6>();}
        }
      };
    NominalPlan candidate;
    candidate.start_path = path;
    auto coarse = simulation_;
    if (options_.budget > 0.0 && !posture_.summary.level.empty()) {
      coarse.dt = std::min(coarse.screening_dt, coarse.stall_window);
    }
    const auto replay = [&](const StpikOptions & options) {
        try {
          return validate(candidate, options, stop, observe);
        } catch (const std::runtime_error & error) {
          StpikAction::Result rejected;
          rejected.outcome = rejected.FAIL;
          rejected.code = "TRANSITION_TRACKING";
          rejected.message = error.what();
          return rejected;
        }
      };
    auto result = replay(coarse);
    if (result.outcome != result.SUCCESS && coarse.dt != simulation_.dt && !stop()) {
      next = 1;
      result = replay(simulation_);
    }
    reached_knots = next;
    for (; next < times_.size(); ++next) {seed[next] = seed[reached_knots - 1];}
    return result;
  }

  StpikAction::Result validate(const NominalPlan & candidate, const StpikOptions & simulation,
    const StpikCheck::Canceled & stop, const StpikCheck::Observer & observe)
  {
    if (validate_) {return validate_(candidate, simulation, stop, observe);}
    PosturePlan trial;
    trial.snapshot = start_;
    trial.request = goal_;
    trial.options = posture_.options;
    trial.simulation = simulation;
    set_posture_path(trial, candidate.start_path);
    const auto continuation = nominal_tracking_goal(goal_, candidate);
    return recheck_posture(trial, stop, &cost_origin_, &continuation, observe);
  }

  void set_coordinates(const V & x, WholeBodyState & state) const
  {
    state.base_position = x.head<3>();
    state.base_rpy = x.segment<3>(3);
    state.joint_positions = x.tail(joints_);
    state.joint_velocities.setZero();
  }

  double knot_weight(size_t k) const
  {
    return (k == 0 || k + 1 == times_.size() ? 0.5 : 1.0) * dt_ / total_;
  }

  // Evaluation and linearization at every knot.
  void evaluate(const std::vector<V> & x, Evaluation & out)
  {
    out.knots.resize(x.size());
    out.cost = 0.0; out.violation = 0.0; out.prevention = 0.0; out.safe = true;
    auto probe = clone();
    if (facing_) {prepare_tasks(probe.tasks, *probe.model, goal_);}
    const auto violate = [&](double amount) {out.violation += std::max(0.0, amount);};
    const auto roll_id = facing_ ? StpikTaskAccess::roll_cost_id(
      StpikTaskAccess::facing_roll_task(probe.tasks, goal_.facing_tasks, goal_.facing_guard_tasks),
      goal_.task_id) : "";
    PostureCost cost(simulation_.cost, cost_origin_, probe.tasks, probe.model->active_base_dofs(), roll_id);
    std::vector<TaskComputation> computations(probe.tasks.size());
    for (size_t i = 0; i < computations.size(); ++i) {
      probe.tasks[i]->prepare_computation(computations[i]);
    }
    Eigen::RowVectorXd roll_gradient(n_), safety_gradient(n_), gradient(n_);
    Eigen::Matrix3d angular;
    Knot * active_knot = nullptr;
    const auto rewrite_gradient = [&](const auto & row) {
        gradient = row;
        gradient.segment<3>(3) = (gradient.segment<3>(3) * angular).eval();
        if (base_locked_) {gradient.head<6>().setZero();}
      };
    const PostureCost::Residual save_cost = [&](double value, double weight, const auto & row) {
        rewrite_gradient(row);
        auto & knot = *active_knot;
        if (knot.cost_count == knot.costs.size()) {knot.costs.emplace_back();}
        auto & residual = knot.costs[knot.cost_count++];
        residual.gradient = gradient;
        residual.value = value;
        residual.weight = weight;
      };
    size_t task_index = 0;
    const StpikTaskAccess::MarginVisitor save_bound = [&](double deficit, double hard, const auto & row) {
        if (!std::isfinite(hard) || !std::isfinite(deficit)) {return;}
        rewrite_gradient(row);
        auto & knot = *active_knot;
        // Margins return the derivative of the deficit. Hard rows use e' = e - j * step.
        add_hard(knot, -gradient, hard, -kInfinity, 0.0, violate, true);
        if (hard > simulation_.numerical_tolerance) {out.safe = false;}
        if (!prevention_weights_[task_index]) {return;}
        if (knot.preventive_count == knot.preventive.size()) {knot.preventive.emplace_back();}
        auto & entry = knot.preventive[knot.preventive_count++];
        entry.gradient = gradient;
        entry.excess = deficit - simulation_.cost.preventive_deficit();
        entry.task = task_index;
        const double slack = std::max(0.0, entry.excess);
        out.prevention += (dt_ / total_) * *prevention_weights_[task_index] * slack * slack;
      };

    auto state_at_knot = start_.initial_state;
    state_at_knot.joint_velocities.setZero();
    for (size_t k = 0; k < x.size(); ++k) {
      if (expired()) {
        out.safe = false;
        out.violation = std::numeric_limits<double>::infinity();
        return;
      }
      auto & knot = out.knots[k];
      knot.hard_count = knot.cost_count = knot.preventive_count = 0;
      const auto & coordinates = x[k];
      set_coordinates(coordinates, state_at_knot);
      const auto & s = state_at_knot;
      probe.backend->update(s);
      if (facing_) {set_facing_references(probe, times_[k]);}
      TaskManager::update_tasks_into(probe.tasks, computations, s, *probe.backend);
      if (!primary(s, coordinates, times_[k], probe, knot.tip_e, knot.tip_j, roll_gradient)) {
        violate(1.0);
        out.safe = false;
        knot.tip_j.setZero();
        continue;
      }
      angular = spatial(coordinates.segment<3>(3));
      active_knot = &knot;
      const double weight = knot_weight(k);
      out.cost += weight * cost.sample(s, facing_ ? knot.tip_e(4) : 0.0,
        facing_ ? &roll_gradient : nullptr, save_cost, 0.0, nullptr, true).cost;
      if (k == 0) {
        const double drift = start_space_->update(s);
        if (!std::isfinite(drift) || !start_space_->feasible(s)) {out.safe = false; violate(1.0);}
        for (const auto & task : start_space_->equalities()) {
          if (!task.active) {continue;}
          for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
            rewrite_gradient(task.jacobian.row(row));
            add_hard(knot, gradient, task.desired_velocity(row), 0.0, 0.0, violate);
          }
        }
        out.cost += cost.movement(s, [&](double value, double w, const auto & row) {
          save_cost(value, w / weight, row);
        });
      }
      const Vector6 accepted = band(times_[k]);
      for (int i = 0; i < 6; ++i) {
        if (facing_ && i == 4) {continue;}
        violate((std::abs(knot.tip_e(i)) - accepted(i)) / std::max(accepted(i), options_.equality_tolerance));
      }

      StpikAction::Result safety;
      for (task_index = 0; task_index < probe.tasks.size(); ++task_index) {
        const auto & task = *probe.tasks[task_index];
        if (!task.enabled()) {continue;}
        if (!StpikTaskAccess::safety(task, s, simulation_.numerical_tolerance, safety)) {
          out.safe = false;
          violate(1.0);
        }
        StpikTaskAccess::visit_margins(task, s, safety_gradient, true, save_bound);
      }
      if (k > 0) {
        for (const auto & index : considered_) {
          const auto & task = *probe.tasks[index];
          if (!task.enabled()) {continue;}
          PostureRegion region;
          if (StpikTaskAccess::posture_region(task, region, true)) {
            // Set-based regions already contributed both their preventive and physical margins.
            if (region.always_active) {
              region.jacobian = to_coordinates(region.jacobian, coordinates);
              lock_base(region.jacobian);
              const double norm = region.error.norm();
              if (norm > simulation_.numerical_tolerance) {
                add_hard(knot, region.error.transpose() * region.jacobian / norm,
                  norm, 0.0, options_.equality_tolerance, violate);
              }
            }
            continue;
          }
          const auto & computation = computations[index];
          if (!computation.active || computation.structural_zero_rows) {continue;}
          M j = to_coordinates(computation.jacobian, coordinates);
          lock_base(j);
          for (Eigen::Index r = 0; r < j.rows(); ++r) {
            add_hard(knot, j.row(r), computation.error(r), -options_.equality_tolerance,
              options_.equality_tolerance, violate);
          }
        }
      }
      for (int j = 0; j < joints_; ++j) {
        const double q = coordinates(6 + j);
        violate((lower_(j) - q) / options_.equality_tolerance);
        violate((q - upper_(j)) / options_.equality_tolerance);
      }
      if (has_tilt_bounds_) {
        for (int i = 0; i < 2; ++i) {
          const double angle = coordinates(3 + i);
          violate((tilt_lower_(i) - angle) / options_.equality_tolerance);
          violate((angle - tilt_upper_(i)) / options_.equality_tolerance);
        }
      }
      if (k == 0) {continue;}
      for (int c = 0; c < n_; ++c) {
        const double limit = velocity_(c) * dt_;
        violate((std::abs(coordinates(c) - x[k - 1](c)) - limit) / limit);
      }
    }
  }

  template<class JacobianRow, class Violate>
  void add_hard(Knot & knot, const JacobianRow & j, double e, double lo, double hi,
    const Violate & violate, bool physical = false) const
  {
    if (j.isZero(simulation_.numerical_tolerance)) {return;}
    if (knot.hard_count == knot.hard.size()) {knot.hard.emplace_back();}
    auto & row = knot.hard[knot.hard_count++];
    row.j = j;
    row.e = e;
    row.lo = lo;
    row.hi = hi;
    row.physical = physical;
    violate(std::max(lo - e, e - hi) / options_.equality_tolerance);
  }

  // One SQP step in the increments of all knots, including the start.
  bool step(const std::vector<V> & x, const Evaluation & e, const V & trust,
    std::vector<V> & candidate, const std::chrono::time_point<std::chrono::steady_clock,
      std::chrono::duration<double>> & sqp_deadline) const
  {
    const int knots = static_cast<int>(x.size()) - 1;
    const int coordinates = (knots + 1) * n_;
    const auto can_bind = [&](const Knot::PreventiveRow & row) {
        return row.excess + row.gradient.cwiseAbs().dot(trust) >= -kQpTolerance;
      };
    int vars = coordinates;
    // Restore path feasibility before asking the preventive objective to preserve it.
    if (e.feasible()) {
      for (const auto & knot : e.knots) {
        for (size_t r = 0; r < knot.preventive_count; ++r) {
          if (can_bind(knot.preventive[r])) {++vars;}
        }
      }
    }
    int slack = coordinates;
    Cost primary_cost(vars);
    const auto var = [&](int k, int c) {return k * n_ + c;};
    Cost cost(vars);
    Constraints rows;
    std::vector<std::pair<int, double>> terms;
    terms.reserve(n_ + 1);
    for (int k = 0; k <= knots; ++k) {
      const double w = knot_weight(k);
      const auto & knot = e.knots[static_cast<size_t>(k)];
      const V & xk = x[static_cast<size_t>(k)];
      const auto terms_of = [&](const auto & j, double factor)
        -> const std::vector<std::pair<int, double>> & {
          terms.clear();
          for (int c = 0; c < n_; ++c) {if (j(c) != 0.0) {terms.push_back({var(k, c), j(c) * factor});}}
          return terms;
        };
      // Proximity regularization and variable bounds (trust region, joints, tilt).
      for (int c = 0; c < n_; ++c) {
        terms.assign({{var(k, c), 1.0}});
        cost.square(terms, 0.0, options_.regularization);
        double lo = -trust(c), hi = trust(c);
        if (k == 0 && c < static_cast<int>(start_space_->locked_base_dofs())) {lo = hi = 0.0;}
        if (c >= 6) {lo = std::max(lo, lower_(c - 6) - xk(c)); hi = std::min(hi, upper_(c - 6) - xk(c));}
        if (has_tilt_bounds_ && (c == 3 || c == 4)) {lo = std::max(lo, tilt_lower_(c - 3) - xk(c)); hi = std::min(hi, tilt_upper_(c - 3) - xk(c));}
        if (lo > hi) {return false;}
        rows.row(terms, lo, hi);
      }
      for (size_t r = 0; r < knot.cost_count; ++r) {
        const auto & residual = knot.costs[r];
        cost.square(terms_of(residual.gradient, 1.0), residual.value, residual.weight * w);
      }
      // Tool path: never worse than now, pulled strongly into the band.
      if (knot.tip_j.size()) {
        const Vector6 accepted = band(times_[static_cast<size_t>(k)]);
        for (int i = 0; i < 6; ++i) {
          if (facing_ && i == 4) {continue;}
          const auto j = knot.tip_j.row(i);
          if (j.isZero(simulation_.numerical_tolerance)) {continue;}
          const double err = knot.tip_e(i), lo = std::min(-accepted(i), err), hi = std::max(accepted(i), err);
          rows.row(terms_of(j, 1.0), err - hi, err - lo);
          const double scale = std::max(accepted(i), options_.equality_tolerance);
          if (std::abs(err) > accepted(i)) {
            cost.square(terms_of(j, -1.0 / scale), (err - std::clamp(err, -accepted(i), accepted(i))) / scale,
              options_.constraint_weight * w);
          }
        }
      }
      for (size_t r = 0; r < knot.hard_count; ++r) {
        const auto & row = knot.hard[r];
        const double lo = row.physical ? row.lo : std::min(row.lo, row.e);
        const double hi = row.physical ? row.hi : std::max(row.hi, row.e);
        rows.row(terms_of(row.j, 1.0), row.e - hi, row.e - lo);
        const double target = row.residual();
        if (target != 0.0) {cost.square(terms_of(row.j, 1.0 / options_.equality_tolerance), -target / options_.equality_tolerance, options_.constraint_weight * w);}
      }
      if (e.feasible()) {
        for (size_t r = 0; r < knot.preventive_count; ++r) {
          const auto & bound = knot.preventive[r];
          if (!can_bind(bound)) {continue;}
          terms_of(bound.gradient, 1.0);
          terms.emplace_back(slack, -1.0);
          rows.row(terms, -kInfinity, -bound.excess);
          terms.assign({{slack++, 1.0}});
          rows.row(terms, 0.0, kInfinity);
          primary_cost.square(terms, 0.0, (dt_ / total_) * *prevention_weights_[bound.task]);
        }
      }
      if (k == 0) {continue;}
      // Velocity limits between consecutive knots.
      const V difference = xk - x[static_cast<size_t>(k - 1)];
      for (int c = 0; c < n_; ++c) {
        const double limit = velocity_(c) * dt_;
        const double lo = std::min(-limit, difference(c)), hi = std::max(limit, difference(c));
        terms.assign({{var(k, c), 1.0}, {var(k - 1, c), -1.0}});
        rows.row(terms, lo - difference(c), hi - difference(c));
      }
    }
    const auto solve = [&](const Cost & objective, V & solution, bool require_optimum) {
        return solve_sparse_qp(vars, objective.p, objective.q, static_cast<int>(rows.lower.size()), rows.a,
          Eigen::Map<const V>(rows.lower.data(), rows.lower.size()),
          Eigen::Map<const V>(rows.upper.data(), rows.upper.size()), solution, require_optimum,
          std::chrono::duration<double>(sqp_deadline - std::chrono::steady_clock::now()).count());
      };
    V solution;
    if (vars > coordinates) {
      if (!solve(primary_cost, solution, true) || expired()) {return false;}
      for (int i = coordinates; i < vars; ++i) {
        terms.assign({{i, 1.0}});
        rows.row(terms, 0.0, std::max(0.0, solution(i)) + kSlackFreezeTolerance);
      }
    }
    if (!solve(cost, solution, false)) {return false;}
    candidate = x;
    for (int k = 0; k <= knots; ++k) {
      auto & knot = candidate[static_cast<size_t>(k)];
      knot += solution.segment(var(k, 0), n_);
      if (base_locked_) {knot.head<6>() = current_.head<6>();}
    }
    const auto locked = start_space_->locked_base_dofs();
    candidate.front().head(locked) = current_.head(locked);
    return true;
  }

  void refine(NominalPlan & best, const std::vector<V> & seed,
    const std::vector<WholeBodyState> & seed_path, bool incumbent_seed)
  {
    V trust(n_);
    trust.head<3>().setConstant(options_.trust_position);
    trust.segment<3>(3).setConstant(options_.trust_angle);
    trust.tail(joints_).setConstant(options_.trust_joint);
    if (base_locked_) {trust.head<6>().setZero();}
    auto x = seed, candidate = x, trial = x;
    auto first = x, middle = x;
    Evaluation current, evaluation, first_evaluation, middle_evaluation;
    evaluate(x, current);
    if (incumbent_seed) {best.prevention_before = best.prevention_after = current.prevention;}
    const auto sqp_started = std::chrono::steady_clock::now();
    constexpr double maximum_validation_share = 0.5;
    const auto reserved = std::min(validation_estimate_,
      std::chrono::duration<double>(deadline_ - sqp_started) * maximum_validation_share);
    const auto sqp_deadline = deadline_ - reserved;
    bool changed = false;
    const auto iterations = static_cast<int>(options_.iterations);
    for (int iteration = 0; iteration < iterations && !expired() &&
      std::chrono::steady_clock::now() < sqp_deadline; ++iteration)
    {
      bool accepted = false;
      if (step(x, current, trust, candidate, sqp_deadline)) {
        for (double alpha = 1.0; !expired() && std::chrono::steady_clock::now() < sqp_deadline; alpha *= 0.5) {
          double largest = 0.0;
          for (size_t k = 0; k < x.size(); ++k) {
            trial[k] = x[k] + alpha * (candidate[k] - x[k]);
            largest = std::max(largest, (trial[k] - x[k]).lpNorm<Eigen::Infinity>());
          }
          if (largest < kConvergenceStep) {break;}
          evaluate(trial, evaluation);
          if (!evaluation.improves(current)) {continue;}
          x.swap(trial);
          std::swap(current, evaluation);
          accepted = changed = true;
          if (current.feasible() && first_evaluation.knots.empty()) {
            first = x;
            first_evaluation = current;
          } else if (current.feasible() && iteration >= iterations / 2 && middle_evaluation.knots.empty()) {
            middle = x;
            middle_evaluation = current;
          }
          break;
        }
      }
      if (!accepted) {
        trust *= 0.5;
        if (trust.maxCoeff() < options_.minimum_step) {break;}
      }
    }

    std::vector<NominalPlan> validated;
    const auto check = [&](const std::vector<V> & knots, const Evaluation & score) {
        if (!score.feasible() || expired()) {return;}
        const auto started = std::chrono::steady_clock::now();
        auto plan = finish(knots, simulation_, seed_path);
        validation_estimate_ = std::chrono::steady_clock::now() - started;
        if (!plan) {return;}
        plan->planned_activation = stage1Activation(plan->validation.task_costs, prevention_ids_);
        if (!std::isfinite(plan->planned_activation)) {return;}
        plan->prevention_after = score.prevention;
        record_relaxations(score, *plan);
        validated.push_back(std::move(*plan));
      };
    if (changed) {
      check(x, current);
      for (const auto & [knots, score] : {std::pair{&middle, &middle_evaluation}, std::pair{&first, &first_evaluation}}) {
        if (score->knots.empty() ||
          std::equal(knots->begin(), knots->end(), x.begin(), [](const auto & a, const auto & b) {return a.isApprox(b);}))
        {continue;}
        if (deadline_ - std::chrono::steady_clock::now() <= validation_estimate_) {break;}
        check(*knots, *score);
      }
    }
    // Anchor the tie band at the lowest validated activation so successive near
    // ties cannot move the band away from that minimum.
    double least_activation = std::isfinite(incumbent_cost_value_) ? incumbent_activation_ :
      std::numeric_limits<double>::infinity();
    for (const auto & plan : validated) {least_activation = std::min(least_activation, plan.planned_activation);}
    NominalPlan * winner = nullptr;
    for (auto & plan : validated) {
      if (plan.planned_activation <= least_activation + options_.activation_tie_tolerance &&
        (!winner || plan.cost < winner->cost)) {winner = &plan;}
    }
    if (!winner) {return;}
    const auto reason = preferNominal(winner->planned_activation, winner->cost, incumbent_activation_,
      incumbent_cost_value_, options_.activation_tie_tolerance);
    if (reason == NominalPreference::Keep) {return;}
    winner->prevention_task_ids = prevention_ids_;
    winner->incumbent_activation = incumbent_activation_;
    winner->prevention_before = best.prevention_before;
    winner->selection_reason = !std::isfinite(incumbent_cost_value_) ? "First validated plan" :
      reason == NominalPreference::Activation ? "Lower validated stage-1 activation" :
      "Lower validated cost within the stage-1 activation tie";
    best = std::move(*winner);

  }

  bool transition_to(const V & target, const std::vector<WholeBodyState> & seed_path,
    std::vector<WholeBodyState> & path)
  {
    auto state = start_.initial_state;
    set_coordinates(target, state);
    if ((current_ - target).lpNorm<Eigen::Infinity>() <= simulation_.numerical_tolerance) {
      return !posture_.move;
    }
    if (posture_.move && !facing_ && posture_reached(start_.initial_state, state, posture_.options)) {return false;}
    if (!(start_space_->update(state) <= posture_.options.nullspace_tolerance) ||
      !start_space_->feasible(state)) {return false;}
    path = seed_path;
    if (path.empty()) {path.push_back(start_.initial_state);}
    const V from = coords(path.back()), delta = target - from;
    if (delta.lpNorm<Eigen::Infinity>() <= simulation_.numerical_tolerance && path.size() >= 2) {
      path.back() = state;
      return true;
    }
    const double segments = std::max(1.0, std::ceil(delta.lpNorm<Eigen::Infinity>() / posture_.options.radius));
    V intermediate(n_);
    for (double i = 1.0; i < segments; ++i) {
      if (expired()) {return false;}
      intermediate = from + (i / segments) * delta;
      set_coordinates(intermediate, state);
      if (!start_space_->project(state)) {return false;}
      path.push_back(state);
    }
    set_coordinates(target, state);
    path.push_back(state);
    return true;
  }

  std::optional<NominalPlan> finish(const std::vector<V> & x, const StpikOptions & simulation,
    const std::vector<WholeBodyState> & seed_path)
  {
    if (expired()) {return std::nullopt;}
    NominalPlan plan;
    plan.times = times_;
    for (double time : times_) {plan.progress.push_back(progress_at(time));}
    plan.knots = x;
    if (!transition_to(x.front(), seed_path, plan.start_path)) {return std::nullopt;}
    plan.method = "stpik_rollout+sqp";
    std::vector<sura_manipulation_actions::BaseCoordinates> base;
    std::vector<V> joints;
    for (const auto & knot : x) {base.push_back(knot.head<6>()); joints.push_back(knot.tail(joints_));}
    std::string error;
    if (!sura_manipulation_actions::buildWholeBodyNominal(times_, base, joints, start_.model->all_joint_names(),
      start_.model->world_frame(), plan.joints, plan.base, error))
    {return std::nullopt;}
    if (facing_) {plan.facing_path = goal_.facing_path;}
    const StpikCheck::Canceled stop = [this] {return expired();};
    try {
      plan.validation = validate(plan, simulation, stop, {});
    } catch (const std::runtime_error &) {
      return std::nullopt;
    }
    if (plan.validation.outcome != plan.validation.SUCCESS || !std::isfinite(plan.validation.cost)) {return std::nullopt;}
    plan.cost = plan.validation.cost;
    return plan;
  }

  void record_relaxations(const Evaluation & evaluation, NominalPlan & plan) const
  {
    for (size_t k = 0; k < evaluation.knots.size(); ++k) {
      const auto & knot = evaluation.knots[k];
      size_t previous = start_.tasks.size();
      for (size_t r = 0; r < knot.preventive_count; ++r) {
        const auto & bound = knot.preventive[r];
        if (bound.excess > kSlackFreezeTolerance + kQpTolerance && bound.task != previous) {
          plan.relaxed_knots.emplace_back(k, start_.tasks[bound.task]->id());
          previous = bound.task;
        }
      }
    }
  }

  const PosturePlan & posture_;
  const StpikSnapshot & start_;
  const Preparation::Goal & goal_;
  const StpikOptions & simulation_;
  const NominalOptions & options_;
  StpikCheck::Canceled canceled_;
  NominalFeedback feedback_;
  const NominalValidation & validate_;
  const WholeBodyState & cost_origin_;
  std::optional<double> incumbent_cost_;
  std::optional<StartPostureSpace> start_space_;
  std::vector<std::string> prevention_ids_;
  std::vector<std::optional<double>> prevention_weights_;
  double incumbent_activation_ = 0.0, incumbent_cost_value_ = 0.0;
  std::chrono::duration<double> validation_estimate_{};
  std::chrono::steady_clock::time_point deadline_;
  sura_manipulation_actions::CartesianPosePath path_;
  bool facing_ = false;
  bool base_locked_ = false;
  facing::Path facing_path_;
  facing::Timing facing_timing_;
  facing::PureAxis left_goal_, right_goal_;
  std::vector<size_t> followers_;
  bool has_tilt_bounds_ = false;
  int joints_ = 0, n_ = 0, selected_ = -1;
  V current_;
  V lower_, upper_, velocity_;
  Eigen::Vector2d tilt_lower_, tilt_upper_;
  Vector6 band_;
  facing::ToleranceRamp ramp_;
  std::vector<double> times_;
  double dt_ = 0.0, total_ = 0.0;
  std::vector<size_t> considered_;
};
}  // namespace

bool NominalOptions::valid(std::string & reason) const
{
  if (!std::isfinite(equality_tolerance) || equality_tolerance <= 0.0) {
    reason = "Nominal equality tolerance must be finite and positive";
    return false;
  }
  for (double positive : {knot_dt, trust_position, trust_angle, trust_joint, velocity_fraction,
      minimum_step, constraint_weight, regularization}) {
    if (!std::isfinite(positive) || positive <= 0.0) {reason = "Nominal budget, knot step, trust region and velocity fraction must be positive"; return false;}
  }
  if (!std::isfinite(budget) || budget < 0.0 || velocity_fraction > 1.0 ||
    !std::isfinite(activation_tie_tolerance) || activation_tie_tolerance < 0.0 ||
    !std::isfinite(max_knots) || max_knots < 2 || max_knots >= std::numeric_limits<int>::max() ||
    !std::isfinite(iterations) || iterations < 1 || iterations > std::numeric_limits<int>::max())
  {reason = "Invalid nominal budget, velocity fraction, knot or iteration count"; return false;}
  return true;
}

StpikAction::Goal nominal_tracking_goal(const Preparation::Goal & goal, const NominalPlan & plan)
{
  if (!goal.facing_path.points.empty()) {
    StpikAction::Goal out;
    facing::copyCheckSettings(goal, out);
    out.simulate_tasks_enabled = true;
    if (!plan.joints.points.empty()) {
      out.facing_timing.clear();
      out.nominal_joints = plan.joints;
      out.nominal_base = plan.base;
      out.nominal_progress = plan.progress;
      out.nominal_activation = goal.nominal_activation;
      if (out.nominal_activation.empty()) {out.nominal_activation.assign(6 + plan.joints.joint_names.size(), true);}
      std::fill_n(out.nominal_activation.begin(), std::min<size_t>(6, out.nominal_activation.size()), false);
    }
    return out;
  }
  auto out = posture_tracking_goal(goal);
  out.nominal_joints = plan.joints;
  out.nominal_base = plan.base;
  return out;
}

NominalPlan optimize_nominal_trajectory(
  const StpikSnapshot & start, const Preparation::Goal & goal, const StpikOptions & simulation,
  const NominalOptions & options, const StpikCheck::Canceled & canceled,
  const NominalFeedback & feedback, const WholeBodyState * cost_origin, const NominalValidation & validate,
  std::optional<double> incumbent_cost)
{
  std::string reason;
  if (!options.valid(reason)) {throw std::runtime_error(reason);}
  PosturePlan posture;
  posture.snapshot = start;
  posture.request = goal;
  posture.simulation = simulation;
  posture.target = start.initial_state;
  return Planner(posture, options, canceled, feedback, cost_origin, validate, incumbent_cost).plan();
}

NominalPlan optimize_nominal_trajectory(
  const PosturePlan & posture, const NominalOptions & options, const StpikCheck::Canceled & canceled,
  const NominalFeedback & feedback)
{
  std::string reason;
  if (!options.valid(reason)) {throw std::runtime_error(reason);}
  return Planner(posture, options, canceled, feedback, nullptr, {}, posture.summary.cost).plan();
}
}  // namespace task_priority_kinematic_control
