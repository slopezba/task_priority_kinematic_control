#include "task_priority_kinematic_control/core/nominal_trajectory.hpp"
#include "task_priority_kinematic_control/kinematics/kdl_kinematics_backend.hpp"
#include "task_priority_kinematic_control/tasks/arm_manipulability_task.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/stabilize_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "sura_manipulation_actions/facing_tracking.hpp"
#include "sura_manipulation_actions/facing_timing.hpp"
#include "sura_manipulation_actions/cartesian_pose_path.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Sparse>
#include <osqp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>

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
constexpr double kQpOuterAccuracyFraction = 0.1;
constexpr double kQpInaccurateTolerance = 10.0 * kQpTolerance;  // OSQP inaccurate termination factor.
constexpr int kQpMaxIterations = 8000;
constexpr size_t kSummaryAttempts = 4;
using Clock = std::chrono::steady_clock;
using Deadline = std::chrono::time_point<Clock, std::chrono::duration<double>>;

double seconds_since(Clock::time_point start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

enum class QpStatus {Solved, Infeasible, IterationLimit, Timeout, Residual, Error};

const char * qp_status_name(QpStatus status)
{
  switch (status) {
    case QpStatus::Solved: return "solved";
    case QpStatus::Infeasible: return "primal infeasible";
    case QpStatus::IterationLimit: return "iteration limit";
    case QpStatus::Timeout: return "timeout";
    case QpStatus::Residual: return "linear residual";
    default: return "setup/solver error";
  }
}

struct QpStats
{
  size_t calls = 0, infeasible = 0, iteration_limits = 0, rejected_residuals = 0;
  double seconds = 0.0, longest = 0.0, residual = 0.0, assembly_seconds = 0.0;
  QpStatus last = QpStatus::Error;

  void record(Clock::time_point started, QpStatus status)
  {
    const double elapsed = seconds_since(started);
    ++calls;
    seconds += elapsed;
    longest = std::max(longest, elapsed);
    last = status;
    infeasible += status == QpStatus::Infeasible;
    iteration_limits += status == QpStatus::IterationLimit;
    rejected_residuals += status == QpStatus::Residual;
  }
};
constexpr double kSlackFreezeTolerance = 1e-5;
constexpr double kPreventionTolerance = 1e-7;
constexpr double kFeasibilityTolerance = 1e-3;
constexpr double kProjectionStepTolerance = 1e-4;
constexpr int kLineSearchTrials = 6;
constexpr double kPoorAgreement = 0.25;
constexpr double kGoodAgreement = 0.75;
constexpr double kMaximumTrustMultiplier = 2.0;
constexpr double kValidationReserve = 0.2;
constexpr double kGraphRefinementReserve = 0.2;
constexpr double kProjectionDamping = 1e-4;
constexpr int kGraphSamples = 16;
constexpr int kProjectionIterations = 20;
constexpr double kProjectionInterior = 0.8;
constexpr double kStepReduction = 0.5;
using sura_manipulation_actions::NominalPreference;
using sura_manipulation_actions::preferNominal;
using sura_manipulation_actions::stage1Activation;

// ----------------------------------------------------------------------------
// Sparse OSQP helper (the dense helper does not scale to all knots at once).
QpStatus solve_sparse_qp(
  int n, const std::vector<Triplet> & p_entries, const V & q,
  int m, const std::vector<Triplet> & a_entries, const V & lower, const V & upper, V & solution, bool require_optimum, Deadline limit, double relative_tolerance, double & residual)
{
  if (Clock::now() >= limit) {return QpStatus::Timeout;}
  if (!q.allFinite() || !lower.allFinite() || !upper.allFinite()) {return QpStatus::Error;}
  Eigen::SparseMatrix<double> p(n, n);
  p.setFromTriplets(p_entries.begin(), p_entries.end());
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
  settings.max_iter = kQpMaxIterations;
  settings.eps_abs = kQpTolerance;
  settings.eps_rel = relative_tolerance;
  if (Clock::now() >= limit) {return QpStatus::Timeout;}
#ifdef PROFILING
  settings.time_limit = std::chrono::duration<double>(limit - Clock::now()).count();
#endif
  OSQPWorkspace * workspace = nullptr;
  if (osqp_setup(&workspace, &data, &settings) != 0 || !workspace) {
    if (workspace) {osqp_cleanup(workspace);}
    return QpStatus::Error;
  }
  const auto status = osqp_solve(workspace);
  const auto code = workspace->info->status_val;
  const bool solved = status == 0 && workspace->info && workspace->solution && workspace->solution->x &&
    (workspace->info->status_val == OSQP_SOLVED ||
    workspace->info->status_val == OSQP_SOLVED_INACCURATE ||
    (!require_optimum && workspace->info->status_val == OSQP_MAX_ITER_REACHED));
  if (solved) {
    solution.resize(n);
    for (int i = 0; i < n; ++i) {solution(i) = workspace->solution->x[i];}
  }
  osqp_cleanup(workspace);
  if (!solved || !solution.allFinite()) {
    if (code == OSQP_PRIMAL_INFEASIBLE || code == OSQP_PRIMAL_INFEASIBLE_INACCURATE) {
      return QpStatus::Infeasible;
    }
#ifdef PROFILING
    if (code == OSQP_TIME_LIMIT_REACHED) {return QpStatus::Timeout;}
#endif
    if (Clock::now() >= limit) {return QpStatus::Timeout;}
    if (code == OSQP_MAX_ITER_REACHED) {return QpStatus::IterationLimit;}
    return QpStatus::Error;
  }
  // The nonlinear checks below still gate admission of an inexact linear step.
  const V actual = a * solution;
  residual = std::max((lower - actual).maxCoeff(), (actual - upper).maxCoeff());
  if (residual <= std::max(kQpInaccurateTolerance, relative_tolerance)) {return QpStatus::Solved;}
  return code == OSQP_MAX_ITER_REACHED ? QpStatus::IterationLimit : QpStatus::Residual;
}

// Quadratic cost builder: minimizes 1/2 x'Px + q'x.
struct Cost
{
  std::vector<Triplet> p;
  V q;
  void reset(int n) {p.clear(); q.setZero(n);}
  // w * (c + sum a_i x_i)^2
  void square(const std::vector<std::pair<int, double>> & terms, double c, double w)
  {
    if (w <= 0.0) {return;}
    for (const auto & [i, ai] : terms) {
      if (ai == 0.0) {continue;}
      q(i) += 2.0 * w * c * ai;
      for (const auto & [j, aj] : terms) {
        if (j >= i && aj != 0.0) {p.emplace_back(i, j, 2.0 * w * ai * aj);}
      }
    }
  }
};

struct Constraints
{
  std::vector<Triplet> a;
  std::vector<double> lower, upper;
  void clear() {a.clear(); lower.clear(); upper.clear();}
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
  double e = 0.0, lo = 0.0, hi = 0.0, scale = 1.0;
  double residual() const {return e - std::clamp(e, lo, hi);}
};

struct Knot
{
  std::vector<Row> hard;
  struct PreventiveRow {Eigen::RowVectorXd gradient; double excess; size_t task;};
  std::vector<PreventiveRow> preventive;
  size_t hard_count = 0, cost_count = 0, preventive_count = 0;
  struct Residual {Eigen::RowVectorXd gradient; double value, weight;};
  std::vector<Residual> costs;
};

struct Violation
{
  double amount = 0.0;  // In the row's units, or activation-width units for preventive margins.
  size_t knot = 0;
  std::string_view task, row;
  Eigen::Index axis = -1;
};

struct Score
{
  double cost = 0.0, violation = 0.0, merit = 0.0, prevention = 0.0, activation = 0.0;
  // Availability and hardware feasibility are separate from recoverable residuals.
  bool safe = true, physical = true, complete = true;
  Violation worst;
  std::string unsafe_cause;

  bool feasible() const {return complete && safe && physical && violation <= kFeasibilityTolerance;}

  void measure(double amount, double scale, Violation source)
  {
    const double normalized = amount / scale;
    merit += normalized * normalized;
    if (normalized > violation) {
      violation = normalized;
      source.amount = amount;
      worst = source;
    }
  }

  void unavailable(std::string cause)
  {
    safe = false;
    unsafe_cause = std::move(cause);
  }

  void accumulate(const Score & knot)
  {
    cost += knot.cost;
    prevention += knot.prevention;
    activation += knot.activation;
    merit += knot.merit;
    if (knot.violation > violation) {
      violation = knot.violation;
      worst = knot.worst;
    }
    if (safe && !knot.safe) {unavailable(knot.unsafe_cause);}
    physical &= knot.physical;
  }
};

struct Evaluation : Score
{
  std::vector<Knot> knots;
};

enum class Stage {Feasibility, Prevention, Secondary};

const char * stage_name(Stage stage)
{
  switch (stage) {
    case Stage::Feasibility: return "feasibility";
    case Stage::Prevention: return "prevention";
    default: return "secondary";
  }
}

enum class AttemptEnd {Converged, Stalled, IterationLimit, Timeout, Unavailable, SolverFailure};

const char * attempt_end_name(AttemptEnd end)
{
  switch (end) {
    case AttemptEnd::Converged: return "converged";
    case AttemptEnd::Stalled: return "stalled";
    case AttemptEnd::IterationLimit: return "iteration limit";
    case AttemptEnd::Timeout: return "timeout";
    case AttemptEnd::Unavailable: return "unavailable";
    default: return "QP failure";
  }
}

struct Attempt
{
  AttemptEnd end = AttemptEnd::IterationLimit;
  int iterations = 0;
  Stage stage = Stage::Feasibility;
  std::array<unsigned, 3> stage_iterations{};
  double evaluation_seconds = 0.0, line_search_seconds = 0.0;
  double initial_violation = 0.0, locked_start_correction = 0.0;
  Score final;
  QpStats qp;
  std::string finish_failure;

  std::string describe(std::string_view seed, size_t step, bool full) const
  {
    std::ostringstream out;
    out << std::setprecision(4) << seed << " step" << step << " viol " << final.violation;
    if (final.worst.amount > 0.0) {
      out << " at knot " << final.worst.knot << " " << final.worst.row << "(" << final.worst.task;
      if (final.worst.axis >= 0) {out << "/" << final.worst.axis;}
      out << ") raw " << final.worst.amount;
    }
    out << " " << attempt_end_name(end) << " " << stage_name(stage);
    out << " (" << stage_iterations[0] << "/" << stage_iterations[1] << "/" << stage_iterations[2] << ")";
    if (!finish_failure.empty()) {out << ", finish " << finish_failure;}
    if (full) {
      out << ", iterations " << iterations << ", initial viol " << initial_violation
          << ", safe " << std::boolalpha << final.safe << ", physical " << final.physical
          << ", evaluated " << final.complete;
      if (!final.unsafe_cause.empty()) {out << " (" << final.unsafe_cause << ")";}
      out << ", locked start correction " << locked_start_correction
          << ", evaluation s " << evaluation_seconds << ", line search s " << line_search_seconds
          << ", merit prevention " << final.prevention << ", secondary " << final.cost
          << ", QP calls " << qp.calls << ", wall s " << qp.seconds
          << ", assembly s " << qp.assembly_seconds << ", longest s " << qp.longest << ", primal infeasible " << qp.infeasible
          << ", iteration limits " << qp.iteration_limits << ", rejected residuals " << qp.rejected_residuals;
      if (qp.calls) {out << ", last QP " << qp_status_name(qp.last) << ", residual " << qp.residual;}
    } else if (!final.safe) {
      out << " (" << final.unsafe_cause << ")";
    }
    return out.str();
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
    joint_names_ = model.all_joint_names();
    joints_ = static_cast<int>(joint_names_.size());
    n_ = 6 + joints_;
    std::string reason;
    facing_ = !goal_.facing_path.points.empty();
    double duration = 0.0;
    if (facing_) {
      if (!facing::fromMessage(goal_.facing_path, left_goal_, right_goal_, facing_path_, reason)) {
        throw std::runtime_error("Invalid facing path: " + reason);
      }
      if (!facing_timing_.init(goal_.facing_timing, reason)) {throw std::runtime_error(reason);}
      ramp_ = facing::rampFromMessage(goal_.facing_path);
      duration = facing_timing_.duration();
    } else {
      if (goal_.trajectory.header.frame_id != model.world_frame() || !path_.initTimed(goal_.trajectory, reason)) {
        throw std::runtime_error("Invalid nominal tool path: " + (reason.empty() ? "frame mismatch" : reason));
      }
      duration = path_.duration();
    }
    if (!facing_) {
      const auto & q = goal_.tolerance_orientation;
      const Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
      if (!rotation.coeffs().allFinite() || std::abs(rotation.norm() - 1.0) > simulation_.numerical_tolerance) {
        throw std::runtime_error("Invalid Cartesian tolerance orientation");
      }
      tolerance_axes_ = rotation.normalized().toRotationMatrix();
    }
    band_ = Eigen::Map<const Vector6>(goal_.path_tolerance.data());
    if (!band_.allFinite() || (band_.array() < 0.0).any()) {
      throw std::runtime_error("Path tolerances must be finite and nonnegative");
    }
    if (duration == 0.0) {duration = options.knot_dt;}
    const int count = static_cast<int>(std::clamp(std::ceil(duration / options.knot_dt), 2.0, options.max_knots));
    for (int k = 0; k <= count; ++k) {times_.push_back(duration * k / count);}
    // Preserve the exact endpoint for the geometric progress knots.
    times_.back() = duration;
    if (!facing_) {
      cartesian_samples_.reserve(times_.size());
      for (const double time : times_) {cartesian_samples_.push_back(path_.sample(time));}
    }
    dt_ = duration / count;
    total_ = duration;
    current_ = coords(start_.initial_state);
    fixed_base_ = simulation_.fixed_base;
  }

  NominalPlan plan()
  {
    const auto started = Clock::now();
    deadline_ = started + std::chrono::duration<double>(options_.budget);
    NominalPlan result;
    result.times = times_;
    result.facing_path = goal_.facing_path;
    result.method = "stpik_rollout";
    result.validation.outcome = result.validation.FAIL;
    if (posture_.validation) {result.validation = *posture_.validation;}
    result.cost = incumbent_cost_.value_or(std::numeric_limits<double>::infinity());

    const StpikTrace * trace = &posture_.trace;
    StpikTrace replay;
    // Standalone callers can supply a snapshot without an existing validated rollout.
    if (!posture_.validation && posture_.summary.level.empty() && !goal_.baseline_failed) {
      NominalPlan baseline;
      baseline.start_path = posture_.path;
      const auto stop = [&] {return options_.budget > 0.0 ? expired() : canceled_ && canceled_();};
      result.validation = validate(baseline, simulation_, stop,
        [&](const WholeBodyState & state, double time) {replay.append(state, time);});
      trace = &replay;
    }
    const bool validated = result.validation.outcome == result.validation.SUCCESS;
    if (validated && !incumbent_cost_ && std::isfinite(result.validation.cost)) {
      result.cost = result.validation.cost;
    }
    if (!trace->times.empty()) {result.knots = sample_trace(*trace, posture_.target);}
    result.seed_seconds = seconds_since(started);
    result.kept_reason = "Nominal optimization budget is zero";
    try {
      if (options_.budget > 0.0 && !expired()) {search(result, validated);}
    } catch (const std::runtime_error & error) {
      result.kept_reason = error.what();
    }
    if (canceled_ && canceled_()) {throw std::runtime_error("Nominal trajectory planning canceled");}
    if (result.joints.points.empty()) {
      if (expired() && options_.budget > 0.0) {result.kept_reason = "Nominal optimization budget exhausted";}
      append_attempts(result.kept_reason);
      result.selection_reason = result.kept_reason;
    } else {
      append_attempts(result.selection_reason);
    }
    return result;
  }

private:
  struct Seed
  {
    std::vector<V> knots;
    const std::vector<WholeBodyState> * path;
    const char * name;
  };
  struct Candidate
  {
    NominalPlan plan;
    double prevention, secondary;
  };

  void record_attempt(std::string short_report, const std::string & full_report)
  {
    ++attempt_count_;
    if (attempt_summaries_.size() == kSummaryAttempts) {attempt_summaries_.erase(attempt_summaries_.begin());}
    attempt_summaries_.push_back(std::move(short_report));
    report(full_report);
  }

  void append_attempts(std::string & reason) const
  {
    if (attempt_summaries_.empty()) {return;}
    reason += " | ";
    if (attempt_count_ > attempt_summaries_.size()) {
      reason += std::to_string(attempt_count_ - attempt_summaries_.size()) + " earlier attempts; ";
    }
    for (size_t i = 0; i < attempt_summaries_.size(); ++i) {
      if (i > 0) {reason += "; ";}
      reason += attempt_summaries_[i];
    }
  }

  void search(NominalPlan & result, bool validated)
  {
    auto probe = clone();
    if (facing_) {
      prepare_tasks(probe.tasks, *probe.model, goal_);
      if (auto nominal = find_robot_nominal_task(probe.tasks)) {nominal->set_enabled(true);}
    }
    classify(probe);
    result.prevention_task_ids = prevention_ids_;
    result.incumbent_activation = result.planned_activation = stage1Activation(
      posture_.summary.level.empty() ? result.validation.task_costs : posture_.summary.task_costs,
      prevention_ids_);
    if (facing_ && validated && result.incumbent_activation <= kPreventionTolerance) {
      result.kept_reason = "incumbent already at zero activation";
      return;
    }
    start_space_.emplace(posture_);
    initialize_workspace(std::move(probe));
    const auto seed_started = Clock::now();
    std::vector<Seed> seeds;
    if (!result.knots.empty() && validated) {
      seeds.push_back({result.knots, &posture_.path, "incumbent"});
    }
    for (const auto & sample : posture_.sampled_seeds) {
      if (sample.trace.times.empty()) {continue;}
      seeds.push_back({sample_trace(sample.trace, sample.path.back()), &sample.path, "ip_sample"});
    }
    // A standalone failed baseline can still provide graph references.
    const auto & reference = result.knots;
    const auto bands = relaxations(options_.path_band_fraction, options_.band_ladder);
    const auto holds = relaxations(options_.hold_band, options_.hold_band_ladder);
    result.seed_seconds += seconds_since(seed_started);
    const auto search_started = Clock::now();
    const auto search_end = deadline_ - (deadline_ - search_started) * kValidationReserve;
    const size_t steps = bands.size() + holds.size() - 1;
    std::vector<Candidate> candidates;
    bool finish_failed = false, budget_limited = false;
    for (size_t step = 0; step < steps && Clock::now() < search_end && candidates.empty(); ++step) {
      path_fraction_ = bands[std::min(step, bands.size() - 1)];
      hold_band_ = holds[step < bands.size() ? 0 : step - bands.size() + 1];
      if (step == 0 && !result.knots.empty() && validated) {
        evaluate(result.knots, scores_[0], search_end);
        result.prevention_before = result.prevention_after = scores_[0].prevention;
      }
      bool stalled = true;
      const auto try_seed = [&](const Seed & seed, Deadline limit) {
          Attempt attempt;
          const auto started = Clock::now();
          auto candidate = refine(seed, limit, attempt);
          result.sqp_seconds += seconds_since(started);
          record_attempt(attempt.describe(seed.name, step, false), attempt.describe(seed.name, step, true));
          finish_failed |= !attempt.finish_failure.empty();
          budget_limited |= attempt.end == AttemptEnd::Timeout || attempt.end == AttemptEnd::IterationLimit;
          if (!candidate) {
            stalled &= attempt.end == AttemptEnd::Stalled && attempt.finish_failure.empty();
            return false;
          }
          auto & plan = candidate->plan;
          plan.seed = seed.name;
          plan.relaxation_step = static_cast<int>(step);
          plan.path_band_fraction = path_fraction_;
          plan.hold_band = hold_band_;
          const bool zero = plan.planned_activation <= options_.activation_tie_tolerance;
          candidates.push_back(std::move(*candidate));
          return zero;
        };
      // Share the remaining search time across the current band's seeds only.
      // Widening requires an exhausted feasibility search at the current band.
      const size_t attempts = seeds.size() + (options_.global_fallback ? 1 : 0);
      bool zero = false;
      for (size_t i = 0; i < seeds.size() && !zero && !expired(); ++i) {
        const auto now = Clock::now();
        const auto limit = now + (search_end - now) / (attempts - i);
        zero = try_seed(seeds[i], limit);
      }
      if (!zero && options_.global_fallback && Clock::now() < search_end && !expired()) {
        const auto started = Clock::now();
        const auto graph_end = started + (search_end - started) * (1.0 - kGraphRefinementReserve);
        Attempt graph;
        auto seed = layered(reference, graph_end, graph);
        result.seed_seconds += seconds_since(started);
        if (!seed.knots.empty()) {
          try_seed(seed, search_end);
        } else {
          record_attempt(graph.describe("layered_dp graph", step, false),
            graph.describe("layered_dp graph", step, true));
          stalled &= graph.end == AttemptEnd::Stalled;
          budget_limited |= graph.end == AttemptEnd::Timeout;
        }
      }
      if (!stalled || attempts == 0) {break;}
    }

    result.kept_reason = finish_failed ? "Feasible transcription could not build a nominal or transition" :
      budget_limited ? "No feasible direct transcription candidate within search limits" :
      "No feasible direct transcription candidate";
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) {
      return std::tie(a.prevention, a.secondary) < std::tie(b.prevention, b.secondary);
    });
    for (auto & candidate : candidates) {
      auto & plan = candidate.plan;
      result.seed = plan.seed;
      result.relaxation_step = plan.relaxation_step;
      result.path_band_fraction = plan.path_band_fraction;
      result.hold_band = plan.hold_band;
      result.prevention_after = candidate.prevention;
      result.kept_reason = "No direct transcription candidate passed STPIK";
      if (expired()) {break;}
      const auto started = Clock::now();
      report("Validating direct transcription candidate in STPIK");
      try {
        plan.validation = validate(plan, simulation_, [this] {return expired();}, {});
      } catch (const std::runtime_error &) {
        result.validation_seconds += seconds_since(started);
        continue;
      }
      result.validation_seconds += seconds_since(started);
      if (plan.validation.outcome != plan.validation.SUCCESS || !std::isfinite(plan.validation.cost)) {continue;}
      plan.cost = plan.validation.cost;
      result.planned_activation = stage1Activation(plan.validation.task_costs, prevention_ids_);
      const auto preference = preferNominal(result.planned_activation, plan.cost,
        result.incumbent_activation, result.cost, options_.activation_tie_tolerance);
      if (preference == NominalPreference::Keep) {
        result.kept_reason = "No validated nominal improved stage-1 activation or broke the tie on cost";
        return;
      }
      plan.planned_activation = result.planned_activation;
      plan.incumbent_activation = result.incumbent_activation;
      plan.prevention_task_ids = prevention_ids_;
      plan.prevention_before = result.prevention_before;
      plan.prevention_after = candidate.prevention;
      plan.seed_seconds = result.seed_seconds;
      plan.sqp_seconds = result.sqp_seconds;
      plan.validation_seconds = result.validation_seconds;
      plan.selection_reason = !std::isfinite(result.cost) ? "First validated plan" :
        preference == NominalPreference::Activation ? "Lower validated stage-1 activation" :
        "Lower validated cost within the stage-1 activation tie";
      result = std::move(plan);
      return;
    }
  }

  static std::vector<double> relaxations(double initial, const std::vector<double> & ladder)
  {
    std::vector<double> values{initial};
    for (double value : ladder) {if (value > values.back()) {values.push_back(value);}}
    return values;
  }

  std::vector<V> sample_trace(const StpikTrace & trace, const WholeBodyState & target) const
  {
    std::vector<V> knots;
    knots.reserve(times_.size());
    knots.push_back(coords(target));
    Eigen::Vector2d angular_offset;
    const double turn = 2.0 * std::acos(-1.0);
    for (int i = 0; i < 2; ++i) {
      const int axis = 3 + 2 * i;
      const double difference = trace.coordinates.front()(axis) - knots.front()(axis);
      angular_offset(i) = std::remainder(difference, turn) - difference;
    }
    for (size_t k = 1; k < times_.size(); ++k) {
      const auto next = std::upper_bound(trace.times.begin(), trace.times.end(), times_[k]);
      const auto i = static_cast<size_t>(next - trace.times.begin());
      if (i == 0) {knots.push_back(trace.coordinates.front());}
      else if (i == trace.times.size()) {knots.push_back(trace.coordinates.back());}
      else {
        const double alpha = (times_[k] - trace.times[i - 1]) / (trace.times[i] - trace.times[i - 1]);
        knots.push_back((1.0 - alpha) * trace.coordinates[i - 1] + alpha * trace.coordinates[i]);
      }
      knots.back()(3) += angular_offset.x();
      knots.back()(5) += angular_offset.y();
      if (fixed_base_) {knots.back().head<6>() = current_.head<6>();}
    }
    return knots;
  }

  // --------------------------------------------------------------------------
  // Setup
  void classify(const StpikSnapshot & probe)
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
    if (velocity_.size() != n_ ||
      (!simulation_.velocity_limits.empty() && simulation_.velocity_limits.size() != static_cast<size_t>(n_)))
    {throw std::runtime_error("Direct transcription requires a velocity limit for each coordinate");}
    if (!simulation_.velocity_limits.empty()) {
      velocity_ = velocity_.cwiseMin(Eigen::Map<const V>(simulation_.velocity_limits.data(), n_));
    }
    if (!velocity_.allFinite() || (velocity_.array() <= 0.0).any()) {
      throw std::runtime_error("Direct transcription requires finite positive velocity limits");
    }
    velocity_ *= options_.velocity_fraction;

    const auto robot = find_robot_nominal_task(probe.tasks);
    const auto selected = std::find_if(probe.tasks.begin(), probe.tasks.end(),
      [&](const auto & task) {return task->id() == goal_.task_id;});
    if (selected == probe.tasks.end() || !(*selected)->enabled()) {
      throw std::runtime_error("Selected tool task is unavailable: " + goal_.task_id);
    }
    if (const auto * task = dynamic_cast<const FramePoseTask *>(selected->get())) {
      cartesian_activation_ = task->activation();
    }
    if (!robot || !robot->enabled()) {throw std::runtime_error("An enabled RobotNominalTask is required");}
    if (std::find(probe.tasks.begin(), probe.tasks.end(), robot) < selected) {
      throw std::runtime_error("robot_nominal must have lower priority than " + goal_.task_id);
    }
    prevention_weights_.resize(probe.tasks.size());
    soft_weights_.resize(probe.tasks.size());
    const auto & excluded_prevention = simulation_.cost.prevention_exclude;
    for (size_t i = 0; i < probe.tasks.size(); ++i) {
      const auto & task = *probe.tasks[i];
      if (!task.enabled() || !StpikTaskAccess::prevention_task(task) ||
        std::find(excluded_prevention.begin(), excluded_prevention.end(), task.id()) != excluded_prevention.end())
      {continue;}
      prevention_ids_.push_back(task.id());
      prevention_weights_[i] = simulation_.cost.prevention_weight(task.id());
    }
    if (facing_) {
      if (!dynamic_cast<const FacingTaskCommon *>(selected->get())) {
        throw std::runtime_error("Selected task does not implement a facing reference");
      }
      const auto * roll = StpikTaskAccess::facing_roll_task(probe.tasks, goal_.facing_tasks, goal_.facing_guard_tasks);
      hard_facing_roll_ = roll && roll->mode() == FacingMode::Equality;
    }
    selected_ = static_cast<int>(selected - probe.tasks.begin());
    std::set<std::string> excluded(robot->sync_tasks().begin(), robot->sync_tasks().end());
    excluded.insert({"base_pose", "left_arm_nominal", "right_arm_nominal"});
    for (size_t i = 0; i < probe.tasks.size(); ++i) {
      const auto & task = probe.tasks[i];
      if (!task->enabled() || task == robot || excluded.count(task->id())) {continue;}
      if (facing_ && (listed_facing(task->id()) || task->id() == goal_.task_id)) {
        const auto * follower = dynamic_cast<const FacingTaskCommon *>(task.get());
        if (follower && !StpikTaskAccess::facing_guard(*follower, goal_.facing_guard_tasks)) {
          followers_.push_back(i);
        }
      } else if (i != static_cast<size_t>(selected_)) {
        considered_.push_back(i);
        soft_weights_[i] = options_.soft_task_weight * simulation_.cost.weights(task->id()).margin;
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
    if (!facing_) {return path_fraction_ * band_;}
    const double s = progress_at(time);
    const double distance = facing_path_.sample(s).distance;
    Vector6 out = band_;
    for (int i = 0; i < 4; ++i) {
      out(i) = ramp_.apply(band_(i), distance, s);
    }
    return path_fraction_ * out;
  }
  // Primary task error (desired - measured) and Jacobian in coordinates. False when the facing
  // geometry is undefined.
  bool primary(const WholeBodyState & s, const V & x, size_t knot, StpikSnapshot & probe,
    Vector6 & error, M & jacobian, Eigen::RowVectorXd & roll_gradient, bool linearize) const
  {
    if (!facing_) {
      const auto frame = pose_math::compute_tip_state(*probe.backend, s, goal_.tip_frame,
        probe.tasks[static_cast<size_t>(selected_)].get());
      error = sura_manipulation_actions::cartesianTrackingError(
        cartesian_samples_[knot], frame.pose, tolerance_axes_, cartesian_activation_);
      if (!linearize) {return true;}
      jacobian = to_coordinates(frame.jacobian, x);
      jacobian.array().colwise() *= cartesian_activation_.array();
      jacobian.topRows<3>() = (tolerance_axes_.transpose() * jacobian.topRows<3>()).eval();
      jacobian.bottomRows<3>() = (tolerance_axes_.transpose() * jacobian.bottomRows<3>()).eval();
      lock_base(jacobian);
      return true;
    }
    const auto & task = static_cast<const FacingTaskCommon &>(*probe.tasks[static_cast<size_t>(selected_)]);
    FrameState left, right;
    std::string reason;
    if (!task.side_state(*probe.backend, FacingTaskCommon::Side::Left, left, reason) ||
      !task.side_state(*probe.backend, FacingTaskCommon::Side::Right, right, reason))
    {return false;}
    const auto target = facing_path_.sample(progress_at(times_[knot]));
    const auto rows = linearize ?
      facing::evaluate(left.pose, right.pose, left.jacobian, right.jacobian,
        left_goal_, right_goal_, target, task.min_distance()) :
      facing::evaluate(left.pose, right.pose, {}, {}, left_goal_, right_goal_, target, task.min_distance());
    if (!rows.valid) {return false;}
    error = rows.error;
    if (!linearize) {return true;}
    roll_gradient = -rows.jacobian.row(4);
    jacobian = to_coordinates(rows.jacobian, x);
    lock_base(jacobian);
    return true;
  }
  // With a held base the base columns cannot contribute.
  void lock_base(M & j) const
  {
    for (int axis = 0; axis < 6; ++axis) {
      if (locked_axis(axis)) {j.col(axis).setZero();}
    }
  }

  bool locked_axis(int axis) const
  {
    return fixed_base_ || (facing_ && (!passive_tilt_ || (axis != 3 && axis != 4)));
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

  void initialize_workspace(StpikSnapshot probe)
  {
    probe_ = std::move(probe);
    state_ = start_.initial_state;
    computations_.resize(probe_.tasks.size());
    regions_.resize(probe_.tasks.size());
    task_samples_.resize(probe_.tasks.size());
    for (size_t i = 0; i < computations_.size(); ++i) {
      const auto & task = *probe_.tasks[i];
      task.prepare_computation(computations_[i]);
      task_ids_.push_back(task.id());
      if (!task.enabled()) {continue;}
      if (joint_limit_id_.empty() && dynamic_cast<const JointLimitsTask *>(&task)) {
        joint_limit_id_ = task_ids_.back();
      }
      if (tilt_limit_id_.empty() && dynamic_cast<const StabilizeLimitsTask *>(&task)) {
        tilt_limit_id_ = task_ids_.back();
      }
    }
    const auto roll_id = facing_ ? StpikTaskAccess::roll_cost_id(
      StpikTaskAccess::facing_roll_task(probe_.tasks, goal_.facing_tasks, goal_.facing_guard_tasks),
      goal_.task_id) : "";
    auto secondary = simulation_.cost;
    secondary.movement = 0.0;
    secondary_cost_.emplace(secondary, cost_origin_, probe_.tasks, probe_.model->active_base_dofs(), roll_id);
    start_cost_.emplace(simulation_.cost, cost_origin_, probe_.tasks, probe_.model->active_base_dofs(), roll_id);
    trust_.resize(n_);
    trust_.head<3>().setConstant(options_.trust_position);
    trust_.segment<3>(3).setConstant(options_.trust_angle);
    trust_.tail(joints_).setConstant(options_.trust_joint);
    scale_ = trust_;
    passive_tilt_ = std::any_of(probe_.tasks.begin(), probe_.tasks.end(),
      [](const auto & task) {return StpikTaskAccess::levels_base(*task);});
    for (int axis = 0; axis < 6; ++axis) {if (locked_axis(axis)) {trust_(axis) = 0.0;}}
    initialize_equality_bands();
    planning_backend_ = dynamic_cast<KDLKinematicsBackend *>(probe_.backend.get());
    if (planning_backend_) {
      const bool jacobian_values = std::any_of(probe_.tasks.begin(), probe_.tasks.end(), [](const auto & task) {
        return task->enabled() && dynamic_cast<const ArmManipulabilityTask *>(task.get());
      });
      planning_backend_->prepare_planning_knots(times_.size(), jacobian_values);
    }
    gradient_.resize(n_);
    safety_gradient_.resize(n_);
    roll_gradient_.resize(n_);
    tip_j_.resize(6, n_);
    qp_terms_.reserve(n_ + 1);
  }

  struct EqualityBand
  {
    const NominalOptions::EqualityBand * configured = nullptr;
    V initial, gain;
  };

  void initialize_equality_bands()
  {
    probe_.backend->update(state_);
    set_facing_references(probe_, times_.front());
    TaskManager::update_tasks_into(probe_.tasks, computations_, state_, *probe_.backend);
    equality_bands_.resize(probe_.tasks.size());
    for (size_t i = 0; i < probe_.tasks.size(); ++i) {
      auto & band = equality_bands_[i];
      const auto & computation = computations_[i];
      band.initial = computation.error.cwiseAbs();
      band.gain = StpikTaskAccess::equality_gains(*probe_.tasks[i]);
      const auto configured = options_.equality_bands.find(task_ids_[i]);
      if (configured == options_.equality_bands.end()) {continue;}
      band.configured = &configured->second;
      const auto * rows = std::get_if<std::vector<double>>(band.configured);
      const auto count = band.gain.size() > 0 ? band.gain.size() : computation.error.size();
      if (rows && count > 0 && rows->size() != static_cast<size_t>(count)) {
        throw std::runtime_error("Wrong equality band row count for " + task_ids_[i]);
      }
    }
  }

  double equality_band(size_t task, Eigen::Index row) const
  {
    const auto * configured = equality_bands_[task].configured;
    if (!configured) {return options_.equality_tolerance;}
    if (const auto * scalar = std::get_if<double>(configured)) {return *scalar;}
    const auto & rows = std::get<std::vector<double>>(*configured);
    if (static_cast<size_t>(row) >= rows.size()) {
      throw std::runtime_error("Wrong equality band row count for " + task_ids_[task]);
    }
    return rows[row];
  }

  double equality_envelope(size_t task, Eigen::Index row, double time) const
  {
    const auto & band = equality_bands_[task];
    const double gain = row < band.gain.size() ? band.gain(row) : 0.0;
    const double rate = std::isfinite(gain) && gain > 0.0 ? gain : options_.equality_convergence_rate;
    const double initial = row < band.initial.size() ? band.initial(row) : 0.0;
    return std::max(equality_band(task, row), initial * std::exp(-rate * time));
  }

  void evaluate_knot(const V & x, size_t k, Knot & knot, Score & score,
    bool linearize = true, bool linearize_secondary = true)
  try
  {
    score = {};
    knot.hard_count = knot.cost_count = knot.preventive_count = 0;
    if (!x.allFinite()) {score.unavailable("nonfinite whole-body coordinates"); return;}
    set_coordinates(x, state_);
    if (planning_backend_) {planning_backend_->update_planning_knot(k, state_, linearize);}
    else {probe_.backend->update(state_);}
    const double time = times_[k];
    set_facing_references(probe_, time);
    TaskManager::update_tasks_into(probe_.tasks, computations_, state_, *probe_.backend);

    const double weight = knot_weight(k);
    const Eigen::Matrix3d angular = linearize ? spatial(x.segment<3>(3)) : Eigen::Matrix3d::Identity();
    const auto convert_gradient = [&](const auto & row) {
        if (!linearize) {return;}
        gradient_ = row;
        gradient_.segment<3>(3) = (gradient_.segment<3>(3) * angular).eval();
        for (int axis = 0; axis < 6; ++axis) {
          if (locked_axis(axis)) {gradient_(axis) = 0.0;}
        }
      };
    const auto linearize_cost = [&](double value, double w, const auto & row) {
        if (!linearize || !linearize_secondary || w == 0.0) {return;}
        if (knot.cost_count == knot.costs.size()) {knot.costs.emplace_back();}
        auto & residual = knot.costs[knot.cost_count++];
        residual.gradient = row;
        residual.value = value;
        residual.weight = w;
      };
    PostureCost::Residual save_cost;
    if (linearize && linearize_secondary) {
      save_cost = [&](double value, double w, const auto & row) {
          convert_gradient(row);
          linearize_cost(value, w * weight, gradient_);
        };
    }

    Vector6 tip;
    if (!primary(state_, x, k, probe_, tip, tip_j_, roll_gradient_, linearize) || !tip.allFinite()) {
      score.unavailable("tracked frame geometry for " + goal_.task_id);
      return;
    }
    score.cost = weight * secondary_cost_->sample(state_, facing_ ? tip(4) : 0.0,
      facing_ ? &roll_gradient_ : nullptr, save_cost, 0.0, task_samples_.data(), true).cost;
    const auto accepted = band(time);
    for (int i = 0; i < 6; ++i) {
      // The facing roll task retains its own set-based band and contributes a secondary cost.
      if (facing_ && i == 4 && !hard_facing_roll_) {continue;}
      add_hard(knot, score, tip_j_.row(i), tip(i), -accepted(i), accepted(i),
        {0.0, k, goal_.task_id, "path", i}, 0.0, linearize);
      if (facing_ && i == 4) {continue;}
      const double scale = std::max(accepted(i), options_.equality_tolerance);
      const double normalized = tip(i) / scale;
      score.cost += weight * options_.constraint_weight * normalized * normalized;
      linearize_cost(normalized, weight * options_.constraint_weight, -tip_j_.row(i) / scale);
    }

    if (k == 0) {
      const double drift = start_space_->update(state_);
      if (!std::isfinite(drift)) {score.unavailable("frozen start task became unavailable"); return;}
      const auto locked = start_space_->locked_base_dofs();
      const auto & equalities = start_space_->equalities();
      for (size_t index = 0; index < equalities.size(); ++index) {
        const auto & task = equalities[index];
        if (!task.active) {continue;}
        for (Eigen::Index row = 0; row < task.desired_velocity.size(); ++row) {
          convert_gradient(task.jacobian.row(row));
          if (linearize) {gradient_.head(locked).setZero();}
          const double band = equality_band(index, row);
          const double frozen_band = std::min(band,
            std::max(0.0, posture_.options.nullspace_tolerance - kFeasibilityTolerance * band));
          add_hard(knot, score, gradient_, task.desired_velocity(row), -frozen_band, frozen_band,
            {0.0, k, task_ids_[index], "start_space", row}, band, linearize);
        }
      }
      PostureCost::Residual movement;
      if (linearize && linearize_secondary) {
        movement = [&](double value, double w, const auto & row) {
            convert_gradient(row);
            linearize_cost(value, w, gradient_);
          };
      }
      score.cost += start_cost_->movement(state_, movement);
    }

    size_t index = 0;
    Eigen::Index margin_row = 0;
    const StpikTaskAccess::MarginVisitor save_bound = [&](double deficit, double hard, const auto & row) {
        convert_gradient(row);
        if (std::isfinite(hard)) {
          add_hard(knot, score, -gradient_, hard, -kInfinity, 0.0,
            {0.0, k, task_ids_[index], "physical_margin", margin_row}, 0.0, linearize);
        }
        ++margin_row;
        if (!prevention_weights_[index] || !std::isfinite(deficit)) {return;}
        if (linearize) {
          if (knot.preventive_count == knot.preventive.size()) {knot.preventive.emplace_back();}
          auto & entry = knot.preventive[knot.preventive_count++];
          entry.gradient = gradient_;
          entry.excess = deficit;
          entry.task = index;
        }
        const double slack = std::max(0.0, deficit);
        score.prevention += weight * *prevention_weights_[index] * slack * slack;
      };
    for (; index < probe_.tasks.size(); ++index) {
      const auto & task = *probe_.tasks[index];
      if (!task.enabled()) {continue;}
      if (!StpikTaskAccess::safety(task, state_, simulation_.numerical_tolerance, safety_)) {
        const auto & code = safety_.code;
        // These failures have finite hard rows. Keep their geometry available to SQP.
        if (code == "JOINT_LIMIT" || code == "BASE_TILT_LIMIT" || code == "COLLISION_CLEARANCE" ||
          code == "FACING_DISTANCE_LIMIT" || code == "FACING_ROLL_LIMIT")
        {
          score.physical = false;
        } else {
          score.unavailable(task_ids_[index] + "/" + code + "/" + safety_.constraint);
          return;
        }
      }
      if (prevention_weights_[index]) {score.activation += weight * total_ * task_samples_[index].activation;}
      margin_row = 0;
      StpikTaskAccess::visit_margins(task, state_, safety_gradient_, linearize, save_bound);
    }

    for (const auto index : considered_) {
      const auto & task = *probe_.tasks[index];
      auto & region = regions_[index];
      if (StpikTaskAccess::posture_region(task, region, linearize)) {
        // Enabled set-based holds keep their configured target throughout the nominal.
        if (region.radial) {
          const double error = region.error.norm();
          const double limit = std::min(region.limit(0),
            region.always_active ? equality_envelope(index, 0, time) : hold_band_);
          if (error <= simulation_.numerical_tolerance) {continue;}
          if (linearize) {convert_gradient(region.error.transpose() * region.jacobian / error);}
          // A tangent to a norm supplies an upper bound row. Its signed
          // linear approximation can cross zero as the error changes direction.
          add_hard(knot, score, gradient_, error, -kInfinity, limit,
            {0.0, k, task_ids_[index], "hold"},
            region.always_active ? equality_band(index, 0) : 0.0, linearize);
        } else {
          for (Eigen::Index r = 0; r < region.error.size(); ++r) {
            const double limit = std::min(region.limit(r), hold_band_);
            if (linearize) {convert_gradient(region.jacobian.row(r));}
            add_hard(knot, score, gradient_, region.error(r), -limit, limit,
              {0.0, k, task_ids_[index], "hold", r}, 0.0, linearize);
          }
        }
        continue;
      }
      // At knot zero, use the frozen value for active equality tasks.
      const auto & frozen = start_space_->equalities();
      if (k == 0 && index < frozen.size() && frozen[index].active) {continue;}
      const auto & computation = computations_[index];
      if (!computation.active || computation.structural_zero_rows) {continue;}
      for (Eigen::Index r = 0; r < computation.error.size(); ++r) {
        const double band = equality_band(index, r);
        const double tolerance = equality_envelope(index, r, time);
        convert_gradient(computation.jacobian.row(r));

        const double error = computation.error(r);
        if (index < static_cast<size_t>(selected_)) {
          add_hard(knot, score, gradient_, error, -tolerance, tolerance,
            {0.0, k, task_ids_[index], "task_equality", r}, band, linearize);
        } else {
          const double residual = (error - std::clamp(error, -tolerance, tolerance)) / band;
          const double w = weight * soft_weights_[index];
          score.cost += w * residual * residual;
          if (residual != 0.0) {linearize_cost(residual, w, -gradient_ / band);}
        }
      }
    }

    for (int j = 0; j < joints_; ++j) {
      score.measure(bound_violation(x(6 + j), lower_(j), upper_(j)), options_.equality_tolerance,
        {0.0, k, joint_limit_id_, "joint_limit", j});
    }
    if (has_tilt_bounds_) {
      for (int i = 0; i < 2; ++i) {
        score.measure(bound_violation(x(3 + i), tilt_lower_(i), tilt_upper_(i)),
          options_.equality_tolerance, {0.0, k, tilt_limit_id_, "tilt_limit", i});
      }
    }
  } catch (const std::runtime_error & error) {
    score.unavailable(error.what());
  }

  static double bound_violation(double value, double lo, double hi)
  {
    return std::max({0.0, lo - value, value - hi});
  }

  template<class JacobianRow>
  void add_hard(Knot & knot, Score & score, const JacobianRow & j, double e, double lo, double hi,
    Violation source, double scale = 0.0, bool linearize = true) const
  {
    if (!std::isfinite(e) || (linearize && !j.allFinite())) {
      score.unavailable("nonfinite linearization of " + std::string(source.task));
      return;
    }
    score.measure(bound_violation(e, lo, hi), scale > 0.0 ? scale : options_.equality_tolerance, source);
    if (!linearize || j.isZero(simulation_.numerical_tolerance)) {return;}
    if (knot.hard_count == knot.hard.size()) {knot.hard.emplace_back();}
    auto & row = knot.hard[knot.hard_count++];
    row.j = j;
    row.e = e;
    row.lo = lo;
    row.hi = hi;
    row.scale = scale > 0.0 ? scale : options_.equality_tolerance;
  }

  void evaluate(const std::vector<V> & x, Evaluation & out, Deadline limit, bool linearize = true)
  {
    out.knots.resize(x.size());
    static_cast<Score &>(out) = {};
    for (size_t k = 0; k < x.size(); ++k) {
      if (expired() || Clock::now() >= limit) {out.complete = false; return;}
      Score knot;
      evaluate_knot(x[k], k, out.knots[k], knot, linearize);
      out.accumulate(knot);
      if (!out.safe) {return;}
      if (k > 0) {
        for (int c = 0; c < n_; ++c) {
          const double limit = velocity_(c) * dt_;
          const double delta = std::abs(x[k](c) - x[k - 1](c));
          const auto coordinate = c < 6 ? std::string_view("base") : std::string_view(joint_names_[c - 6]);
          out.measure(std::max(0.0, delta - limit), limit, {0.0, k, coordinate, "velocity", c});
        }
      }
      const auto previous = k == 0 ? 0 : k - 1;
      const auto next = std::min(k + 1, x.size() - 1);
      const auto acceleration = (x[next] - 2.0 * x[k] + x[previous]) / (dt_ * dt_);
      out.cost += options_.smooth_weight * knot_weight(k) *
        acceleration.cwiseQuotient(scale_).squaredNorm();
    }
  }

  // Solve the hard linearized constraints first. When the trust region makes
  // those infeasible, minimize their residuals in a feasibility subproblem.
  QpStatus step(const std::vector<V> & x, const Evaluation & e, const V & trust,
    std::vector<V> & candidate, Deadline limit, Stage stage, bool restore, QpStats & stats)
  {
    const auto assembly_started = Clock::now();
    const int knots = static_cast<int>(x.size()) - 1;
    const int coordinates = (knots + 1) * n_;
    const bool optimize = stage != Stage::Feasibility;
    int capacity = coordinates;
    for (const auto & knot : e.knots) {
      if (restore) {capacity += static_cast<int>(knot.hard_count) + n_ + joints_ + 2;}
      if (optimize) {capacity += static_cast<int>(knot.preventive_count);}
    }
    int slack = coordinates;
    auto & cost = qp_cost_;
    auto & rows = qp_constraints_;
    auto & terms = qp_terms_;
    cost.reset(capacity);
    rows.clear();
    const auto var = [&](int k, int c) {return k * n_ + c;};
    const auto constrain = [&](double lo, double hi, double reach) {
        if (lo <= -reach && hi >= reach) {return;}
        double scale = 1.0;
        for (const auto & term : terms) {scale = std::max(scale, std::abs(term.second));}
        for (auto & term : terms) {term.second /= scale;}
        lo /= scale;
        hi /= scale;
        if (restore) {
          terms.emplace_back(slack, 1.0);
          rows.row(terms, lo, kInfinity);
          terms.back().second = -1.0;
          rows.row(terms, -kInfinity, hi);
          terms.assign({{slack++, 1.0}});
          rows.row(terms, 0.0, kInfinity);
          cost.square(terms, 0.0, 1.0);
        } else {
          rows.row(terms, lo, hi);
        }
      };
    for (int k = 0; k <= knots; ++k) {
      if (Clock::now() >= limit || expired()) {return QpStatus::Timeout;}
      const double w = knot_weight(k);
      const auto & knot = e.knots[static_cast<size_t>(k)];
      const V & xk = x[static_cast<size_t>(k)];
      const auto terms_of = [&](const auto & j) -> const std::vector<std::pair<int, double>> & {
          terms.clear();
          for (int c = 0; c < n_; ++c) {
            if (j(c) != 0.0) {terms.emplace_back(var(k, c), j(c));}
          }
          return terms;
        };
      for (int c = 0; c < n_; ++c) {
        const double radius = k == 0 && c < static_cast<int>(start_space_->locked_base_dofs()) ?
          0.0 : trust(c);
        terms.assign({{var(k, c), 1.0}});
        cost.square(terms, 0.0, options_.regularization);
        rows.row(terms, -radius, radius);
        if (c >= 6) {constrain(lower_(c - 6) - xk(c), upper_(c - 6) - xk(c), radius);}
        if (has_tilt_bounds_ && (c == 3 || c == 4)) {
          constrain(tilt_lower_(c - 3) - xk(c), tilt_upper_(c - 3) - xk(c), radius);
        }
      }
      for (size_t r = 0; r < knot.hard_count; ++r) {
        const auto & row = knot.hard[r];
        terms_of(row.j);
        constrain(row.e - row.hi, row.e - row.lo, row.j.cwiseAbs().dot(trust));
      }
      if (k > 0) {
        const auto difference = xk - x[static_cast<size_t>(k - 1)];
        for (int c = 0; c < n_; ++c) {
          const double bound = velocity_(c) * dt_;
          terms.assign({{var(k, c), 1.0}, {var(k - 1, c), -1.0}});
          constrain(-bound - difference(c), bound - difference(c), 2.0 * trust(c));
        }
      }
      if (stage != Stage::Prevention && !restore) {
        add_secondary_cost(x, k, knot, w, var, terms_of, cost);
      }
      if (!optimize) {continue;}
      for (size_t r = 0; r < knot.preventive_count; ++r) {
        const auto & bound = knot.preventive[r];
        if (bound.excess + bound.gradient.cwiseAbs().dot(trust) < -kQpTolerance) {continue;}
        terms_of(bound.gradient);
        if (stage == Stage::Prevention) {
          terms.emplace_back(slack, -1.0);
          rows.row(terms, -kInfinity, -bound.excess);
          terms.assign({{slack++, 1.0}});
          rows.row(terms, 0.0, kInfinity);
          cost.square(terms, 0.0, w * *prevention_weights_[bound.task]);
        } else {
          rows.row(terms, -kInfinity, std::max(0.0, -bound.excess) + kSlackFreezeTolerance);
        }
      }
    }
    stats.assembly_seconds += seconds_since(assembly_started);
    const auto started = Clock::now();
    stats.residual = 0.0;
    const auto status = solve_sparse_qp(slack, cost.p, cost.q, static_cast<int>(rows.lower.size()),
      rows.a, Eigen::Map<const V>(rows.lower.data(), rows.lower.size()),
      Eigen::Map<const V>(rows.upper.data(), rows.upper.size()), qp_solution_,
      stage == Stage::Prevention, limit, restore || stage == Stage::Prevention ? kQpTolerance :
      std::max(kQpTolerance, kQpOuterAccuracyFraction * options_.relative_tolerance), stats.residual);
    stats.record(started, status);
    if (status != QpStatus::Solved) {return status;}
    candidate = x;
    for (int k = 0; k <= knots; ++k) {
      candidate[static_cast<size_t>(k)] += qp_solution_.segment(var(k, 0), n_);
    }
    lock_coordinates(candidate);
    return status;
  }

  template<class Variable, class Terms>
  void add_secondary_cost(const std::vector<V> & x, int k, const Knot & knot, double w,
    const Variable & var, const Terms & terms_of, Cost & cost)
  {
      auto & terms = qp_terms_;
    const int knots = static_cast<int>(x.size()) - 1;
    const auto & xk = x[k];
    for (size_t r = 0; r < knot.cost_count; ++r) {
      const auto & residual = knot.costs[r];
      cost.square(terms_of(residual.gradient), residual.value, residual.weight);
    }
    const int previous = std::max(0, k - 1), next = std::min(knots, k + 1);
    if (options_.smooth_weight > 0.0) {
      for (int c = 0; c < n_; ++c) {
        const double factor = 1.0 / (dt_ * dt_ * scale_(c));
        const double acceleration = factor * (x[next](c) - 2.0 * xk(c) + x[previous](c));
        terms.assign({{var(k, c), -2.0 * factor}});
        terms.emplace_back(var(previous, c), factor);
        terms.emplace_back(var(next, c), factor);
        cost.square(terms, acceleration, options_.smooth_weight * w);
      }
    }
  }

  void lock_base_coordinates(V & knot) const
  {
    for (int axis = 0; axis < 6; ++axis) {if (locked_axis(axis)) {knot(axis) = current_(axis);}}
  }

  void lock_coordinates(std::vector<V> & knots) const
  {
    for (auto & knot : knots) {lock_base_coordinates(knot);}
    const auto locked = start_space_->locked_base_dofs();
    knots.front().head(locked) = current_.head(locked);
  }

  static double merit(const Score & score, Stage stage)
  {
    switch (stage) {
      case Stage::Feasibility: return score.merit;
      case Stage::Prevention: return score.prevention;
      default: return score.cost;
    }
  }

  double predicted_reduction(const Evaluation & current, Stage stage, const std::vector<V> & x,
    const std::vector<V> & candidate, double alpha) const
  {
    double model = 0.0;
    for (size_t k = 0; k < x.size(); ++k) {
      const auto & knot = current.knots[k];
      const auto delta = alpha * (candidate[k] - x[k]);
      switch (stage) {
        case Stage::Feasibility:
          for (size_t i = 0; i < knot.hard_count; ++i) {
            const auto & row = knot.hard[i];
            const double excess = bound_violation(row.e - row.j.dot(delta), row.lo, row.hi) / row.scale;
            model += excess * excess;
          }
          for (int j = 0; j < joints_; ++j) {
            const double excess = bound_violation(x[k](6 + j) + delta(6 + j), lower_(j), upper_(j)) /
              options_.equality_tolerance;
            model += excess * excess;
          }
          if (has_tilt_bounds_) {
            for (int j = 0; j < 2; ++j) {
              const double excess = bound_violation(x[k](3 + j) + delta(3 + j), tilt_lower_(j), tilt_upper_(j)) /
                options_.equality_tolerance;
              model += excess * excess;
            }
          }
          if (k > 0) {
            const auto difference = (1.0 - alpha) * (x[k] - x[k - 1]) +
              alpha * (candidate[k] - candidate[k - 1]);
            for (int c = 0; c < n_; ++c) {
              const double limit = velocity_(c) * dt_;
              const double excess = std::max(0.0, std::abs(difference(c)) - limit) / limit;
              model += excess * excess;
            }
          }
          break;
        case Stage::Prevention:
          for (size_t i = 0; i < knot.preventive_count; ++i) {
            const auto & row = knot.preventive[i];
            const double excess = std::max(0.0, row.excess + row.gradient.dot(delta));
            model += knot_weight(k) * *prevention_weights_[row.task] * excess * excess;
          }
          break;
        case Stage::Secondary:
          for (size_t i = 0; i < knot.cost_count; ++i) {
            const auto & row = knot.costs[i];
            const double value = row.value + row.gradient.dot(delta);
            model += row.weight * value * value;
          }
          {
            const auto previous = k == 0 ? 0 : k - 1;
            const auto next = std::min(k + 1, x.size() - 1);
            const auto acceleration = ((1.0 - alpha) * (x[next] - 2.0 * x[k] + x[previous]) +
              alpha * (candidate[next] - 2.0 * candidate[k] + candidate[previous])) / (dt_ * dt_);
            model += options_.smooth_weight * knot_weight(k) * acceleration.cwiseQuotient(scale_).squaredNorm();
          }
          break;
      }
    }
    return merit(current, stage) - model;
  }

  struct Iteration
  {
    QpStatus status = QpStatus::Solved;
    bool accepted = false;
    double predicted = 0.0, actual = 0.0, ratio = 0.0, alpha = 1.0, scale = 1.0;
  };

  std::optional<AttemptEnd> termination(const Attempt & attempt, const Score & score,
    const Iteration & iteration, const V & trust, unsigned quiet_steps, bool stop) const
  {
    if (stop || !score.complete || iteration.status == QpStatus::Timeout) {return AttemptEnd::Timeout;}
    if (!score.safe) {return AttemptEnd::Unavailable;}
    if (attempt.stage != Stage::Feasibility && score.feasible() && iteration.status == QpStatus::Solved &&
      (iteration.predicted <= options_.relative_tolerance * iteration.scale ||
      quiet_steps >= options_.patience))
    {return AttemptEnd::Converged;}
    if (trust.maxCoeff() < options_.minimum_step && !score.feasible()) {
      return iteration.status == QpStatus::Solved || iteration.status == QpStatus::Infeasible ?
        AttemptEnd::Stalled : AttemptEnd::SolverFailure;
    }
    if (trust.maxCoeff() < options_.minimum_step && iteration.status != QpStatus::Solved) {
      return AttemptEnd::SolverFailure;
    }
    if (attempt.iterations >= static_cast<int>(options_.iterations)) {return AttemptEnd::IterationLimit;}
    return std::nullopt;
  }

  std::optional<Candidate> refine(const Seed & seed, Deadline limit, Attempt & attempt)
  {
    auto x = seed.knots;
    lock_coordinates(x);
    attempt.locked_start_correction = (seed.knots.front() - x.front()).lpNorm<Eigen::Infinity>();
    auto candidate = x, trial = x;
    auto & current = scores_[0];
    auto & evaluation = scores_[1];
    const auto linearize = [&] {
        const auto started = Clock::now();
        evaluate(x, current, limit);
        attempt.evaluation_seconds += seconds_since(started);
      };
    linearize();
    attempt.initial_violation = current.violation;
    Stage stage = current.feasible() ? Stage::Prevention : Stage::Feasibility;
    double frozen_prevention = 0.0;
    unsigned quiet_steps = 0;
    V trust = trust_;
    const auto stop = [&] {return expired() || Clock::now() >= limit;};
    while (current.safe && current.complete && !stop()) {
      Iteration iteration;
      ++attempt.iterations;
      ++attempt.stage_iterations[static_cast<size_t>(stage)];
      const double before = merit(current, stage);
      iteration.scale = std::max(1.0, std::abs(before));

      // Zero prevention already minimizes its nonnegative merit.
      const bool at_floor = stage == Stage::Prevention && before <= kPreventionTolerance;
      if (!at_floor) {
        iteration.status = step(x, current, trust, candidate, limit, stage, false, attempt.qp);
        if (stage == Stage::Feasibility && iteration.status != QpStatus::Solved && !stop()) {
          iteration.status = step(x, current, trust, candidate, limit, stage, true, attempt.qp);
        }
        if (iteration.status == QpStatus::Solved) {
          iteration.predicted = predicted_reduction(current, stage, x, candidate, 1.0);
          const auto started = Clock::now();
          for (int i = 0; i < kLineSearchTrials && !stop(); ++i, iteration.alpha *= kStepReduction) {
            if (stage != Stage::Feasibility &&
              iteration.predicted <= options_.relative_tolerance * iteration.scale) {break;}
            for (size_t k = 0; k < x.size(); ++k) {
              trial[k] = x[k] + iteration.alpha * (candidate[k] - x[k]);
            }
            evaluate(trial, evaluation, limit, false);
            if (!evaluation.safe || !evaluation.complete) {continue;}
            if (stage != Stage::Feasibility && !evaluation.feasible()) {continue;}
            if (stage == Stage::Secondary && evaluation.prevention > frozen_prevention + kPreventionTolerance) {
              continue;
            }
            iteration.actual = before - merit(evaluation, stage);
            if (iteration.actual <= 0.0 && !(stage == Stage::Feasibility && evaluation.feasible())) {continue;}
            const double predicted = predicted_reduction(current, stage, x, candidate, iteration.alpha);
            if (predicted > 0.0) {iteration.ratio = iteration.actual / predicted;}
            x.swap(trial);
            static_cast<Score &>(current) = evaluation;
            iteration.accepted = true;
            break;
          }
          attempt.line_search_seconds += seconds_since(started);
        }
      }

      if (iteration.accepted) {
        quiet_steps = iteration.actual <= options_.relative_tolerance * iteration.scale ? quiet_steps + 1 : 0;
      }
      if (!at_floor && (!iteration.accepted || iteration.ratio < kPoorAgreement || iteration.alpha < 1.0)) {
        // The accepted line-search length bounds the region where this model was useful.
        trust *= kStepReduction;
      } else if (iteration.ratio >= kGoodAgreement && iteration.alpha == 1.0) {
        trust = (trust / kStepReduction).cwiseMin(kMaximumTrustMultiplier * trust_);
      }

      attempt.stage = stage;
      const auto end = termination(attempt, current, iteration, trust, quiet_steps, stop());
      if (end && !(*end == AttemptEnd::Converged && stage != Stage::Secondary &&
        attempt.iterations < static_cast<int>(options_.iterations)))
      {
        attempt.end = *end;
        break;
      }
      if (current.feasible() && stage == Stage::Feasibility) {
        stage = Stage::Prevention;
        quiet_steps = 0;
      } else if (end == AttemptEnd::Converged && stage == Stage::Prevention) {
        frozen_prevention = current.prevention;
        stage = Stage::Secondary;
        quiet_steps = 0;
        trust = trust.cwiseMax(trust_);
      }
      if (iteration.accepted) {
        const Score accepted = current;
        linearize();  // KDL promotes the accepted trial's cached FK prefixes.
        if (!current.complete) {
          static_cast<Score &>(current) = accepted;
          attempt.end = AttemptEnd::Timeout;
          break;
        }
      }
    }
    if (stop() && attempt.end != AttemptEnd::Converged) {attempt.end = AttemptEnd::Timeout;}
    else if (!current.safe) {attempt.end = AttemptEnd::Unavailable;}
    attempt.final = current;
    if (!current.feasible()) {return std::nullopt;}
    auto plan = finish(x, *seed.path, attempt.finish_failure);
    if (!plan) {return std::nullopt;}
    plan->planned_activation = current.activation;
    return Candidate{std::move(*plan), current.prevention, current.cost};
  }

  // Project perturbed whole-body postures onto each knot's constraints, then
  // use a Viterbi pass with velocity-feasible edges to recover a connected seed.
  Seed layered(const std::vector<V> & reference, Deadline limit, Attempt & attempt)
  {
    struct Node
    {
      V x;
      double prevention, cost;
      size_t parent;
      const std::vector<WholeBodyState> * path;
    };
    const auto better = [](const Node & a, const Node & b) {
        return std::tie(a.prevention, a.cost) < std::tie(b.prevention, b.cost);
      };
    const auto stop = [&] {return expired() || Clock::now() >= limit;};
    std::vector<std::vector<Node>> layers(times_.size());
    for (auto & layer : layers) {layer.reserve(kGraphSamples + posture_.sampled_seeds.size());}
    std::mt19937 random(std::mt19937::default_seed);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    V x(n_), delta(n_), rhs(n_), row(n_);
    M normal(n_, n_);
    Eigen::LDLT<M> factor(n_);
    Knot knot;
    Score score;
    Score best_score;
    const auto miss = [&]() -> Seed {
        attempt.end = stop() ? AttemptEnd::Timeout :
          best_score.safe ? AttemptEnd::Stalled : AttemptEnd::Unavailable;
        attempt.final = best_score;
        return {};
      };

    const auto project = [&](size_t k) {
        for (int iteration = 0; iteration < kProjectionIterations && !stop(); ++iteration) {
          ++attempt.iterations;
          evaluate_knot(x, k, knot, score, true, false);
          if (!score.safe) {
            if (!std::isfinite(best_score.merit)) {best_score = score; best_score.merit = kInfinity;}
            return false;
          }
          if (score.merit < best_score.merit) {best_score = score;}
          if (score.feasible()) {return true;}
          normal.setZero();
          normal.diagonal().setConstant(kProjectionDamping);
          rhs.setZero();
          for (size_t i = 0; i < knot.hard_count; ++i) {
            const auto & constraint = knot.hard[i];
            if (constraint.residual() == 0.0) {continue;}
            row.array() = constraint.j.transpose().array() * trust_.array();
            if (k == 0) {row.head(start_space_->locked_base_dofs()).setZero();}
            const double target = std::clamp(constraint.e,
              kProjectionInterior * constraint.lo, kProjectionInterior * constraint.hi);
            normal.noalias() += row * row.transpose();
            rhs.noalias() += (constraint.e - target) * row;
          }
          factor.compute(normal);
          delta = factor.solve(rhs);
          const double size = delta.lpNorm<Eigen::Infinity>();
          if (!std::isfinite(size) || size <= kProjectionStepTolerance) {return false;}
          x.array() += delta.array() * trust_.array() / std::max(1.0, size);
          x.tail(joints_) = x.tail(joints_).cwiseMax(lower_).cwiseMin(upper_);
          if (has_tilt_bounds_) {
            x.segment<2>(3) = x.segment<2>(3).cwiseMax(tilt_lower_).cwiseMin(tilt_upper_);
          }
        }
        return false;
      };

    const auto add_start = [&](const V & start, const std::vector<WholeBodyState> * path) {
        x = start;
        lock_base_coordinates(x);
        const auto locked = start_space_->locked_base_dofs();
        x.head(locked) = current_.head(locked);
        if (project(0)) {layers.front().push_back({x, score.prevention, score.cost, 0, path});}
      };
    best_score.merit = std::numeric_limits<double>::infinity();
    add_start(current_, &no_transition_);
    for (const auto & seed : posture_.sampled_seeds) {
      if (stop()) {return miss();}
      add_start(coords(seed.path.back()), &seed.path);
    }
    if (posture_.move) {add_start(coords(posture_.target), &posture_.path);}
    for (int i = 0; i < kGraphSamples && !stop(); ++i) {
      delta.setZero();
      for (int j = 0; j < n_; ++j) {delta(j) = unit(random) * trust_(j);}
      // The sampled start moves in the measured posture's frozen task null space.
      start_space_->update(start_.initial_state);
      delta = (start_space_->projector() * delta).eval();
      add_start(current_ + delta, &no_transition_);
    }
    if (layers.front().empty()) {return miss();}

    for (size_t k = 1; k < times_.size() && !stop(); ++k) {
      const auto & previous = layers[k - 1];
      auto & layer = layers[k];
      best_score = {};
      best_score.merit = std::numeric_limits<double>::infinity();
      Score best_edge;
      best_edge.merit = std::numeric_limits<double>::infinity();
      const auto best = std::min_element(previous.begin(), previous.end(), better);
      for (int i = 0; i < kGraphSamples && !stop(); ++i) {
        const auto & parent = previous[static_cast<size_t>(i) % previous.size()];
        if (i == 0 && !reference.empty()) {x = reference[k];}
        else if (i == 1) {x = best->x;}
        else {
          x = parent.x;
          if (i % 2 == 0) {
            for (int j = 0; j < n_; ++j) {
              x(j) += unit(random) * std::min(trust_(j), velocity_(j) * dt_);
            }
          }
        }
        lock_base_coordinates(x);
        x.tail(joints_) = x.tail(joints_).cwiseMax(lower_).cwiseMin(upper_);
        if (!project(k)) {continue;}
        Node winner{{}, kInfinity, kInfinity, 0, nullptr};
        for (size_t p = 0; p < previous.size(); ++p) {
          const auto & from = previous[p];
          delta.noalias() = x - from.x;
          if ((delta.cwiseAbs().array() > velocity_.array() * dt_ + simulation_.numerical_tolerance).any()) {
            Score edge;
            for (int c = 0; c < n_; ++c) {
              const double bound = velocity_(c) * dt_;
              const auto coordinate = c < 6 ? std::string_view("base") : std::string_view(joint_names_[c - 6]);
              edge.measure(std::max(0.0, std::abs(delta(c)) - bound), bound,
                {0.0, k, coordinate, "graph_velocity", c});
            }
            if (edge.merit < best_edge.merit) {best_edge = edge;}
            continue;
          }
          const double edge = delta.cwiseQuotient(scale_).squaredNorm() / dt_;
          const double prevention = from.prevention + score.prevention;
          const double cost = from.cost + edge + score.cost;
          if (std::tie(prevention, cost) < std::tie(winner.prevention, winner.cost)) {
            winner.prevention = prevention;
            winner.cost = cost;
            winner.parent = p;
            winner.path = from.path;
          }
        }
        if (winner.path) {winner.x = x; layer.push_back(std::move(winner));}
      }
      if (layer.empty()) {
        if (std::isfinite(best_edge.merit)) {best_score = best_edge;}
        return miss();
      }
    }
    if (layers.back().empty()) {return miss();}
    const auto best = std::min_element(layers.back().begin(), layers.back().end(), better);
    Seed seed{{}, best->path, "layered_dp"};
    seed.knots.resize(times_.size());
    size_t index = static_cast<size_t>(best - layers.back().begin());
    for (size_t k = times_.size(); k-- > 0;) {
      const auto & node = layers[k][index];
      seed.knots[k] = node.x;
      index = node.parent;
    }
    return seed;
  }

  bool transition_to(const V & target, const std::vector<WholeBodyState> & seed_path,
    std::vector<WholeBodyState> & path, std::string & error)
  {
    auto state = start_.initial_state;
    set_coordinates(target, state);
    if ((current_ - target).lpNorm<Eigen::Infinity>() <= simulation_.numerical_tolerance) {
      return true;
    }
    const double drift = start_space_->update(state);
    if (!(drift <= posture_.options.nullspace_tolerance)) {
      error = "knot 0 start-space drift " + std::to_string(drift);
      return false;
    }
    if (!start_space_->feasible(state)) {error = "knot 0 violates a transition safety bound"; return false;}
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
      if (expired()) {error = "transition construction timed out"; return false;}
      intermediate = from + (i / segments) * delta;
      set_coordinates(intermediate, state);
      if (!start_space_->project(state)) {
        error = "start-space projection failed at transition waypoint " + std::to_string(static_cast<size_t>(i));
        return false;
      }
      path.push_back(state);
    }
    set_coordinates(target, state);
    path.push_back(state);
    return true;
  }

  std::optional<NominalPlan> finish(const std::vector<V> & x,
    const std::vector<WholeBodyState> & seed_path, std::string & error)
  try
  {
    if (expired()) {error = "nominal construction timed out"; return std::nullopt;}
    NominalPlan plan;
    plan.times = times_;
    for (double time : times_) {plan.progress.push_back(progress_at(time));}
    plan.knots = x;
    if (!transition_to(x.front(), seed_path, plan.start_path, error)) {
      if (seed_path.empty() || expired() ||
        !transition_to(x.front(), no_transition_, plan.start_path, error))
      {return std::nullopt;}
      error.clear();
    }
    plan.method = "direct_transcription";
    std::vector<sura_manipulation_actions::BaseCoordinates> base;
    std::vector<V> joints;
    for (const auto & knot : x) {base.push_back(knot.head<6>()); joints.push_back(knot.tail(joints_));}
    if (!sura_manipulation_actions::buildWholeBodyNominal(times_, base, joints, joint_names_,
      start_.model->world_frame(), plan.joints, plan.base, error))
    {return std::nullopt;}
    if (facing_) {plan.facing_path = goal_.facing_path;}
    return plan;
  } catch (const std::runtime_error & exception) {
    error = exception.what();
    return std::nullopt;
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
  Deadline deadline_;
  StpikSnapshot probe_;
  KDLKinematicsBackend * planning_backend_ = nullptr;
  WholeBodyState state_;
  std::vector<TaskComputation> computations_;
  std::vector<PostureRegion> regions_;
  std::vector<EqualityBand> equality_bands_;
  std::vector<PostureCost::Sample> task_samples_;
  std::optional<PostureCost> secondary_cost_, start_cost_;
  StpikAction::Result safety_;
  Eigen::RowVectorXd gradient_, safety_gradient_, roll_gradient_;
  M tip_j_;
  Evaluation scores_[2];
  Cost qp_cost_;
  Constraints qp_constraints_;
  std::vector<std::pair<int, double>> qp_terms_;
  V qp_solution_;
  std::vector<double> soft_weights_;
  std::vector<std::string> joint_names_, task_ids_, attempt_summaries_;
  std::string joint_limit_id_, tilt_limit_id_;
  size_t attempt_count_ = 0;
  const std::vector<WholeBodyState> no_transition_;
  Eigen::Matrix3d tolerance_axes_ = Eigen::Matrix3d::Identity();
  V scale_, trust_;
  double path_fraction_ = 0.0, hold_band_ = 0.0;
  bool hard_facing_roll_ = false;
  sura_manipulation_actions::CartesianPosePath path_;
  bool facing_ = false;
  bool fixed_base_ = false, passive_tilt_ = false;
  facing::Path facing_path_;
  facing::Timing facing_timing_;
  facing::PureAxis left_goal_, right_goal_;
  std::vector<size_t> followers_;
  bool has_tilt_bounds_ = false;
  int joints_ = 0, n_ = 0, selected_ = -1;
  V current_;
  V lower_, upper_, velocity_;
  Eigen::Vector2d tilt_lower_, tilt_upper_;
  Vector6 band_, cartesian_activation_ = Vector6::Ones();
  facing::ToleranceRamp ramp_;
  std::vector<double> times_;
  std::vector<Eigen::Isometry3d> cartesian_samples_;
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
  const auto positive = [](double value) {return std::isfinite(value) && value > 0.0;};
  for (const auto & [task, band] : equality_bands) {
    const auto * rows = std::get_if<std::vector<double>>(&band);
    if (task.empty() || (rows ? rows->empty() || !std::all_of(rows->begin(), rows->end(), positive) :
      !positive(std::get<double>(band))))
    {reason = "Invalid equality band for " + task; return false;}
  }
  if (!positive(equality_convergence_rate) || !positive(relative_tolerance) ||
    relative_tolerance >= 1.0 || patience == 0)
  {reason = "Invalid equality convergence rate or SQP convergence settings"; return false;}
  const auto valid_ladder = [](const std::vector<double> & ladder, double maximum) {
      double previous = 0.0;
      for (const double value : ladder) {
        if (!std::isfinite(value) || value <= previous || value > maximum) {return false;}
        previous = value;
      }
      return true;
    };
  if (!valid_ladder({path_band_fraction}, 1.0) || !valid_ladder(band_ladder, 1.0) ||
    !valid_ladder({hold_band}, kInfinity) || !valid_ladder(hold_band_ladder, kInfinity) ||
    !std::isfinite(smooth_weight) || smooth_weight < 0.0 ||
    !std::isfinite(soft_task_weight) || soft_task_weight < 0.0)
  {
    reason = "Invalid direct transcription bands, relaxation ladder or secondary weights";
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
