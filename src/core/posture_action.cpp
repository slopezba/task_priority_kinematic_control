#include "task_priority_kinematic_control/core/posture_action.hpp"
#include "task_priority_kinematic_control/core/stpik_check_io.hpp"
#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include <cmath>
#include <limits>

namespace task_priority_kinematic_control
{
PostureAction::PostureAction(
  rclcpp_lifecycle::LifecycleNode::SharedPtr node, std::mutex & mutex,
  WholeBodyState & state, std::shared_ptr<WholeBodyModel> & model, KinematicsBackendPtr & backend,
  HierarchySolver & solver, TaskManager & manager, CartesianTrajectoryCoordinator & coordinator,
  StpikCheckIO & checker, std::function<bool()> ready)
: node_(node), mutex_(mutex), state_(state), model_(model), backend_(backend), solver_(solver),
  manager_(manager), coordinator_(coordinator), checker_(checker), ready_(std::move(ready))
{
  for (const auto & pair:std::vector<std::pair<std::string, double>>{
      {"radius", 0.15}, {"duration", 6}, {"settle", 4},
      {"position_tolerance", 0.01}, {"orientation_tolerance", 0.035}, {"joint_tolerance", 0.035},
      {"equality_tolerance", 0.02}, {"nullspace_tolerance", 0.005}, {"minimum_step", 0.001}})
  {
    auto name = "posture." + pair.first;
    if (!node_->has_parameter(name)) {node_->declare_parameter(name, pair.second);}
  }
  if (!node_->has_parameter("posture.move_base")) {node_->declare_parameter("posture.move_base", false);}
  if (!node_->has_parameter("posture.correction_iterations")) {
    node_->declare_parameter("posture.correction_iterations", 4);
  }
  for (const auto & [name, value] : {std::pair{"screening_stride", 3}, {"max_candidates", 5}}) {
    const auto key = std::string("posture.") + name;
    if (!node_->has_parameter(key)) {node_->declare_parameter(key, value);}
  }
  for (const auto & [name, value] : {std::pair{"samples", PostureOptions{}.samples},
      {"refine_best", PostureOptions{}.refine_best}})
  {
    const auto key = std::string("posture.ip.") + name;
    if (!node_->has_parameter(key)) {node_->declare_parameter(key, static_cast<int64_t>(value));}
  }
  for (const auto & pair:std::vector<std::pair<std::string, double>>{
      {"knot_dt", 0.25}, {"max_knots", 60}, {"iterations", NominalOptions{}.iterations},
      {"activation_tie_tolerance", NominalOptions{}.activation_tie_tolerance},
      {"trust_position", 0.08}, {"trust_angle", 0.15}, {"trust_joint", 0.3},
      {"equality_tolerance", 0.02}, {"velocity_fraction", 0.8},
      {"equality_convergence_rate", NominalOptions{}.equality_convergence_rate},
      {"relative_tolerance", NominalOptions{}.relative_tolerance},
      {"minimum_step", 0.001}, {"constraint_weight", 100.0}, {"regularization", 1e-4},
      {"smooth_weight", NominalOptions{}.smooth_weight}, {"soft_task_weight", NominalOptions{}.soft_task_weight},
      {"path_band_fraction", NominalOptions{}.path_band_fraction}, {"hold_band", NominalOptions{}.hold_band}})
  {
    auto name = "posture.nominal." + pair.first;
    if (!node_->has_parameter(name)) {node_->declare_parameter(name, pair.second);}
  }
  const auto declare_nominal = [this](const std::string & suffix, const auto & value) {
      const auto name = "posture.nominal." + suffix;
      if (!node_->has_parameter(name)) {node_->declare_parameter(name, value);}
    };
  declare_nominal("patience", static_cast<int64_t>(NominalOptions{}.patience));
  rcl_interfaces::msg::ParameterDescriptor equality_band;
  equality_band.dynamic_typing = true;
  if (node_->has_parameter("task_ids")) {
    const auto task_ids = node_->get_parameter("task_ids");
    for (const auto & id : task_ids.as_string_array()) {
      const auto name = "posture.nominal.equality_bands." + id;
      if (!node_->has_parameter(name)) {node_->declare_parameter(name, rclcpp::ParameterValue{}, equality_band);}
    }
  }
  declare_nominal("band_ladder", NominalOptions{}.band_ladder);
  declare_nominal("hold_band_ladder", NominalOptions{}.hold_band_ladder);
  declare_nominal("global_fallback", NominalOptions{}.global_fallback);
  declare_nominal("ip_seeds", static_cast<int64_t>(PostureOptions{}.nominal_seeds));
  server_ = rclcpp_action::create_server<Preparation>(
    node_, "task_priority/prepare_cartesian_posture",
    [this](const auto &, std::shared_ptr<const Preparation::Goal> g) {
      bool idle = false;
      if (g->operation > g->RECHECK || !busy_.compare_exchange_strong(idle, true)) {
        return rclcpp_action::GoalResponse::REJECT;
      }
      cancel_ = false;
      return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    },
    [this](const std::shared_ptr<Handle>) {
      cancel_ = true;
      return rclcpp_action::CancelResponse::ACCEPT;
    },
    [this](const std::shared_ptr<Handle> h) {
      const auto request_time = std::chrono::steady_clock::now();
      if (worker_.joinable()) {worker_.join();}
      worker_ = std::thread([this, h, request_time] {run(h, request_time);});
    });
}
PostureAction::~PostureAction()
{
  cancel_ = true;
  if (worker_.joinable()) {worker_.join();}
}
PostureOptions PostureAction::settings() const
{
  const auto value = [this](const char * name, bool zero = false) {
      const auto v = node_->get_parameter(std::string("posture.") + name).as_double();
      if (!std::isfinite(v) || v < 0 || (!zero && v == 0)) {
        throw std::runtime_error(std::string("Invalid posture parameter ") + name);
      }
      return v;
    };
  PostureOptions options;
  options.radius = value("radius");
  options.duration = value("duration");
  options.settle = value("settle", true);
  options.position_tolerance = value("position_tolerance");
  options.orientation_tolerance = value("orientation_tolerance");
  options.joint_tolerance = value("joint_tolerance");
  options.equality_tolerance = value("equality_tolerance");
  options.nullspace_tolerance = value("nullspace_tolerance");
  options.minimum_step = value("minimum_step");
  options.move_base = node_->get_parameter("posture.move_base").as_bool();
  const auto iterations = node_->get_parameter("posture.correction_iterations").as_int();
  if (iterations < 1 || iterations > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Invalid posture.correction_iterations");
  }
  options.correction_iterations = static_cast<int>(iterations);
  const auto stride = node_->get_parameter("posture.screening_stride").as_int();
  const auto candidates = node_->get_parameter("posture.max_candidates").as_int();
  if (stride < 1 || stride > std::numeric_limits<unsigned>::max() ||
    candidates < 1 || candidates > std::numeric_limits<unsigned>::max())
  {throw std::runtime_error("Invalid posture screening counts");}
  options.screening_stride = static_cast<unsigned>(stride);
  options.max_candidates = static_cast<unsigned>(candidates);
  const auto count = [&](const char * name) {
      const auto key = std::string("posture.ip.") + name;
      const auto n = node_->get_parameter(key).as_int();
      if (n < 0 || n > std::numeric_limits<unsigned>::max()) {
        throw std::runtime_error("Invalid " + key);
      }
      return static_cast<unsigned>(n);
    };
  options.samples = count("samples");
  options.refine_best = count("refine_best");
  const auto seeds = node_->get_parameter("posture.nominal.ip_seeds").as_int();
  if (seeds < 0 || seeds > std::numeric_limits<unsigned>::max()) {
    throw std::runtime_error("Invalid posture.nominal.ip_seeds");
  }
  options.nominal_seeds = static_cast<unsigned>(seeds);
  return options;
}
NominalOptions PostureAction::nominal_settings() const
{
  const auto value = [this](const char * name) {
      return node_->get_parameter(std::string("posture.nominal.") + name).as_double();
    };
  NominalOptions options;
  options.knot_dt = value("knot_dt");
  options.max_knots = value("max_knots"); options.iterations = value("iterations");
  options.activation_tie_tolerance = value("activation_tie_tolerance");
  options.trust_position = value("trust_position"); options.trust_angle = value("trust_angle");
  options.trust_joint = value("trust_joint");
  options.equality_tolerance = value("equality_tolerance");
  options.equality_convergence_rate = value("equality_convergence_rate");
  options.relative_tolerance = value("relative_tolerance");
  const auto patience = node_->get_parameter("posture.nominal.patience").as_int();
  if (patience <= 0 || patience > std::numeric_limits<unsigned>::max()) {
    throw std::runtime_error("Invalid posture.nominal.patience");
  }
  options.patience = static_cast<unsigned>(patience);
  std::map<std::string, rclcpp::Parameter> equality_bands;
  node_->get_node_parameters_interface()->get_parameters_by_prefix("posture.nominal.equality_bands", equality_bands);
  for (const auto & [id, parameter] : equality_bands) {
    switch (parameter.get_type()) {
      case rclcpp::PARAMETER_NOT_SET: break;
      case rclcpp::PARAMETER_DOUBLE: options.equality_bands[id] = parameter.as_double(); break;
      case rclcpp::PARAMETER_INTEGER: options.equality_bands[id] = double(parameter.as_int()); break;
      case rclcpp::PARAMETER_DOUBLE_ARRAY: options.equality_bands[id] = parameter.as_double_array(); break;
      case rclcpp::PARAMETER_INTEGER_ARRAY: {
        const auto & rows = parameter.as_integer_array();
        options.equality_bands[id] = std::vector<double>(rows.begin(), rows.end());
        break;
      }
      default: throw std::runtime_error("Expected a numeric scalar or array for equality band " + id);
    }
  }
  options.velocity_fraction = value("velocity_fraction");
  options.minimum_step = value("minimum_step");
  options.constraint_weight = value("constraint_weight");
  options.regularization = value("regularization");
  options.smooth_weight = value("smooth_weight");
  options.soft_task_weight = value("soft_task_weight");
  options.path_band_fraction = value("path_band_fraction");
  options.hold_band = value("hold_band");
  options.band_ladder = node_->get_parameter("posture.nominal.band_ladder").as_double_array();
  options.hold_band_ladder = node_->get_parameter("posture.nominal.hold_band_ladder").as_double_array();
  options.global_fallback = node_->get_parameter("posture.nominal.global_fallback").as_bool();
  std::string reason;
  if (!options.valid(reason)) {throw std::runtime_error("Invalid posture.nominal parameters: " + reason);}
  return options;
}
void PostureAction::fill_nominal(const NominalPlan & plan, Preparation::Result & result) const
{
  result.nominal_joints = plan.joints;
  result.nominal_base = plan.base;
  result.nominal_progress = plan.progress;
  result.facing_path = plan.facing_path;
  result.nominal_method = plan.method;
  result.nominal_cost = plan.cost;
}
void PostureAction::run(const std::shared_ptr<Handle> & h,
  std::chrono::steady_clock::time_point request_time)
{
  auto r = std::make_shared<Preparation::Result>();
  auto canceled = [&] {return cancel_.load() || h->is_canceling() || !rclcpp::ok();};
  try {
    const auto & g = *h->get_goal();
    const bool facing = !g.facing_path.points.empty();
    const auto feedback = [&](const std::string & stage, unsigned evaluations = 0) {
        auto f = std::make_shared<Preparation::Feedback>();
        f->stage = stage;
        f->evaluations = evaluations;
        h->publish_feedback(f);
      };
    const auto remaining = [&] {
        return g.budget - std::chrono::duration<double>(
          std::chrono::steady_clock::now() - request_time).count();
      };
    const auto capture = [&] {
        std::scoped_lock lock(mutex_);
        if (!ready_() || coordinator_.owns_tasks()) {
          throw std::runtime_error("Controller unavailable or reserved");
        }
        return StpikTaskAccess::capture(state_, model_, backend_, solver_, manager_.tasks(), {}, request_time);
      };
    const auto matches = [&] {
        return plan_ && plan_->summary.preparation_id == g.preparation_id &&
          plan_->request.task_id == g.task_id && plan_->request.tip_frame == g.tip_frame &&
          plan_->request.trajectory == g.trajectory && plan_->request.facing_path == g.facing_path &&
          plan_->request.facing_timing == g.facing_timing && plan_->request.facing_tasks == g.facing_tasks &&
          plan_->request.facing_guard_tasks == g.facing_guard_tasks;
      };
    if (g.operation == g.PLAN) {
      const auto nominal_remaining = [&] {return remaining() + g.nominal_budget;};
      if (!std::isfinite(g.budget) || g.budget < 0.0 || !std::isfinite(g.nominal_budget) ||
        g.nominal_budget < 0.0 || (!g.full_trajectory && g.nominal_budget > 0.0) ||
        nominal_remaining() <= 0.0) {
        throw std::runtime_error("Cartesian planning budget exhausted");
      }
      checked_.reset();
      const auto simulation = StpikCheckIO::read_options(node_.get());
      if (facing && g.full_trajectory && g.preparation_id) {
        if (!matches()) {throw std::runtime_error("Unknown facing posture proposal");}
        if (simulation.configuration_key() != plan_->simulation.configuration_key()) {
          throw std::runtime_error("Planning parameters changed since the facing posture proposal");
        }
      } else {
        plan_.reset();
        nominal_.reset();
        auto options = settings();
        if (g.baseline_failed && g.baseline_validation_id) {
          throw std::runtime_error("A rejected baseline cannot have a validation token");
        }
        auto baseline_goal = nominal_tracking_goal(g, NominalPlan());
        baseline_goal.validation_id = g.baseline_validation_id;
        auto baseline = checker_.planning_seed(baseline_goal, simulation);
        if (g.baseline_validation_id && !baseline) {
          throw std::runtime_error("Planning snapshot for the geometric path is unavailable");
        }
        auto snapshot = baseline ? std::move(baseline->snapshot) : capture();
        options.budget = std::max(0.0, remaining());
        // The search returns its incumbent when its budget ends. Only a canceled
        // action should discard that result.
        plan_ = optimize_posture(std::move(snapshot), g, simulation, options, canceled,
          [&](unsigned n) {feedback("Screening null-space posture", n);}, baseline ? &baseline->report : nullptr,
          baseline ? std::move(baseline->trace) : StpikTrace{});
        plan_->summary.preparation_id =
          static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
      }
      const auto & p = *plan_;
      r->proposal = p.summary;
      r->initial_posture = p.summary;
      if (facing) {
        const auto transition = facing_posture_check_goal(p);
        r->transition_joints = transition.transition_joints;
        r->transition_base = transition.transition_base;
      }
      const auto nominal_kept = [&](const std::string & reason) {
          if (!facing && r->proposal.level.empty() && !r->proposal.kept_reason.empty()) {
            r->proposal.kept_reason += " | " + reason;
          } else {
            r->proposal.kept_reason = reason;
          }
        };
      if (g.full_trajectory && nominal_remaining() > 0.0) {
        try {
          auto options = nominal_settings();
          options.budget = std::max(0.0, nominal_remaining());
          auto nominal = optimize_nominal_trajectory(p, options, canceled,
            [&](const std::string & stage) {
              RCLCPP_INFO(node_->get_logger(), "WT %s", stage.c_str());
              feedback(stage);
            });
          r->proposal.prevention_task_ids = nominal.prevention_task_ids;
          r->proposal.prevention_before = nominal.prevention_before;
          r->proposal.prevention_after = nominal.prevention_after;
          r->proposal.planned_stage1_activation = nominal.planned_activation;
          r->proposal.incumbent_stage1_activation = nominal.incumbent_activation;
          r->proposal.activation_tie_tolerance = options.activation_tie_tolerance;
          r->proposal.nominal_selection_reason = nominal.selection_reason;
          r->proposal.nominal_seed = nominal.seed;
          r->proposal.nominal_relaxation_step = nominal.relaxation_step;
          r->proposal.nominal_path_band_fraction = nominal.path_band_fraction;
          r->proposal.nominal_hold_band = nominal.hold_band;
          r->proposal.nominal_seed_seconds = nominal.seed_seconds;
          r->proposal.nominal_sqp_seconds = nominal.sqp_seconds;
          r->proposal.nominal_validation_seconds = nominal.validation_seconds;
          if (!nominal.joints.points.empty()) {
            PosturePlan transition;
            transition.snapshot = p.snapshot;
            transition.request = p.request;
            transition.options = p.options;
            transition.simulation = p.simulation;
            set_posture_path(transition, nominal.start_path);
            describe_posture(transition);
            r->proposal.configuration = transition.summary.configuration;
            r->proposal.transition_movement_cost = transition_movement_cost(transition);
            auto same_start = p.options;
            same_start.position_tolerance = same_start.orientation_tolerance =
              same_start.joint_tolerance = p.simulation.numerical_tolerance;
            if (!posture_reached(transition.target, p.target, same_start))
            {
              r->proposal.start_posture_source = transition.move ? "wt_free_start" : "measured";
            }
            if (facing) {
              const auto check = facing_posture_check_goal(transition);
              r->transition_joints = check.transition_joints;
              r->transition_base = check.transition_base;
            }
            r->proposal.incumbent_task_costs = p.summary.task_costs;
            sura_manipulation_actions::copyStpikMetrics(nominal.validation, r->proposal);
            r->proposal.level = "wt";
            r->proposal.kept_reason.clear();
            fill_nominal(nominal, *r);
            nominal_ = std::move(nominal);
          } else {
            nominal_kept(nominal.kept_reason);
          }
        } catch (const std::runtime_error & error) {
          nominal_kept(error.what());
        }
      } else if (g.full_trajectory) {
        nominal_kept("Planning budget exhausted before nominal refinement");
      }
    } else {
      if (facing || !g.preparation_id || !matches() || (g.full_trajectory && !nominal_)) {
        throw std::runtime_error("Unknown posture proposal");
      }
      r->proposal = plan_->summary;
      if (g.operation == g.RECHECK) {
        checked_.reset();
        auto actual = capture();
        auto plan = *plan_;
        {
          std::scoped_lock lock(mutex_);
          std::string reason;
          if (!StpikTaskAccess::compatible(plan.snapshot, state_, *model_, backend_.get(),
              solver_, manager_.tasks(), plan.simulation, reason))
          {throw std::runtime_error("Obsolete posture proposal: " + reason);}
        }
        const auto origin = plan.snapshot.initial_state;
        plan.snapshot = std::move(actual);
        set_posture_path(plan, g.full_trajectory ? nominal_->start_path : std::move(plan.path));
        if (plan.move) {plan.path.front() = plan.snapshot.initial_state;}
        const auto goal = g.full_trajectory ? nominal_tracking_goal(plan.request, *nominal_) :
          posture_tracking_goal(plan.request);
        const auto report = recheck_posture(plan, [&] {return canceled() || remaining() <= 0.0;}, &origin, &goal);
        if (report.outcome != report.SUCCESS) {
          throw std::runtime_error(report.code + ": " + report.message);
        }
        checked_ = std::move(plan);
        checked_nominal_ = g.full_trajectory;
      } else {
        r->preflight_rejected = true;
        if (!checked_ || checked_nominal_ != g.full_trajectory) {
          throw std::runtime_error("Posture proposal needs preflight validation");
        }
        auto plan = std::move(*checked_);
        checked_.reset();
        apply(plan, canceled, *r);
      }
    }
    r->success = true; r->message = "Posture preparation complete";
  } catch (const std::exception & e) {
    r->success = false;
    r->message = e.what();
  }
  if (canceled()) {r->success = false; r->message = "Posture preparation interrupted";}
  busy_ = false;
  try {
    if (h->is_canceling()) {h->canceled(r);}
    else if (r->success) {h->succeed(r);}
    else {h->abort(r);}
  } catch (const std::exception & error) {
    RCLCPP_DEBUG(node_->get_logger(), "Posture action result delivery failed: %s", error.what());
  }
}
void PostureAction::apply(PosturePlan & p, const StpikCheck::Canceled & canceled, Preparation::Result & result)
{
  if (p.simulation.configuration_key() != StpikCheckIO::read_options(node_.get()).configuration_key()) {
    throw std::runtime_error("STPIK settings changed after posture planning");
  }
  std::unique_lock<std::mutex> lock(mutex_);
  std::string error;
  if (canceled() || !ready_() || coordinator_.owns_tasks() ||
    !StpikTaskAccess::compatible(p.snapshot, state_, *model_, backend_.get(), solver_,
      manager_.tasks(), p.simulation, error))
  {throw std::runtime_error("Controller changed after posture preflight: " + error);}
  const bool needs_transition = needs_posture_transition(p);
  if (p.move && !needs_transition && !posture_reached(state_, p.target, p.options)) {
    throw std::runtime_error("Posture changed after validation of the continuation");
  }
  if (needs_transition && !coordinator_.reserve_posture(p.request.task_id)) {
    throw std::runtime_error("Controller busy");
  }
  result.preflight_rejected = false;
  if (!needs_transition) {return;}
  const auto wall_start = std::chrono::steady_clock::now();
  auto settle_start = wall_start;
  bool settling = false;
  const auto measure = [&] {
      const auto wall_end = std::chrono::steady_clock::now();
      result.proposal.transition_motion_seconds = std::chrono::duration<double>(
        (settling ? settle_start : wall_end) - wall_start).count();
      if (settling) {
        result.proposal.transition_settle_seconds = std::chrono::duration<double>(wall_end - settle_start).count();
      }
    };
  try {
    const auto tasks = manager_.tasks();
    auto validate_tasks = validate_posture_hierarchy(
      tasks, posture_boundary(tasks, p.request.task_id),
      p.simulation.numerical_tolerance, p.options.equality_tolerance);
    const auto commands = prepare_tasks(tasks, *model_, p.request);
    PostureReferenceWorkspace workspace(state_.joint_positions.size());
    posture_path_reference(commands, p, 0.0, workspace);
    std::vector<TaskComputation> initial(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {tasks[i]->prepare_computation(initial[i]);}
    backend_->update(state_);
    TaskManager::update_tasks_into(tasks, initial, state_, *backend_);
    validate_tasks(initial);
    TaskBase * pose_task = nullptr;
    for (const auto & task : tasks) {if (task->id() == p.request.task_id) {pose_task = task.get(); break;}}
    if (!pose_task) {throw std::runtime_error("Pose task unavailable during posture application");}
    const auto start = state_;
    int64_t previous = start.ros_time_ns;
    while (true) {
      if (canceled() || !ready_() || !coordinator_.posture_reserved() ||
        manager_.arm_motion_stopped())
      {
        throw std::runtime_error("Posture movement interrupted");
      }
      if (state_.ros_time_ns < previous) {throw std::runtime_error("ROS clock moved backwards");}
      previous = state_.ros_time_ns;
      double time = (previous - start.ros_time_ns) * 1e-9;
      // With an offset on the pose task, the preparation request is expressed for the controlled point.
      auto tip = pose_math::compute_tip_state(*backend_, state_, p.request.tip_frame,
          pose_task);
      if (!tip_within(tip.pose, p.request, *pose_task, p.simulation.numerical_tolerance)) {
        throw std::runtime_error("Tool moved outside preparation tolerance");
      }
      StpikAction::Result safety;
      for (const auto & task:tasks) {
        if (!StpikTaskAccess::safety(*task, state_, p.simulation.numerical_tolerance, safety)) {
          throw std::runtime_error(safety.code + ": " + (safety.message.empty() ?
            "Safety constraint violated: " + safety.task_id + "/" + safety.constraint : safety.message));
        }
      }
      try {
        if (time > 0.0) {validate_tasks(manager_.computations());}
      } catch (const std::runtime_error & error) {
        throw std::runtime_error(
                "Posture application at t=" + std::to_string(time) + " s: " + error.what());
      }
      posture_path_reference(commands, p, time, workspace);
      if (time >= p.options.duration) {
        if (!settling) {settle_start = std::chrono::steady_clock::now(); settling = true;}
        if (posture_reached(state_, p.target, p.options)) {break;}
        if (time >= p.options.duration + p.options.settle) {
          throw std::runtime_error("Posture settling timeout");
        }
      }
      lock.unlock();
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      lock.lock();
    }
  } catch (...) {
    measure();
    if (coordinator_.posture_reserved()) {coordinator_.release(state_, *backend_, error);}
    throw;
  }
  measure();
  coordinator_.release(state_, *backend_, error, true);
}
}
