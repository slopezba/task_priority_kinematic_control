#include "task_priority_kinematic_control/core/posture_action.hpp"
#include "task_priority_kinematic_control/core/stpik_check_io.hpp"
#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include <cmath>
#include <limits>

namespace task_priority_kinematic_control
{
PostureAction::PostureAction(
  rclcpp_lifecycle::LifecycleNode::SharedPtr node, std::mutex & mutex,
  WholeBodyState & state, std::shared_ptr<WholeBodyModel> & model, KinematicsBackendPtr & backend,
  HierarchySolver & solver, TaskManager & manager, CartesianTrajectoryCoordinator & coordinator,
  std::function<bool()> ready)
: node_(node), mutex_(mutex), state_(state), model_(model), backend_(backend), solver_(solver),
  manager_(manager), coordinator_(coordinator), ready_(std::move(ready))
{
  for (const auto & pair:std::vector<std::pair<std::string, double>>{
      {"budget", 30}, {"radius", 0.15}, {"duration", 6}, {"settle", 4},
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
  for (const auto & pair:std::vector<std::pair<std::string, double>>{
      {"budget", 30}, {"knot_dt", 0.25}, {"max_knots", 60}, {"iterations", 8},
      {"trust_position", 0.08}, {"trust_angle", 0.15}, {"trust_joint", 0.3},
      {"equality_tolerance", 0.02}, {"velocity_fraction", 0.8},
      {"minimum_step", 0.001}, {"constraint_weight", 100.0}, {"regularization", 1e-4}})
  {
    auto name = "posture.nominal." + pair.first;
    if (!node_->has_parameter(name)) {node_->declare_parameter(name, pair.second);}
  }
  server_ = rclcpp_action::create_server<Preparation>(
    node_, "task_priority/prepare_cartesian_posture",
    [this](const auto &, std::shared_ptr<const Preparation::Goal> g) {
      bool idle = false;
      if (g->operation > g->APPLY || !busy_.compare_exchange_strong(idle, true)) {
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
  options.budget = value("budget", true);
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
  return options;
}
NominalOptions PostureAction::nominal_settings() const
{
  const auto value = [this](const char * name) {
      return node_->get_parameter(std::string("posture.nominal.") + name).as_double();
    };
  NominalOptions options;
  options.budget = value("budget"); options.knot_dt = value("knot_dt");
  options.max_knots = value("max_knots"); options.iterations = value("iterations");
  options.trust_position = value("trust_position"); options.trust_angle = value("trust_angle");
  options.trust_joint = value("trust_joint");
  options.equality_tolerance = value("equality_tolerance");
  options.velocity_fraction = value("velocity_fraction");
  options.minimum_step = value("minimum_step");
  options.constraint_weight = value("constraint_weight");
  options.regularization = value("regularization");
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
    const auto refine = [&](const PosturePlan & p, const StpikSnapshot & snapshot, const WholeBodyState & origin) {
        try {
          auto nominal = optimize_nominal_trajectory(snapshot, g, p.simulation, nominal_settings(),
            canceled, [&](const std::string & stage) {feedback(stage);}, &origin);
          if (!nominal.joints.points.empty() && nominal.cost <= r->proposal.cost) {
            summarize_rollout(nominal.validation, r->proposal);
            r->proposal.level = "wt";
            fill_nominal(nominal, *r);
            return std::optional<NominalPlan>(std::move(nominal));
          }
          r->proposal.fallback_reason = nominal.fallback_reason.empty() ?
            "Nominal cost exceeded the initial-posture rollout cost" : nominal.fallback_reason;
        } catch (const std::runtime_error & error) {
          r->proposal.fallback_reason = error.what();
        }
        return std::optional<NominalPlan>();
      };
    if (g.operation == g.PLAN) {
      if (facing && g.full_trajectory && g.preparation_id) {
        if (!plan_ || plan_->summary.preparation_id != g.preparation_id ||
          plan_->request.facing_path.points.empty() || plan_->request.task_id != g.task_id ||
          plan_->request.facing_tasks != g.facing_tasks ||
          plan_->request.facing_guard_tasks != g.facing_guard_tasks)
        {throw std::runtime_error("Unknown or expired facing posture proposal");}
        {
          std::scoped_lock lock(mutex_);
          std::string error;
          if (!ready_() || coordinator_.owns_tasks() ||
            !StpikTaskAccess::compatible(plan_->snapshot, state_, *model_, backend_.get(), solver_,
              manager_.tasks(), plan_->simulation, error))
          {throw std::runtime_error("Obsolete facing posture proposal: " + error);}
        }
        r->proposal = plan_->summary;
        refine(*plan_, posture_snapshot(*plan_), plan_->snapshot.initial_state);
      } else {
        plan_.reset();
        nominal_.reset();
        StpikSnapshot snapshot;
        {
          std::scoped_lock lock(mutex_);
          if (!ready_() || coordinator_.owns_tasks()) {
            throw std::runtime_error("Controller unavailable or reserved");
          }
          snapshot = StpikTaskAccess::capture(state_, model_, backend_, solver_, manager_.tasks(), {}, request_time);
        }
        auto p = optimize_posture(std::move(snapshot), g, StpikCheckIO::read_options(node_.get()),
          settings(), canceled, [&](unsigned n) {feedback("Evaluating null-space posture", n);});
        p.summary.preparation_id =
          static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        r->proposal = p.summary;
        if (facing) {
          const auto transition = facing_posture_check_goal(p);
          r->transition_joints = transition.nominal_joints;
          r->transition_base = transition.nominal_base;
          r->transition_task_tolerance = p.options.nullspace_tolerance;
        }
        if (g.full_trajectory) {
          nominal_ = refine(p, posture_snapshot(p), p.snapshot.initial_state);
        }
        plan_ = std::move(p);
      }
    } else {
      if (!plan_ || facing || !g.preparation_id ||
        plan_->summary.preparation_id != g.preparation_id ||
        g.trajectory != plan_->request.trajectory || g.task_id != plan_->request.task_id ||
        g.tip_frame != plan_->request.tip_frame)
      {throw std::runtime_error("Unknown or expired posture proposal");}
      auto p = std::move(*plan_);
      plan_.reset();
      auto nominal = std::move(nominal_);
      nominal_.reset();
      const auto origin = p.snapshot.initial_state;
      apply(p, canceled, request_time);
      r->proposal = p.summary;
      if (g.full_trajectory && nominal) {
        auto validation = StpikCheck::run(posture_snapshot(p), nominal_tracking_goal(g, *nominal),
          p.simulation, canceled, {}, {}, {}, {}, nullptr, &origin);
        if (validation.outcome == validation.SUCCESS && validation.cost <= p.summary.cost) {
          nominal->cost = validation.cost;
          summarize_rollout(validation, r->proposal);
          r->proposal.level = "wt";
          fill_nominal(*nominal, *r);
        } else {
          r->proposal.fallback_reason = validation.outcome == validation.SUCCESS ?
            "Nominal cost exceeded the settled posture rollout cost" : validation.code + ": " + validation.message;
        }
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
void PostureAction::apply(
  PosturePlan & p, const StpikCheck::Canceled & canceled,
  std::chrono::steady_clock::time_point request_time)
{
  if (p.simulation.configuration_key() != StpikCheckIO::read_options(node_.get()).configuration_key()) {
    throw std::runtime_error("STPIK settings changed after posture planning");
  }
  std::unique_lock<std::mutex> lock(mutex_);
  std::string error;
  if (canceled() || !ready_() || coordinator_.owns_tasks() ||
    !StpikTaskAccess::compatible(
      p.snapshot, state_, *model_, backend_.get(), solver_,
      manager_.tasks(), p.simulation, error))
  {
    throw std::runtime_error("Obsolete posture proposal: " + error);
  }
  const auto origin = p.snapshot.initial_state;
  p.snapshot = StpikTaskAccess::capture(state_, model_, backend_, solver_, manager_.tasks(), {}, request_time);
  if (!p.snapshot.unavailable_reason.empty()) {
    throw std::runtime_error(p.snapshot.unavailable_reason);
  }
  if (!p.move) {p.target = p.snapshot.initial_state;}
  lock.unlock();
  check_repositioning(p, canceled);
  if (!p.move) {
    summarize_rollout(recheck_posture(p, canceled, &origin), p.summary);
    return;
  }
  lock.lock();
  if (canceled() || !ready_() || coordinator_.owns_tasks() ||
    !StpikTaskAccess::compatible(
      p.snapshot, state_, *model_, backend_.get(), solver_,
      manager_.tasks(), p.simulation, error))
  {
    throw std::runtime_error("Controller changed during posture revalidation: " + error);
  }
  if (!p.move) {return;}
  if (!coordinator_.reserve_posture(p.request.task_id)) {throw std::runtime_error("Controller busy");}
  try {
    const auto tasks = manager_.tasks();
    auto validate_tasks = validate_posture_hierarchy(
      tasks, p.request.task_id, p.simulation.numerical_tolerance, p.options.equality_tolerance);
    validate_tasks(manager_.computations());
    const auto commands = prepare_tasks(tasks, *model_, p.request);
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
        validate_tasks(manager_.computations());
      } catch (const std::runtime_error & error) {
        throw std::runtime_error(
                "Posture application at t=" + std::to_string(time) + " s: " + error.what());
      }
      posture_path_reference(commands, p, time);
      if (time >= p.options.duration + p.options.settle) {
        if (!posture_reached(state_, p.target, p.options)) {
          throw std::runtime_error("Posture settling timeout");
        }
        break;
      }
      lock.unlock();
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      lock.lock();
    }
  } catch (...) {
    if (coordinator_.posture_reserved()) {coordinator_.release(state_, *backend_, error);}
    throw;
  }
  coordinator_.release(state_, *backend_, error, true);
  // The real plant can settle anywhere inside the goal tolerances. Check the path
  // once more from that measured configuration with the STPIK hierarchy.
  p.snapshot = StpikTaskAccess::capture(state_, model_, backend_, solver_, manager_.tasks());
  if (!p.snapshot.unavailable_reason.empty()) {throw std::runtime_error(p.snapshot.unavailable_reason);}
  p.target = state_;
  p.move = false;
  lock.unlock();
  summarize_rollout(recheck_posture(p, canceled, &origin), p.summary);
}
}
