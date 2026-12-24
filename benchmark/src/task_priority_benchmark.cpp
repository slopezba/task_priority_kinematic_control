// Runs the task priority controller over a fixed, repeatable motion and records, per control
// cycle, how long it takes, how many times it asks for memory and which command it computes.
//
//   --mode library     kinematics, tasks and solver called one by one, timed separately
//   --mode controller  the real TaskPriorityController::update(), including publishing
//   --scenario pose    configuration file as it is
//   --scenario facing  the facing tasks and the whole-body nominal replace the tool poses
//   --scenario switching  goes from one to the other and back while running
//   --arms 1           only the left arm
//   --null-space M     gram_schmidt, qr, svd or basis, in the versions that offer them
//   --closed-loop      (library) the commands move the robot, which follows a tool path
//   --record           (library) saves the tasks of every cycle, for null_space_study
//   --check            (library) also checks that no task disturbs the ones above it
//
// It uses only interfaces that exist in every version, so versions can be compared.
#include "task_priority_kinematic_control/core/hierarchy_solver.hpp"
#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "task_priority_kinematic_control/core/task_manager.hpp"
#include "task_priority_kinematic_control/kinematics/kdl_kinematics_backend.hpp"
#include "task_priority_kinematic_control/msg/controller_output.hpp"
#include "task_priority_kinematic_control/msg/facing_target.hpp"
#include "task_priority_kinematic_control/msg/hierarchy_state.hpp"
#include "task_priority_kinematic_control/msg/task_state.hpp"
#include "task_priority_kinematic_control/srv/set_task_enabled.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"

#include <controller_interface/controller_interface.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sura_msgs/msg/navigator.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <thread>

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>

// Count the memory requests of the measured thread, whoever makes them (Eigen, std, DDS).
static thread_local uint64_t allocations = 0;
extern "C" {
void * __libc_malloc(size_t);
void * __libc_calloc(size_t, size_t);
void * __libc_realloc(void *, size_t);
void * __libc_memalign(size_t, size_t);
void * malloc(size_t size) {++allocations; return __libc_malloc(size);}
void * calloc(size_t n, size_t size) {++allocations; return __libc_calloc(n, size);}
void * realloc(void * p, size_t size) {++allocations; return __libc_realloc(p, size);}
void * aligned_alloc(size_t a, size_t size) {++allocations; return __libc_memalign(a, size);}
int posix_memalign(void ** out, size_t a, size_t size)
{++allocations; *out = __libc_memalign(a, size); return *out ? 0 : 12;}
}

namespace tp = task_priority_kinematic_control;
using SteadyClock = std::chrono::steady_clock;

struct Options
{
  std::string mode = "library", scenario = "pose", urdf, config, output;
  int cycles = 5000, warmup = 500, cpu = -1, fifo = 0;
  double rate = 0.0;  // Hz; 0 runs the cycles back to back
  bool subscribers = false, closed_loop = false, check = false, record = false;
  int arms = 2;
  std::string null_space;
};

Options parse(int argc, char ** argv)
{
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--ros-args") {break;}
    if (key == "--subscribers") {o.subscribers = true; continue;}
    if (key == "--closed-loop") {o.closed_loop = true; continue;}
    if (key == "--check") {o.check = true; continue;}
    if (key == "--record") {o.record = true; continue;}
    if (i + 1 >= argc) {throw std::invalid_argument("missing value for " + key);}
    const std::string value = argv[++i];
    if (key == "--mode") {o.mode = value;}
    else if (key == "--scenario") {o.scenario = value;}
    else if (key == "--urdf") {o.urdf = value;}
    else if (key == "--config") {o.config = value;}
    else if (key == "--output") {o.output = value;}
    else if (key == "--cycles") {o.cycles = std::stoi(value);}
    else if (key == "--warmup") {o.warmup = std::stoi(value);}
    else if (key == "--cpu") {o.cpu = std::stoi(value);}
    else if (key == "--fifo") {o.fifo = std::stoi(value);}
    else if (key == "--rate") {o.rate = std::stod(value);}
    else if (key == "--arms") {o.arms = std::stoi(value);}
    else if (key == "--null-space") {o.null_space = value;}
    else {throw std::invalid_argument("unknown option " + key);}
  }
  if (o.arms != 1 && o.arms != 2) {throw std::invalid_argument("--arms is 1 or 2");}
  if (o.arms == 1 && o.scenario == "facing") {throw std::invalid_argument("facing needs two arms");}
  return o;
}

// The older versions have a single method.
template<class Solver>
auto set_null_space(Solver & solver, const std::string & name, int) -> decltype(solver.null_space_method(), void())
{
  auto method = solver.null_space_method();
  if (!parse_null_space_method(name, method)) {throw std::invalid_argument("unknown null space method " + name);}
  solver.set_null_space_method(method);
}
template<class Solver>
void set_null_space(Solver &, const std::string &, long)
{throw std::invalid_argument("this version has a single null space method");}

// Leaves out the right arm: its joints and, in the values given per degree of freedom, its part.
// The tasks and collision capsules that need it go too, as in a robot without it.
template<class Node>
void keep_left_arm(Node & node)
{
  const auto left = node.get_parameter("left_arm_joints").as_string_array().size();
  const auto shorten = [&](const std::string & name, size_t size) {
      auto values = node.get_parameter(name).as_double_array();
      values.resize(size);
      node.set_parameter({name, values});
    };
  const auto dofs = node.get_parameter("active_base_dofs").as_integer_array().size() + left;
  shorten("dof_weights", dofs);
  shorten("velocity_limits", dofs);
  shorten("tasks.joint_limits.lower_limits", left);
  shorten("tasks.joint_limits.upper_limits", left);
  node.set_parameter({"right_arm_joints", std::vector<std::string>{}});
  for (const auto & id : {"right_pose", "right_arm_nominal"}) {
    node.set_parameter({"tasks." + std::string(id) + ".enabled", false});
  }
  shorten("tasks.robot_nominal.gain", 6 + left);
  auto activation = node.get_parameter("tasks.robot_nominal.activation").as_integer_array();
  activation.resize(6 + left);
  node.set_parameter({"tasks.robot_nominal.activation", activation});
  node.set_parameter({"tasks.robot_nominal.sync_tasks", std::vector<std::string>{"left_arm_nominal"}});
  const std::string collision = "tasks.self_collision_avoidance.";
  using Names = std::vector<std::string>;
  for (const auto & capsule : {"alpha_right_proximal", "alpha_right_distal"}) {
    for (const auto & field : {"start_frame", "end_frame", "radius"}) {
      node.undeclare_parameter(collision + "capsules." + capsule + "." + field);
    }
  }
  node.set_parameter({collision + "capsule_names", Names{"alpha_left_proximal", "alpha_left_distal"}});
  node.set_parameter({collision + "ignored_collision_pairs", Names{"alpha_left_proximal,alpha_left_distal"}});
  node.set_parameter({collision + "planes.body_guard.checked_capsules", Names{"alpha_left_distal"}});
}

// Smooth motion that also visits joint limits and arm-to-arm proximity.
void motion(int cycle, const std::vector<tp::JointMetadata> & joints, bool move_base, tp::WholeBodyState & state)
{
  const double t = 0.01 * cycle;
  const auto n = static_cast<Eigen::Index>(joints.size());
  state.joint_positions.resize(n);
  state.joint_velocities.resize(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    const auto & joint = joints[static_cast<size_t>(i)];
    const bool bounded = std::isfinite(joint.lower) && std::isfinite(joint.upper);
    const double low = bounded ? joint.lower : -3.0, high = bounded ? joint.upper : 3.0;
    const double w = 0.35 + 0.11 * static_cast<double>(i), phase = 0.7 * static_cast<double>(i);
    const double amplitude = 0.49 * (high - low);
    state.joint_positions(i) = 0.5 * (low + high) + amplitude * std::sin(w * t + phase);
    state.joint_velocities(i) = amplitude * w * std::cos(w * t + phase);
  }
  const double b = move_base ? t : 0.0;
  state.base_position = {0.5 * std::sin(0.2 * b), 0.4 * std::cos(0.17 * b), 1.0 + 0.2 * std::sin(0.13 * b)};
  state.base_rpy = {0.1 * std::sin(0.3 * b), 0.12 * std::sin(0.23 * b + 0.4), 1.2 * std::sin(0.1 * b)};
  state.navigation_valid = state.joints_valid = true;
  state.ros_time_ns = 1'000'000'000LL + static_cast<int64_t>(cycle) * 10'000'000LL;
  state.ros_time_valid = true;
}

struct Recorder
{
  std::vector<std::string> names;
  std::vector<double> times;       // us, row-major
  std::vector<uint64_t> counts;    // memory requests, row-major
  std::vector<double> commands;
  size_t width = 0;

  rusage begin{}, end{};
  timespec thread_begin{}, thread_end{};
  SteadyClock::time_point wall_begin, wall_end;

  void start()
  {
    wall_begin = SteadyClock::now();
    getrusage(RUSAGE_SELF, &begin);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &thread_begin);
  }
  void finish()
  {
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &thread_end);
    getrusage(RUSAGE_SELF, &end);
    wall_end = SteadyClock::now();
  }
  // CPU of the measured thread and of the whole process, and its largest memory.
  void write_usage(const std::string & prefix) const
  {
    const auto seconds = [](const auto & t) {return static_cast<double>(t.tv_sec) + 1e-6 * static_cast<double>(t.tv_usec);};
    const double wall = std::chrono::duration<double>(wall_end - wall_begin).count();
    std::ofstream(prefix + "_usage.json") << "{\"wall_s\": " << wall
      << ", \"thread_cpu_percent\": " << 100.0 / wall * (static_cast<double>(thread_end.tv_sec - thread_begin.tv_sec) +
      1e-9 * static_cast<double>(thread_end.tv_nsec - thread_begin.tv_nsec))
      << ", \"process_cpu_percent\": " << 100.0 / wall * (seconds(end.ru_utime) + seconds(end.ru_stime) -
      seconds(begin.ru_utime) - seconds(begin.ru_stime))
      << ", \"page_faults\": " << end.ru_minflt + end.ru_majflt - begin.ru_minflt - begin.ru_majflt
      << ", \"max_memory_kb\": " << end.ru_maxrss << "}\n";
  }

  void write(const std::string & prefix) const
  {
    write_usage(prefix);
    std::ofstream csv(prefix + "_cycles.csv");
    for (const auto & name : names) {csv << name << "_us," << name << "_allocs,";}
    csv << "cycle\n";
    for (size_t row = 0; row * names.size() < times.size(); ++row) {
      for (size_t c = 0; c < names.size(); ++c) {
        csv << times[row * names.size() + c] << ',' << counts[row * names.size() + c] << ',';
      }
      csv << row << '\n';
    }
    std::ofstream out(prefix + "_commands.bin", std::ios::binary);
    const uint64_t columns = width;
    out.write(reinterpret_cast<const char *>(&columns), sizeof(columns));
    out.write(reinterpret_cast<const char *>(commands.data()),
      static_cast<std::streamsize>(commands.size() * sizeof(double)));
  }
};

void configure_thread(const Options & o)
{
  if (o.cpu >= 0) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(o.cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) {std::cerr << "cannot set the CPU\n";}
  }
  if (o.fifo > 0) {
    sched_param p{}; p.sched_priority = o.fifo;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &p)) {std::cerr << "cannot use SCHED_FIFO\n";}
    if (mlockall(MCL_CURRENT | MCL_FUTURE)) {std::cerr << "cannot lock memory\n";}
  }
}

tp::msg::FacingTarget facing_target()
{
  tp::msg::FacingTarget target;
  target.left_pointing_axis.x = 1.0;
  target.right_pointing_axis.x = 1.0;
  target.roll_angle = 0.0;
  target.distance = 0.3;
  return target;
}

const std::vector<std::string> kFacing{
  "Facing_max_distance", "Facing_pointing", "Facing_roll", "Facing_distance"};

// As in a bimanual approach: the facing tasks replace the tool poses and arm postures.
const std::vector<std::string> kReplaced{"left_pose", "right_pose", "left_arm_nominal", "right_arm_nominal", "base_yaw"};

// Cycles between two changes of the active tasks in the switching scenario.
constexpr int kSwitchCycles = 100;
bool facing_phase(const Options & o, int cycle)
{return o.scenario == "facing" || (o.scenario == "switching" && cycle / kSwitchCycles % 2 == 1);}

void activate_tasks(tp::TaskManager & manager, bool facing, int arms)
{
  std::string message;
  const auto enable = [&](const std::string & id, bool value) {
      if (!manager.set_task_enabled(id, value, message)) {throw std::runtime_error(id + ": " + message);}
    };
  if (arms == 1) {
    for (const auto & id : {"left_pose", "base_yaw"}) {enable(id, !facing);}
    return;
  }
  for (const auto & id : kFacing) {
    enable(id, facing);
    if (facing && !manager.set_task_facing_target(id, facing_target(), message)) {
      throw std::runtime_error(id + ": " + message);
    }
  }
  for (const auto & id : kReplaced) {enable(id, !facing);}
}

// Largest change that the tasks of lower priority make to the velocity of a task, in its own
// units, before the velocity limits. Zero means a strict hierarchy.
double interference(tp::HierarchySolver solver, const std::vector<tp::TaskComputation> & tasks)
{
  solver.set_velocity_limits(Eigen::VectorXd::Constant(solver.velocity_limits().size(), 1e9));
  const Eigen::VectorXd all = solver.solve(tasks).generalized_velocity;
  std::vector<tp::TaskComputation> above;
  double largest = 0.0;
  for (const auto & task : tasks) {
    above.push_back(task);
    if (!task.active || !task.jacobian.rows()) {continue;}
    const Eigen::VectorXd own = solver.solve(above).generalized_velocity;
    largest = std::max(largest, (task.jacobian * (all - own)).cwiseAbs().maxCoeff());
  }
  return largest;
}

int run_library(const Options & o, const std::string & urdf)
{
  auto node = std::make_shared<rclcpp::Node>("task_priority_controller", rclcpp::NodeOptions()
    .allow_undeclared_parameters(true).automatically_declare_parameters_from_overrides(true));
  const auto strings = [&](const char * n) -> std::vector<std::string> {return node->get_parameter(n).as_string_array();};
  if (o.arms == 1) {keep_left_arm(*node);}
  std::vector<int> axes;
  const std::vector<int64_t> axis_values = node->get_parameter("active_base_dofs").as_integer_array();
  for (auto v : axis_values) {axes.push_back(static_cast<int>(v));}
  auto model = std::make_shared<tp::WholeBodyModel>();
  model->configure(node->get_parameter("world_frame").as_string(), node->get_parameter("base_frame").as_string(),
    node->get_parameter("left_tip_frame").as_string(), node->get_parameter("right_tip_frame").as_string(),
    strings("left_arm_joints"), strings("right_arm_joints"), axes);
  auto backend = std::make_shared<tp::KDLKinematicsBackend>();
  backend->configure(*model, urdf, node->get_logger());
  tp::WholeBodyState state;
  motion(0, backend->joint_metadata(), true, state);
  backend->update(state);

  tp::HierarchySolver solver;
  solver.configure(model->total_dofs());
  const auto method = node->get_parameter("solver_method").as_string();
  solver.set_method(method == "pinv" ? tp::SolverMethod::kPinv :
    method == "svd" ? tp::SolverMethod::kSvd : tp::SolverMethod::kDls);
  solver.set_damping(node->get_parameter("dls_lambda").as_double());
  const auto vec = [&](const char * n) {
      const std::vector<double> v = node->get_parameter(n).as_double_array();
      return Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size())));
    };
  solver.set_weights(vec("dof_weights"));
  solver.set_velocity_limits(vec("velocity_limits"));
  if (!o.null_space.empty()) {set_null_space(solver, o.null_space, 0);}

  // Simulated clock: timeouts depend on the cycle, not on the speed of the computer.
  const auto start = SteadyClock::now();
  int cycle = 0;
  tp::TaskContext context;
  context.model = model;
  context.backend = backend;
  context.clock = node->get_clock();
  const double step = o.rate > 0 ? 1.0 / o.rate : 0.01;
  const auto step_ns = std::chrono::nanoseconds(static_cast<int64_t>(std::llround(1e9 * step)));
  context.steady_now = [&] {return start + step_ns * cycle;};
  tp::TaskManager manager(node->get_node_parameters_interface(), node->get_logger());
  manager.configure(context);
  std::string message;
  std::shared_ptr<tp::RobotNominalTask> nominal;
  if (o.arms == 2) {nominal = tp::find_robot_nominal_task(manager.tasks());}
  bool facing = facing_phase(o, 0);
  if (facing) {activate_tasks(manager, true, o.arms);}

  // Closed loop: each tool draws a smooth 5 cm path around its first pose, seen from a robot that
  // moves as commanded. The path is fixed in time, so the rate only changes how often it is sampled.
  std::vector<std::pair<std::string, Eigen::Isometry3d>> tools;
  std::vector<double> tracking;
  if (o.closed_loop) {
    state.base_position = {0.0, 0.0, 1.0};
    state.base_rpy.setZero();
    for (Eigen::Index i = 0; i < state.joint_positions.size(); ++i) {
      state.joint_positions(i) = std::array<double, 4>{1.2, 1.2, 1.0, 3.0}[static_cast<size_t>(i % 4)];
    }
    state.joint_velocities.setZero();
    backend->update(state);
    for (const auto & side : o.arms == 2 ? std::vector<std::string>{"left", "right"} : std::vector<std::string>{"left"}) {
      tp::FrameState tool;
      if (!backend->read_frame_state(node->get_parameter(side + "_tip_frame").as_string(), tool)) {
        throw std::runtime_error("no tool frame");
      }
      tools.emplace_back(side + "_pose", tool.pose);
      if (!manager.set_task_tracking_option(side + "_pose", "auto_update_target_pose",
        rclcpp::Parameter("auto_update_target_pose", false), message)) {throw std::runtime_error(message);}
    }
  }
  const auto path = [&](size_t tool, double t) {
      Eigen::Isometry3d pose = tools[tool].second;
      const double side = tool ? -1.0 : 1.0, ramp = 1.0 - std::exp(-t * t);
      pose.translation() += 0.05 * ramp * Eigen::Vector3d(
        std::sin(0.6 * t), side * (1.0 - std::cos(0.6 * t)), 0.5 * std::sin(1.2 * t));
      return pose;
    };

  Recorder record;
  record.names = {"kinematics", "tasks", "solver", "total"};
  record.width = model->total_dofs();
  record.times.reserve(4 * o.cycles); record.counts.reserve(4 * o.cycles);
  record.commands.reserve(record.width * o.cycles);
  configure_thread(o);
  const auto us = [](auto a, auto b) {return std::chrono::duration<double, std::micro>(b - a).count();};
  std::vector<double> disturbance;
  std::ofstream recorded;
  const auto save = [&](double value) {recorded.write(reinterpret_cast<const char *>(&value), sizeof(value));};
  if (o.record) {
    recorded.open(o.output + "_tasks.bin", std::ios::binary);
    save(static_cast<double>(model->total_dofs()));
    for (double x : vec("dof_weights")) {save(x);}
    for (double x : vec("velocity_limits")) {save(x);}
    std::ofstream names(o.output + "_tasks.csv");
    names << "task,id\n";
    for (size_t i = 0; i < manager.tasks().size(); ++i) {names << i << ',' << manager.tasks()[i]->id() << '\n';}
  }
  record.start();
  for (; cycle < o.warmup + o.cycles; ++cycle) {
    const double t = step * cycle;
    if (o.closed_loop) {
      state.ros_time_ns = 1'000'000'000LL + cycle * step_ns.count();
      for (size_t i = 0; i < tools.size(); ++i) {
        const auto pose = path(i, t);
        const Eigen::Quaterniond q(pose.rotation());
        geometry_msgs::msg::PoseStamped goal;
        goal.header.frame_id = model->world_frame();
        goal.pose.position.x = pose.translation().x();
        goal.pose.position.y = pose.translation().y();
        goal.pose.position.z = pose.translation().z();
        goal.pose.orientation.x = q.x(); goal.pose.orientation.y = q.y();
        goal.pose.orientation.z = q.z(); goal.pose.orientation.w = q.w();
        if (!manager.set_task_pose_goal(tools[i].first, goal, message)) {throw std::runtime_error(message);}
      }
    } else {
      motion(cycle, backend->joint_metadata(), true, state);
    }
    if (facing_phase(o, cycle) != facing) {
      facing = !facing;
      activate_tasks(manager, facing, o.arms);
    }
    if (nominal && facing) {
      tp::RobotNominalTask::Coordinates base, rates;
      base << state.base_position + Eigen::Vector3d(0.05, -0.03, 0.02), 0.0, 0.0, state.base_rpy.z() + 0.1;
      rates.setZero();
      const Eigen::VectorXd target = state.joint_positions.array() * 0.9;
      if (!nominal->set_reference(base, rates, target, Eigen::VectorXd::Zero(target.size()), message)) {
        throw std::runtime_error(message);
      }
    }
    const auto c0 = allocations; const auto t0 = SteadyClock::now();
    backend->update(state);
    const auto t1 = SteadyClock::now(); const auto c1 = allocations;
    const auto & tasks = manager.update_all_into(state, *backend);
    const auto t2 = SteadyClock::now(); const auto c2 = allocations;
    auto command = solver.solve(tasks);
    const auto t3 = SteadyClock::now(); const auto c3 = allocations;
    if (o.record && cycle >= o.warmup) {
      const auto active = [](const tp::TaskComputation & task) {return task.active && task.jacobian.rows() > 0;};
      save(static_cast<double>(std::count_if(tasks.begin(), tasks.end(), active)));
      for (size_t i = 0; i < tasks.size(); ++i) {
        if (!active(tasks[i])) {continue;}
        save(static_cast<double>(i));
        save(static_cast<double>(tasks[i].jacobian.rows()));
        for (Eigen::Index r = 0; r < tasks[i].jacobian.rows(); ++r) {
          for (Eigen::Index c = 0; c < tasks[i].jacobian.cols(); ++c) {save(tasks[i].jacobian(r, c));}
        }
        for (double x : tasks[i].desired_velocity) {save(x);}
      }
    }
    manager.finalize_command(command, state.ros_time_ns);
    std::array<double, 4> errors{};
    for (size_t i = 0; i < tools.size(); ++i) {
      tp::FrameState tool;
      backend->read_frame_state(node->get_parameter(i ? "right_tip_frame" : "left_tip_frame").as_string(), tool);
      const auto goal = path(i, t);
      errors[2 * i] = 1e3 * (goal.translation() - tool.pose.translation()).norm();
      errors[2 * i + 1] = Eigen::AngleAxisd(goal.rotation().transpose() * tool.pose.rotation()).angle();
    }
    if (o.closed_loop && !tp::integrate_kinematic_state(*model, command.generalized_velocity, step, state)) {
      throw std::runtime_error("the simulated robot diverged");
    }
    if (cycle < o.warmup) {continue;}
    tracking.insert(tracking.end(), errors.begin(), errors.end());
    if (o.check) {disturbance.push_back(interference(solver, tasks));}
    for (double t : {us(t0, t1), us(t1, t2), us(t2, t3), us(t0, t3)}) {record.times.push_back(t);}
    for (uint64_t c : {c1 - c0, c2 - c1, c3 - c2, c3 - c0}) {record.counts.push_back(c);}
    record.commands.insert(record.commands.end(), command.generalized_velocity.data(),
      command.generalized_velocity.data() + command.generalized_velocity.size());
  }
  record.finish();
  record.write(o.output);
  if (o.closed_loop) {
    std::ofstream csv(o.output + "_tracking.csv");
    csv << "left_mm,left_rad,right_mm,right_rad\n";
    for (size_t i = 0; i < tracking.size(); i += 4) {
      csv << tracking[i] << ',' << tracking[i + 1] << ',' << tracking[i + 2] << ',' << tracking[i + 3] << '\n';
    }
  }
  if (o.check) {
    std::ofstream csv(o.output + "_priority.csv");
    csv << "interference\n";
    for (double value : disturbance) {csv << value << '\n';}
  }
  return 0;
}

int run_controller(const Options & o, const std::string & urdf)
{
  pluginlib::ClassLoader<controller_interface::ControllerInterface> loader(
    "controller_interface", "controller_interface::ControllerInterface");
  auto controller = loader.createSharedInstance("task_priority_kinematic_control/TaskPriorityController");
  if (controller->init("task_priority_controller") != controller_interface::return_type::OK) {
    throw std::runtime_error("controller init failed");
  }
  auto node = controller->get_node();
  node->set_parameter({"robot_description", urdf});
  node->set_parameter({"base_command_mode", std::string("interfaces")});
  if (o.arms == 1) {keep_left_arm(*node);}
  if (!o.null_space.empty()) {node->set_parameter({"null_space_method", o.null_space});}
  const bool facing = o.scenario == "facing";
  const bool switching = o.scenario == "switching";
  if (facing) {
    for (const auto & id : kFacing) {node->set_parameter({"tasks." + id + ".enabled", true});}
    for (const auto & id : kReplaced) {node->set_parameter({"tasks." + id + ".enabled", false});}
  }
  const auto require = [](bool ok, const char * what) {if (!ok) {throw std::runtime_error(what);}};
  require(controller->configure().label() == "inactive", "configure failed");

  // Joint limits of the model, only to generate the motion.
  tp::WholeBodyModel model;
  model.configure("world", node->get_parameter("base_frame").as_string(),
    node->get_parameter("left_tip_frame").as_string(), node->get_parameter("right_tip_frame").as_string(),
    node->get_parameter("left_arm_joints").as_string_array(),
    node->get_parameter("right_arm_joints").as_string_array(), {0, 1, 2, 3, 4, 5});
  tp::KDLKinematicsBackend metadata;
  metadata.configure(model, urdf, node->get_logger());

  const auto command_names = controller->command_interface_configuration().names;
  const auto state_names = controller->state_interface_configuration().names;
  std::vector<double> command_values(command_names.size(), 0.0), state_values(state_names.size(), 0.0);
  std::vector<hardware_interface::CommandInterface> commands;
  std::vector<hardware_interface::StateInterface> states;
  commands.reserve(command_names.size()); states.reserve(state_names.size());
  const auto split = [](const std::string & n) {
      const auto slash = n.rfind('/');
      return std::make_pair(n.substr(0, slash), n.substr(slash + 1));
    };
  std::vector<hardware_interface::LoanedCommandInterface> loaned_commands;
  std::vector<hardware_interface::LoanedStateInterface> loaned_states;
  for (size_t i = 0; i < command_names.size(); ++i) {
    const auto [prefix, name] = split(command_names[i]);
    commands.emplace_back(prefix, name, &command_values[i]);
    loaned_commands.emplace_back(commands.back());
  }
  for (size_t i = 0; i < state_names.size(); ++i) {
    const auto [prefix, name] = split(state_names[i]);
    states.emplace_back(prefix, name, &state_values[i]);
    loaned_states.emplace_back(states.back());
  }
  controller->assign_interfaces(std::move(loaned_commands), std::move(loaned_states));

  auto peer = std::make_shared<rclcpp::Node>("benchmark_peer", rclcpp::NodeOptions().use_global_arguments(false));
  auto navigator = peer->create_publisher<sura_msgs::msg::Navigator>(
    node->get_parameter("navigator_topic").as_string(), rclcpp::SystemDefaultsQoS());
  std::vector<rclcpp::Publisher<tp::msg::FacingTarget>::SharedPtr> facing_pubs;
  if (facing || (switching && o.arms == 2)) {
    for (const auto & id : kFacing) {
      facing_pubs.push_back(peer->create_publisher<tp::msg::FacingTarget>(
        "task_priority/tasks/" + id + "/facing_target", rclcpp::SystemDefaultsQoS()));
    }
  }
  // The switching scenario changes the tasks as a user does, with the services of the controller.
  std::string services = node->get_parameter("services_namespace").as_string();
  while (!services.empty() && services.back() == '/') {services.pop_back();}
  auto enable_client = peer->create_client<tp::srv::SetTaskEnabled>(services + "/set_task_enabled");
  std::atomic<uint64_t> changes{0}, refused{0};
  const auto enable = [&](const std::string & id, bool value) {
      auto request = std::make_shared<tp::srv::SetTaskEnabled::Request>();
      request->task_id = id;
      request->enabled = value;
      enable_client->async_send_request(request, [&](rclcpp::Client<tp::srv::SetTaskEnabled>::SharedFuture reply) {
        ++(reply.get()->success ? changes : refused);
      });
    };
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;
  std::atomic<uint64_t> hierarchy_count{0}, output_count{0}, task_count{0};
  if (o.subscribers) {
    subscriptions.push_back(peer->create_subscription<tp::msg::HierarchyState>("/hierarchy_state",
      rclcpp::SystemDefaultsQoS(), [&](tp::msg::HierarchyState::ConstSharedPtr) {++hierarchy_count;}));
    subscriptions.push_back(peer->create_subscription<tp::msg::ControllerOutput>("task_priority/output",
      rclcpp::SystemDefaultsQoS(), [&](tp::msg::ControllerOutput::ConstSharedPtr) {++output_count;}));
    const std::vector<std::string> ids = node->get_parameter("task_ids").as_string_array();
    for (const auto & id : ids) {
      subscriptions.push_back(peer->create_subscription<tp::msg::TaskState>(
        "task_priority/tasks/" + id + "/state", rclcpp::SystemDefaultsQoS(),
        [&](tp::msg::TaskState::ConstSharedPtr) {++task_count;}));
    }
  }

  tp::WholeBodyState state;
  const auto load = [&](int cycle) {
      motion(cycle, metadata.joint_metadata(), false, state);
      const auto n = static_cast<size_t>(state.joint_positions.size());
      for (size_t i = 0; i < n; ++i) {
        state_values[i] = state.joint_positions(static_cast<Eigen::Index>(i));
        state_values[n + i] = state.joint_velocities(static_cast<Eigen::Index>(i));
      }
    };
  load(0);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node->get_node_base_interface());
  rclcpp::executors::SingleThreadedExecutor peer_executor;
  peer_executor.add_node(peer);
  std::thread executor_thread([&] {executor.spin();});
  std::thread peer_thread([&] {peer_executor.spin();});
  require(node->activate().label() == "active", "activate failed");
  sura_msgs::msg::Navigator nav;
  nav.position.position.x = state.base_position.x();
  nav.position.position.y = state.base_position.y();
  nav.position.position.z = state.base_position.z();
  nav.rpy.x = state.base_rpy.x(); nav.rpy.y = state.base_rpy.y(); nav.rpy.z = state.base_rpy.z();
  std::this_thread::sleep_for(std::chrono::seconds(1));
  for (int i = 0; i < 10; ++i) {
    navigator->publish(nav);
    for (const auto & p : facing_pubs) {p->publish(facing_target());}
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  Recorder record;
  record.names = o.rate > 0 ? std::vector<std::string>{"update", "wakeup", "response"} :
    std::vector<std::string>{"update"};
  record.width = command_values.size();
  const size_t columns = record.names.size();
  record.times.reserve(columns * o.cycles); record.counts.reserve(columns * o.cycles);
  record.commands.reserve(record.width * o.cycles);
  configure_thread(o);
  const auto us = [](auto a, auto b) {return std::chrono::duration<double, std::micro>(b - a).count();};
  const rclcpp::Duration period = rclcpp::Duration::from_seconds(o.rate > 0 ? 1.0 / o.rate : 0.01);
  // Half a second between changes; the targets follow, as each new task waits for one.
  const int switch_cycles = std::max(2, static_cast<int>((o.rate > 0 ? o.rate : 100.0) / 2.0));
  record.start();
  const auto step = std::chrono::nanoseconds(o.rate > 0 ? static_cast<int64_t>(1e9 / o.rate) : 0);
  auto release = SteadyClock::now() + std::chrono::milliseconds(10);
  for (int cycle = 0; cycle < o.warmup + o.cycles; ++cycle) {
    load(cycle);
    if (o.rate > 0) {
      release += step;
      std::this_thread::sleep_until(release);
    } else if (cycle % 10 == 0) {
      // Let the subscribers drain: this measures the cycle, not a saturated middleware.
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const rclcpp::Time stamp(state.ros_time_ns, RCL_ROS_TIME);
    const auto c0 = allocations; const auto t0 = SteadyClock::now();
    const auto result = controller->update(stamp, period);
    const auto t1 = SteadyClock::now(); const auto c1 = allocations;
    if (switching && cycle % switch_cycles == 0) {
      const bool second = cycle / switch_cycles % 2 == 1;
      if (o.arms == 2) {
        for (const auto & id : kFacing) {enable(id, second);}
        for (const auto & id : kReplaced) {enable(id, !second);}
      } else {
        for (const auto & id : {"left_pose", "base_yaw"}) {enable(id, !second);}
      }
    } else if (switching && cycle % switch_cycles == switch_cycles / 5) {
      for (const auto & p : facing_pubs) {p->publish(facing_target());}
    }
    if (cycle < o.warmup) {continue;}
    require(result == controller_interface::return_type::OK, "update failed");
    record.times.push_back(us(t0, t1)); record.counts.push_back(c1 - c0);
    if (o.rate > 0) {
      record.times.push_back(us(release, t0)); record.counts.push_back(0);
      record.times.push_back(us(release, t1)); record.counts.push_back(0);
    }
    record.commands.insert(record.commands.end(), command_values.begin(), command_values.end());
  }
  record.finish();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  if (switching) {std::cout << "task changes=" << changes << " refused=" << refused << '\n';}
  std::cout << "received hierarchy=" << hierarchy_count << " output=" << output_count << " tasks=" << task_count << '\n';
  record.write(o.output);
  node->deactivate();
  executor.cancel(); peer_executor.cancel();
  executor_thread.join(); peer_thread.join();
  controller->release_interfaces();
  node->cleanup();
  return 0;
}

int main(int argc, char ** argv)
{
  try {
    const Options o = parse(argc, argv);
    if (o.urdf.empty() || o.config.empty() || o.output.empty()) {
      throw std::invalid_argument("--urdf, --config and --output are required");
    }
    std::vector<std::string> args{argv[0], "--ros-args", "--params-file", o.config, "--log-level", "warn"};
    std::vector<const char *> raw;
    for (const auto & a : args) {raw.push_back(a.c_str());}
    rclcpp::init(static_cast<int>(raw.size()), raw.data());
    std::ifstream file(o.urdf);
    const std::string urdf((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const int code = o.mode == "controller" ? run_controller(o, urdf) : run_library(o, urdf);
    rclcpp::shutdown();
    return code;
  } catch (const std::exception & error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return 1;
  }
}
