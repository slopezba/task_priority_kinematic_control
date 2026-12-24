// Studies the hierarchy solver alone, apart from the robot and from ROS:
//
//   --mode replay --input F     how each method counts the degrees of freedom in the tasks recorded
//                               by task_priority_benchmark --record, and what that does to the command
//   --mode tolerance --input F  the exact equations with other rank tolerances, on the same tasks
//   --mode singular             the same in tasks built at a known distance from a singularity
//   --mode scale                time with more degrees of freedom, priorities and rows
//   --methods a,b               null-space methods; "original" for the versions with only one
//   --output P                  prefix of the CSV files
//
// It does not change the solver: the rank tolerance and the equations are those of the controller.
#include "reference_hierarchy.hpp"

#include "task_priority_kinematic_control/core/hierarchy_solver.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

namespace tp = task_priority_kinematic_control;
using SteadyClock = std::chrono::steady_clock;
using Tasks = std::vector<tp::TaskComputation>;

template<class Solver>
auto set_null_space(Solver & solver, const std::string & name, int) -> decltype(solver.null_space_method(), void())
{
  auto method = solver.null_space_method();
  if (!parse_null_space_method(name, method)) {throw std::invalid_argument("unknown method " + name);}
  solver.set_null_space_method(method);
}
template<class Solver>
void set_null_space(Solver &, const std::string & name, long)
{
  if (name != "original") {throw std::invalid_argument("this version has a single method: original");}
}

// The newer versions reuse the storage of the command, as the controller does.
template<class Solver>
auto solve_cycle(const Solver & solver, const Tasks & tasks, tp::WholeBodyCommand & out, int)
-> decltype(solver.solve_into(tasks, out))
{return solver.solve_into(tasks, out);}
template<class Solver>
void solve_cycle(const Solver & solver, const Tasks & tasks, tp::WholeBodyCommand & out, long)
{out = solver.solve(tasks);}

struct Options
{
  std::string mode, input, output;
  std::vector<std::string> methods{"gram_schmidt", "qr", "svd", "basis"};
  int samples = 1000, repetitions = 5, stride = 1;
};

Options parse(int argc, char ** argv)
{
  Options o;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string key = argv[i], value = argv[i + 1];
    if (key == "--mode") {o.mode = value;}
    else if (key == "--input") {o.input = value;}
    else if (key == "--output") {o.output = value;}
    else if (key == "--samples") {o.samples = std::stoi(value);}
    else if (key == "--repetitions") {o.repetitions = std::stoi(value);}
    else if (key == "--stride") {o.stride = std::stoi(value);}
    else if (key == "--methods") {
      o.methods.clear();
      std::stringstream list(value);
      for (std::string name; std::getline(list, name, ',');) {o.methods.push_back(name);}
    } else {throw std::invalid_argument("unknown option " + key);}
  }
  if (argc % 2 == 0 || o.output.empty()) {throw std::invalid_argument("options come in pairs; --output is required");}
  return o;
}

constexpr double kDamping = 0.05;

tp::HierarchySolver make_solver(const Eigen::VectorXd & weights, const std::string & method)
{
  tp::HierarchySolver solver;
  solver.configure(static_cast<size_t>(weights.size()));
  solver.set_damping(kDamping);
  solver.set_weights(weights);
  solver.set_velocity_limits(Eigen::VectorXd::Constant(weights.size(), 1e9));
  set_null_space(solver, method, 0);
  return solver;
}

// Degrees of freedom that each task uses up: the fall of the trace of the projector.
std::vector<int> ranks(const tp::HierarchySolver & solver, const Tasks & tasks)
{
  std::vector<int> out;
  double free = 0.0;
  for (size_t before = 0; before <= tasks.size(); ++before) {
    tp::HierarchySolver::Prefix prefix;
    prefix.before_task = before;
    solver.solve(tasks, nullptr, 1e-6, &prefix);
    const double trace = prefix.projector.trace();
    if (before) {out.push_back(static_cast<int>(std::lround(free - trace)));}
    free = trace;
  }
  return out;
}

// Rounds every entry differently, as another order of the same operations would.
Tasks perturbed(Tasks tasks, std::mt19937_64 & random)
{
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (auto & task : tasks) {
    for (Eigen::Index i = 0; i < task.jacobian.size(); ++i) {
      task.jacobian.data()[i] *= 1.0 + std::numeric_limits<double>::epsilon() * uniform(random);
    }
  }
  return tasks;
}

// The tasks saved by task_priority_benchmark --record, one cycle after another.
class Recording
{
public:
  explicit Recording(const std::string & path)
  : file_(path, std::ios::binary)
  {
    const auto dofs = static_cast<Eigen::Index>(read());
    weights.resize(dofs);
    limits.resize(dofs);
    for (auto & x : weights) {x = read();}
    for (auto & x : limits) {x = read();}
    if (!file_) {throw std::runtime_error("cannot read " + path);}
  }

  bool next()
  {
    const double count = read();
    if (!file_) {return false;}
    tasks.assign(static_cast<size_t>(count), {});
    ids.clear();
    for (auto & task : tasks) {
      ids.push_back(static_cast<int>(read()));
      const auto rows = static_cast<Eigen::Index>(read());
      task.active = true;
      task.jacobian.resize(rows, weights.size());
      task.desired_velocity.resize(rows);
      for (Eigen::Index r = 0; r < rows; ++r) {
        for (Eigen::Index c = 0; c < weights.size(); ++c) {task.jacobian(r, c) = read();}
      }
      for (auto & x : task.desired_velocity) {x = read();}
    }
    return static_cast<bool>(file_);
  }

  Eigen::VectorXd weights, limits;
  Tasks tasks;
  std::vector<int> ids;

private:
  double read() {double x = 0; file_.read(reinterpret_cast<char *>(&x), sizeof(x)); return x;}

  std::ifstream file_;
};

int tolerance(const Options & o)
{
  Recording recording(o.input);
  const std::vector<double> factors{0.0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1.5e-8, 1e-7, 1e-6,
    1e-5, 1e-4, 1e-3};
  std::ofstream csv(o.output + "_tolerance.csv");
  csv << "cycle,tolerance,rank,leak,rounding,step,change\n";  // step: against the previous cycle
  std::vector<Eigen::VectorXd> previous(factors.size());
  std::mt19937_64 random(1);
  for (int cycle = 0; recording.next(); ++cycle) {
    if (cycle % o.stride) {continue;}
    const auto exact = reference::convert<reference::Quad>(recording.tasks);
    const auto other = reference::convert<reference::Quad>(perturbed(recording.tasks, random));
    Eigen::VectorXd base;
    for (size_t i = 0; i < factors.size(); ++i) {
      const auto found = reference::solve(exact, recording.weights, kDamping, factors[i]);
      const auto again = reference::solve(other, recording.weights, kDamping, factors[i]);
      const Eigen::VectorXd command = reference::limited(found.velocity, recording.limits);
      if (!i) {base = command;}
      const auto distance = [&](const Eigen::VectorXd & v) {return (v - command).cwiseAbs().maxCoeff();};
      int rank = 0;
      for (const auto & level : found.levels) {rank += level.rank;}
      csv << cycle << ',' << factors[i] << ',' << rank << ',' << found.leak << ','
        << distance(reference::limited(again.velocity, recording.limits)) << ','
        << (previous[i].size() ? distance(previous[i]) : 0.0) << ',' << distance(base) << '\n';
      previous[i] = command;
    }
  }
  return 0;
}

int replay(const Options & o)
{
  Recording recording(o.input);
  const auto & weights = recording.weights;
  const auto & limits = recording.limits;

  std::vector<tp::HierarchySolver> solvers;
  for (const auto & method : o.methods) {solvers.push_back(make_solver(weights, method));}
  std::ofstream levels(o.output + "_levels.csv"), commands(o.output + "_commands.csv");
  levels << "cycle,task,rows,reference,smallest_kept,largest_dropped,rounding_min,rounding_max";
  commands << "cycle,rounding";
  for (const auto & method : o.methods) {levels << ',' << method; commands << ',' << method;}
  levels << '\n'; commands << '\n';
  std::mt19937_64 random(1);
  for (int cycle = 0; recording.next(); ++cycle) {
    const auto & tasks = recording.tasks;
    const auto & ids = recording.ids;
    if (cycle % o.stride) {continue;}
    const auto exact = reference::solve(reference::convert<reference::Quad>(tasks), weights, kDamping);
    const Eigen::VectorXd command = reference::limited(exact.velocity, limits);
    std::vector<int> low, high;
    for (const auto & level : exact.levels) {low.push_back(level.rank); high.push_back(level.rank);}
    double rounding = 0.0;
    for (int i = 0; i < 4; ++i) {
      const auto other = reference::solve(
        reference::convert<reference::Quad>(perturbed(tasks, random)), weights, kDamping);
      for (size_t level = 0; level < tasks.size(); ++level) {
        low[level] = std::min(low[level], other.levels[level].rank);
        high[level] = std::max(high[level], other.levels[level].rank);
      }
      rounding = std::max(rounding,
        (reference::limited(other.velocity, limits) - command).cwiseAbs().maxCoeff());
    }
    std::vector<std::vector<int>> counted;
    commands << cycle << ',' << rounding;
    for (const auto & solver : solvers) {
      counted.push_back(ranks(solver, tasks));
      commands << ',' << (reference::limited(solver.solve(tasks).generalized_velocity, limits) -
        command).cwiseAbs().maxCoeff();
    }
    commands << '\n';
    for (size_t level = 0; level < tasks.size(); ++level) {
      const auto & e = exact.levels[level];
      levels << cycle << ',' << ids[level] << ',' << tasks[level].jacobian.rows() << ',' << e.rank << ','
        << e.smallest_kept << ',' << e.largest_dropped << ',' << low[level] << ',' << high[level];
      for (const auto & method : counted) {levels << ',' << method[level];}
      levels << '\n';
    }
  }
  return 0;
}

// Four priorities over 14 degrees of freedom: A, three rows; B, four rows, one of them at the
// distance delta from the other three; C, one row inside the span of B; D, a posture. Whatever
// delta is, C has nothing left to move and D keeps 7 directions.
int singular(const Options & o)
{
  using reference::Quad;
  constexpr Eigen::Index dofs = 14;
  std::mt19937_64 random(7);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  const auto matrix = [&](Eigen::Index rows, Eigen::Index cols) {
      return Eigen::MatrixXd::NullaryExpr(rows, cols, [&]() {return uniform(random);}).cast<Quad>().eval();
    };
  std::ofstream csv(o.output + "_singular.csv");
  csv << "delta,sample,method,rank_a,rank_b,rank_c,rank_d,command_error\n";
  for (int exponent = 0; exponent <= 34; ++exponent) {
    const double delta = std::pow(10.0, -0.5 * exponent);
    for (int sample = 0; sample < o.samples; ++sample) {
      std::vector<reference::Task<Quad>> ideal(4);
      ideal[0].jacobian = matrix(3, dofs);
      ideal[1].jacobian = matrix(4, dofs);
      ideal[1].jacobian.row(3) = matrix(1, 3) * ideal[1].jacobian.topRows(3) + Quad(delta) * matrix(1, dofs);
      ideal[2].jacobian = matrix(1, 4) * ideal[1].jacobian;
      ideal[3].jacobian = reference::Matrix<Quad>::Identity(dofs, dofs);
      Tasks tasks(4);
      for (size_t i = 0; i < 4; ++i) {
        ideal[i].velocity = matrix(ideal[i].jacobian.rows(), 1) * Quad(0.1);
        tasks[i].active = true;
        tasks[i].jacobian = ideal[i].jacobian.cast<double>();
        tasks[i].desired_velocity = ideal[i].velocity.cast<double>();
      }
      const Eigen::VectorXd weights = Eigen::VectorXd::Ones(dofs);
      const auto truth = reference::solve(ideal, weights, kDamping);
      const auto write = [&](const std::string & method, const std::vector<int> & rank, const Eigen::VectorXd & v) {
          csv << delta << ',' << sample << ',' << method;
          for (int r : rank) {csv << ',' << r;}
          csv << ',' << (v - truth.velocity).cwiseAbs().maxCoeff() << '\n';
        };
      const auto list = [](const reference::Solution & s) {
          std::vector<int> out;
          for (const auto & level : s.levels) {out.push_back(level.rank);}
          return out;
        };
      write("ideal", list(truth), truth.velocity);
      // The same tasks once their entries are rounded, as every method receives them.
      const auto rounded = reference::solve(reference::convert<Quad>(tasks), weights, kDamping);
      write("quadruple", list(rounded), rounded.velocity);
      for (const auto & method : o.methods) {
        const auto solver = make_solver(weights, method);
        write(method, ranks(solver, tasks), solver.solve(tasks).generalized_velocity);
      }
    }
  }
  return 0;
}

struct Shape
{
  std::string family;
  int dofs, levels, rows;  // rows of each priority; in "robot", levels is the number of arms
};

// dense: every row uses every joint. robot: a vehicle of 6 degrees of freedom with several arms,
// and for each of them what the controller has: collisions, tool pose, joint limits and posture.
Tasks build(const Shape & shape, std::mt19937_64 & random)
{
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  const auto fill = [&](auto && block) {for (Eigen::Index i = 0; i < block.rows(); ++i) {
      for (Eigen::Index j = 0; j < block.cols(); ++j) {block(i, j) = uniform(random);}}};
  Tasks tasks;
  const auto add = [&](Eigen::Index rows) -> Eigen::MatrixXd & {
      tasks.emplace_back();
      tasks.back().active = true;
      tasks.back().structural_zero_rows = true;
      tasks.back().jacobian.setZero(rows, shape.dofs);
      tasks.back().desired_velocity.resize(rows);
      fill(tasks.back().desired_velocity);
      return tasks.back().jacobian;
    };
  if (shape.family != "robot") {
    for (int i = 0; i < shape.levels; ++i) {fill(add(shape.rows));}
    return tasks;
  }
  const int arms = shape.levels, joints = (shape.dofs - 6) / arms;
  auto & collision = add(2 * arms);
  for (int a = 0; a < arms; ++a) {fill(collision.row(2 * a).segment(6 + a * joints, joints));}
  for (int a = 0; a < arms; ++a) {
    auto & pose = add(6);
    pose.leftCols(6).setIdentity();
    fill(pose.block(0, 3, 3, 3));
    fill(pose.middleCols(6 + a * joints, joints));
  }
  auto & limits = add(arms * joints);
  for (int j = 0; j < arms * joints; ++j) {if (uniform(random) > 0.6) {limits(j, 6 + j) = 1.0;}}
  for (int a = 0; a < arms; ++a) {add(joints).middleCols(6 + a * joints, joints).setIdentity();}
  add(1)(0, 5) = 1.0;
  return tasks;
}

int scale(const Options & o)
{
  std::vector<Shape> shapes;
  for (int dofs : {7, 10, 13, 14, 18, 20, 21, 24, 25, 28, 32, 33, 40, 48, 64}) {
    shapes.push_back({"dofs", dofs, std::max(1, dofs / 3), 3});  // The tasks use nearly every freedom
  }
  for (int dofs : {14, 28}) {
    for (int levels : {1, 2, 3, 4, 6, 8, 12, 24}) {shapes.push_back({"levels", dofs, levels, 24 / levels});}
    for (int rows : {1, 2, 3, 4, 6, 8}) {shapes.push_back({"rows", dofs, 4, rows});}
  }
  // Sizes measured by Simetti and Casalino (2016), to compare how the time grows.
  for (int dofs : {13, 20, 25}) {
    for (int rows : {3, 5}) {
      for (int levels : {1, 5, 10, 15, 20, 25}) {shapes.push_back({"published", dofs, levels, rows});}
    }
  }
  for (int joints : {4, 7}) {for (int arms : {1, 2, 3, 4, 6}) {shapes.push_back({"robot", 6 + arms * joints, arms, joints});}}
  std::ofstream csv(o.output + "_scale.csv");
  csv << "family,dofs,levels,rows,method,repetition,mean_us,p50_us,p99_us,max_difference\n";
  for (int repetition = 0; repetition < o.repetitions; ++repetition) {
    for (const auto & shape : shapes) {
      std::mt19937_64 random(static_cast<uint64_t>(shape.dofs * 1000 + shape.levels * 10 + shape.rows));
      std::vector<Tasks> pool;
      for (int i = 0; i < 40; ++i) {pool.push_back(build(shape, random));}
      const Eigen::VectorXd weights = Eigen::VectorXd::Ones(shape.dofs);
      for (size_t m = 0; m < o.methods.size(); ++m) {
        const auto & method = o.methods[(m + static_cast<size_t>(repetition)) % o.methods.size()];
        const auto solver = make_solver(weights, method);
        tp::WholeBodyCommand command;
        double difference = 0.0;
        if (repetition == 0) {
          for (size_t i = 0; i < 5; ++i) {
            const auto exact = reference::solve(reference::convert<reference::Quad>(pool[i]), weights, kDamping);
            solve_cycle(solver, pool[i], command, 0);
            difference = std::max(difference, (exact.velocity - command.generalized_velocity).cwiseAbs().maxCoeff());
          }
        }
        std::vector<double> times;
        for (int pass = -2; pass < o.samples / 40; ++pass) {
          for (const auto & tasks : pool) {
            const auto start = SteadyClock::now();
            solve_cycle(solver, tasks, command, 0);
            const auto end = SteadyClock::now();
            if (pass >= 0) {times.push_back(std::chrono::duration<double, std::micro>(end - start).count());}
          }
        }
        std::sort(times.begin(), times.end());
        const double mean = std::accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(times.size());
        csv << shape.family << ',' << shape.dofs << ',' << shape.levels << ',' << shape.rows << ',' << method << ','
          << repetition + 1 << ',' << mean << ',' << times[times.size() / 2] << ',' << times[times.size() * 99 / 100]
          << ',' << difference << '\n';
      }
    }
  }
  return 0;
}

int main(int argc, char ** argv)
{
  try {
    const Options o = parse(argc, argv);
    if (o.mode == "replay") {return replay(o);}
    if (o.mode == "tolerance") {return tolerance(o);}
    if (o.mode == "singular") {return singular(o);}
    if (o.mode == "scale") {return scale(o);}
    throw std::invalid_argument("--mode is replay, tolerance, singular or scale");
  } catch (const std::exception & error) {
    std::cerr << "study failed: " << error.what() << '\n';
    return 1;
  }
}
