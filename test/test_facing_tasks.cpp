#include "task_priority_kinematic_control/core/hierarchy_solver.hpp"
#include "task_priority_kinematic_control/core/set_band.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace task_priority_kinematic_control
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

// Each EE is a free-floating body: 6 "joints" per EE (world translation, world rotation).
class FreeBodiesBackend : public KinematicsBackend
{
public:
  void configure(const WholeBodyModel &, const std::string &, const rclcpp::Logger &) override {}
  void update(const WholeBodyState &) override {}

  FrameState get_frame_state(const std::string & frame_id) const override
  {
    FrameState out;
    out.jacobian = Eigen::MatrixXd::Zero(6, 12);
    const Eigen::Index offset = frame_id == "left_tip" ? 0 : 6;
    out.pose = frame_id == "left_tip" ? left : right;
    out.jacobian.block<3, 3>(0, offset) = Eigen::Matrix3d::Identity();
    out.jacobian.block<3, 3>(3, offset + 3) = Eigen::Matrix3d::Identity();
    return out;
  }

  Eigen::Isometry3d get_relative_transform(
    const std::string & from_frame, const std::string & to_frame) const override
  {
    return get_frame_state(from_frame).pose.inverse() * get_frame_state(to_frame).pose;
  }

  const std::vector<CollisionCapsule> & collision_capsules() const override {return capsules_;}
  std::string name() const override {return "free_bodies";}

  void apply(const Eigen::VectorXd & qdot, double dt)
  {
    apply_to(left, qdot.segment<6>(0) * dt);
    apply_to(right, qdot.segment<6>(6) * dt);
  }

  Eigen::Isometry3d left = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d right = Eigen::Isometry3d::Identity();

private:
  static void apply_to(Eigen::Isometry3d & pose, const Eigen::Matrix<double, 6, 1> & step)
  {
    pose.translation() += step.head<3>();
    const Eigen::Vector3d w = step.tail<3>();
    if (w.norm() > 0.0) {
      pose.linear() = Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix() * pose.linear();
    }
  }

  std::vector<CollisionCapsule> capsules_;
};

std::shared_ptr<WholeBodyModel> model()
{
  auto out = std::make_shared<WholeBodyModel>();
  out->configure("world", "base", "left_tip", "right_tip", {"left_joint"}, {"right_joint"}, {});
  return out;
}

using Parameters = std::map<std::string, rclcpp::Parameter>;

Parameters parameters(const std::string & plugin, Parameters extra = {})
{
  Parameters out = {
    {"plugin", rclcpp::Parameter("plugin", "task_priority_kinematic_control/" + plugin)},
    {"enabled", rclcpp::Parameter("enabled", true)},
    {"priority", rclcpp::Parameter("priority", 1.0)},
    {"left_frame", rclcpp::Parameter("left_frame", "left_tip")},
    {"right_frame", rclcpp::Parameter("right_frame", "right_tip")},
    {"left_pointing_axis", rclcpp::Parameter("left_pointing_axis", std::vector<double>{0.0, 0.0, 1.0})},
    {"right_pointing_axis", rclcpp::Parameter("right_pointing_axis", std::vector<double>{0.0, 0.0, 1.0})},
  };
  for (auto & [name, value] : extra) {out.insert_or_assign(name, value);}
  return out;
}

msg::FacingTarget target(double roll, double distance)
{
  msg::FacingTarget out;
  out.left_pointing_axis.z = 1.0;
  out.right_pointing_axis.z = 1.0;
  out.roll_angle = roll;
  out.distance = distance;
  return out;
}

template<class Task>
Task make(const std::string & plugin, Parameters extra = {}, bool send = true,
  double roll = 0.0, double distance = 0.25)
{
  Task task;
  task.configure(plugin, "task_priority_kinematic_control/" + plugin,
    parameters(plugin, std::move(extra)), TaskContext{model()});
  if (send) {
    std::string message;
    EXPECT_TRUE(task.set_facing_target(target(roll, distance), message)) << message;
  }
  return task;
}

// Left at origin, right on +z at `distance` with its z pointing back; rotated about the line.
FreeBodiesBackend facing_backend(double distance, double roll = 0.0)
{
  FreeBodiesBackend backend;
  backend.right.translation() = Eigen::Vector3d(0.0, 0.0, distance);
  const Eigen::Matrix3d flip = Eigen::AngleAxisd(kPi, Eigen::Vector3d::UnitX()).toRotationMatrix();
  backend.right.linear() = Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ()).toRotationMatrix() * flip;
  return backend;
}

Eigen::Matrix3d rotation_from_vector(const Eigen::Vector3d & v)
{
  return Eigen::AngleAxisd(v.norm(), v.normalized()).toRotationMatrix();
}

// J = -d(error)/dq for a fixed target, by central differences.
template<class Task>
void expect_jacobian_matches(Task task, const FreeBodiesBackend & backend, double tolerance)
{
  WholeBodyState state;
  const auto nominal = task.update(state, backend);
  ASSERT_TRUE(nominal.active) << nominal.status_message;
  const double h = 1e-6;
  for (Eigen::Index col = 0; col < 12; ++col) {
    FreeBodiesBackend plus = backend, minus = backend;
    Eigen::VectorXd step = Eigen::VectorXd::Zero(12);
    step(col) = 1.0;
    plus.apply(step, h);
    minus.apply(step, -h);
    const auto out_plus = task.update(state, plus);
    const auto out_minus = task.update(state, minus);
    for (Eigen::Index row = 0; row < nominal.error.size(); ++row) {
      const double numeric = -(out_plus.error(row) - out_minus.error(row)) / (2.0 * h);
      EXPECT_NEAR(nominal.jacobian(row, col), numeric, tolerance) << "row " << row << " col " << col;
    }
  }
}

FreeBodiesBackend generic_backend()
{
  FreeBodiesBackend backend;
  backend.left.linear() = rotation_from_vector(Eigen::Vector3d(0.2, -0.3, 0.1));
  backend.right.translation() = Eigen::Vector3d(0.05, -0.04, 0.3);
  backend.right.linear() = rotation_from_vector(Eigen::Vector3d(2.5, 0.4, -0.3));
  return backend;
}

// Integrates one task alone with the hierarchy solver (pseudo-inverse).
template<class Task>
TaskComputation step(Task & task, FreeBodiesBackend & backend, double dt = 0.05)
{
  WholeBodyState state;
  const auto out = task.update(state, backend);
  if (out.active) {
    HierarchySolver solver;
    solver.configure(12);
    solver.set_method(SolverMethod::kPinv);
    backend.apply(solver.solve({out}).generalized_velocity, dt);
  }
  return out;
}

}  // namespace

TEST(SetBand, TwoSidedActivatesHoldsAndReleases)
{
  SetBand band(SetBand::Sides::Two, 25.0 * kDeg, 20.0 * kDeg);
  EXPECT_FALSE(band.update(22.0 * kDeg));
  EXPECT_TRUE(band.update(-26.0 * kDeg));
  EXPECT_DOUBLE_EQ(band.side(), -1.0);
  EXPECT_NEAR(band.error(-26.0 * kDeg), 6.0 * kDeg, 1e-12);
  EXPECT_TRUE(band.update(-22.0 * kDeg));
  EXPECT_FALSE(band.update(-19.9 * kDeg));
  EXPECT_TRUE(band.update(25.0 * kDeg));
  EXPECT_DOUBLE_EQ(band.side(), 1.0);
  band.clear();
  EXPECT_FALSE(band.active());
}

TEST(SetBand, UpperOnlyIgnoresTheLowerSide)
{
  SetBand band(SetBand::Sides::Upper, 0.40, 0.38, 0.45);
  EXPECT_FALSE(band.update(-1.0));
  EXPECT_FALSE(band.update(0.39));
  EXPECT_TRUE(band.update(0.40));
  EXPECT_TRUE(band.update(0.385));
  EXPECT_FALSE(band.update(0.38));
  EXPECT_TRUE(band.beyond_limit(0.46));
  EXPECT_FALSE(band.beyond_limit(0.44));
  EXPECT_THROW(SetBand(SetBand::Sides::Upper, 0.38, 0.40), std::invalid_argument);
}

TEST(FacingPointingTask, StatusMatchesComputation)
{
  auto task = make<FacingPointingTask>("FacingPointingTask", {}, false);
  auto backend = generic_backend();
  TaskComputation output;
  task.prepare_computation(output);
  task.update_into({}, backend, output);
  auto status = task.build_status();
  EXPECT_TRUE(status.enabled);
  EXPECT_FALSE(status.active);
  EXPECT_EQ(status.status_message, "waiting for first target");
  EXPECT_TRUE(status.error.empty());

  std::string message;
  ASSERT_TRUE(task.set_facing_target(target(0.0, 0.25), message)) << message;
  task.update_into({}, backend, output);
  ASSERT_TRUE(output.active);
  ASSERT_EQ(output.error.size(), 4);
  EXPECT_GT(output.error.norm(), 0.0);
  status = task.build_status();
  EXPECT_TRUE(status.active);
  EXPECT_EQ(status.status_message, output.status_message);
  ASSERT_EQ(status.error.size(), 4u);
  ASSERT_EQ(status.command.size(), 4u);
  for (size_t row = 0; row < status.error.size(); ++row) {
    EXPECT_DOUBLE_EQ(status.error[row], output.error(row));
    EXPECT_DOUBLE_EQ(status.command[row], output.desired_velocity(row));
  }

  backend.right.translation() = backend.left.translation();
  task.update_into({}, backend, output);
  status = task.build_status();
  EXPECT_FALSE(output.active);
  EXPECT_EQ(output.error.size(), 0);
  EXPECT_TRUE(status.enabled);
  EXPECT_FALSE(status.active);
  EXPECT_TRUE(status.error.empty());
  EXPECT_TRUE(status.command.empty());
}

TEST(FacingPointingTask, JacobianMatchesFiniteDifferences)
{
  // Current-rate jacobian (facing_geometry.hpp): exact at a facing configuration.
  auto task = make<FacingPointingTask>("FacingPointingTask");
  expect_jacobian_matches(task, facing_backend(0.3, 0.4), 1e-5);
}

TEST(FacingPointingTask, SetBasedOnlyActsOutsideTheBand)
{
  auto task = make<FacingPointingTask>("FacingPointingTask", {
    {"mode", rclcpp::Parameter("mode", "set_based")},
    {"activate_at", rclcpp::Parameter("activate_at", 0.3)},
    {"hold_at", rclcpp::Parameter("hold_at", 0.2)},
  });
  auto backend = facing_backend(0.3);
  WholeBodyState state;
  auto out = task.update(state, backend);
  EXPECT_FALSE(out.active);
  EXPECT_TRUE(out.structural_zero_rows);
  ASSERT_EQ(out.jacobian.rows(), 4);
  // Tilt the left axis 0.4 rad off the line.
  backend.left.linear() = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()).toRotationMatrix();
  out = task.update(state, backend);
  ASSERT_TRUE(out.active);
  EXPECT_NEAR(out.error.head<2>().norm(), 0.2, 1e-9);
  EXPECT_DOUBLE_EQ(out.error.tail<2>().norm(), 0.0);
  for (int i = 0; i < 1500 && out.active; ++i) {out = step(task, backend);}
  EXPECT_FALSE(out.active);
}

TEST(FacingRollTask, JacobianMatchesFiniteDifferencesWhenGateIsOpen)
{
  auto task = make<FacingRollTask>("FacingRollTask", {
    {"align_activate", rclcpp::Parameter("align_activate", 3.0)},
    {"align_release", rclcpp::Parameter("align_release", 3.1)},
  });
  expect_jacobian_matches(task, generic_backend(), 1e-5);
}

TEST(FacingRollTask, OnlyActiveWhileTheAxesAreAligned)
{
  auto task = make<FacingRollTask>("FacingRollTask", {}, true, 0.3);
  WholeBodyState state;
  const auto tilted = [](double angle) {
      auto backend = facing_backend(0.3);
      backend.left.linear() = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitX()).toRotationMatrix();
      return backend;
    };
  EXPECT_FALSE(task.update(state, tilted(30.0 * kDeg)).active);
  EXPECT_FALSE(task.update(state, tilted(22.0 * kDeg)).active);  // still above align_activate
  auto out = task.update(state, tilted(15.0 * kDeg));
  ASSERT_TRUE(out.active) << out.status_message;
  ASSERT_EQ(out.error.size(), 1);
  EXPECT_TRUE(task.update(state, tilted(22.0 * kDeg)).active);   // hysteresis
  out = task.update(state, tilted(27.0 * kDeg));
  EXPECT_FALSE(out.active);
  EXPECT_NE(out.status_message.find("waiting for alignment"), std::string::npos);
}

TEST(FacingRollTask, SetBasedBandAroundTheTarget)
{
  auto task = make<FacingRollTask>("FacingRollTask", {
    {"mode", rclcpp::Parameter("mode", "set_based")},
    {"activate_at", rclcpp::Parameter("activate_at", 25.0 * kDeg)},
    {"hold_at", rclcpp::Parameter("hold_at", 20.0 * kDeg)},
  }, true, 0.0);
  WholeBodyState state;
  auto backend = facing_backend(0.3, 22.0 * kDeg);
  auto out = task.update(state, backend);
  EXPECT_FALSE(out.active);
  ASSERT_EQ(out.jacobian.rows(), 1);
  backend = facing_backend(0.3, 30.0 * kDeg);
  out = task.update(state, backend);
  ASSERT_TRUE(out.active) << out.status_message;
  // Brought back towards +20 deg (the side it entered from), not to the target.
  EXPECT_NEAR(std::abs(out.error(0)), 10.0 * kDeg, 1e-6);
  double roll = 30.0 * kDeg;
  for (int i = 0; i < 1500 && out.active; ++i) {
    out = step(task, backend);
    roll = task.measure(backend).roll;
  }
  EXPECT_FALSE(out.active);
  EXPECT_NEAR(std::abs(roll), 20.0 * kDeg, 0.5 * kDeg);
}

TEST(FacingDistanceTask, SignedAndEuclideanJacobiansMatchFiniteDifferences)
{
  expect_jacobian_matches(make<FacingDistanceTask>("FacingDistanceTask"), generic_backend(), 1e-6);
  expect_jacobian_matches(make<FacingDistanceTask>("FacingDistanceTask", {
    {"measure", rclcpp::Parameter("measure", "euclidean")}}), generic_backend(), 1e-6);
}

TEST(FacingDistanceTask, SignedDistanceGoesThroughZeroToANegativeTarget)
{
  auto task = make<FacingDistanceTask>("FacingDistanceTask", {}, true, 0.0, -0.10);
  auto backend = facing_backend(0.2);
  TaskComputation out;
  for (int i = 0; i < 400; ++i) {out = step(task, backend);}
  ASSERT_TRUE(out.active) << out.status_message;
  // The right EE went past the left one along the left pointing axis.
  EXPECT_NEAR(backend.right.translation().z() - backend.left.translation().z(), -0.10, 1e-4);
}

TEST(FacingDistanceTask, EuclideanEqualityRejectsNonPositiveTargets)
{
  auto task = make<FacingDistanceTask>("FacingDistanceTask", {
    {"measure", rclcpp::Parameter("measure", "euclidean")}}, false);
  std::string message;
  EXPECT_FALSE(task.set_facing_target(target(0.0, -0.1), message));
  auto pointing = make<FacingPointingTask>("FacingPointingTask", {}, false);
  EXPECT_TRUE(pointing.set_facing_target(target(0.0, -0.1), message)) << message;
}

TEST(FacingDistanceTask, MaximumDistanceIsActiveWithoutTargetAndPullsBack)
{
  auto task = make<FacingDistanceTask>("FacingDistanceTask", {
    {"mode", rclcpp::Parameter("mode", "set_based")},
    {"activate_at", rclcpp::Parameter("activate_at", 0.40)},
    {"hold_at", rclcpp::Parameter("hold_at", 0.38)},
    {"limit", rclcpp::Parameter("limit", 0.45)},
  }, false);
  WholeBodyState state;
  auto backend = facing_backend(0.39);
  auto out = task.update(state, backend);
  EXPECT_FALSE(out.active) << out.status_message;
  EXPECT_TRUE(out.structural_zero_rows);
  backend = facing_backend(0.42);
  out = task.update(state, backend);
  ASSERT_TRUE(out.active) << out.status_message;
  EXPECT_LT(out.desired_velocity(0), 0.0);
  // The hold level is approached exponentially; the row releases once within eps of it.
  for (int i = 0; i < 1500 && out.active; ++i) {out = step(task, backend);}
  EXPECT_FALSE(out.active);
  EXPECT_NEAR((backend.right.translation() - backend.left.translation()).norm(), 0.38, 1e-4);
  backend = facing_backend(0.46);
  task.update(state, backend);
  EXPECT_NE(task.update(state, backend).status_message.find("beyond_limit"), std::string::npos);
}

TEST(FacingTasks, HierarchyKeepsPointingWhileRollAndDistanceConverge)
{
  auto pointing = make<FacingPointingTask>("FacingPointingTask", {}, true, 0.2, 0.15);
  auto roll = make<FacingRollTask>("FacingRollTask", {}, true, 0.2, 0.15);
  auto distance = make<FacingDistanceTask>("FacingDistanceTask", {}, true, 0.2, 0.15);
  auto backend = facing_backend(0.3);
  backend.left.linear() = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY()).toRotationMatrix();
  HierarchySolver solver;
  solver.configure(12);
  solver.set_method(SolverMethod::kPinv);
  WholeBodyState state;
  for (int i = 0; i < 600; ++i) {
    const auto command = solver.solve(
      {pointing.update(state, backend), roll.update(state, backend), distance.update(state, backend)});
    backend.apply(command.generalized_velocity, 0.05);
  }
  EXPECT_LT(pointing.update(state, backend).error.norm(), 1e-4);
  const auto measured = roll.measure(backend);
  ASSERT_TRUE(measured.roll_valid);
  EXPECT_NEAR(measured.roll, 0.2, 1e-3);
  EXPECT_NEAR(distance.update(state, backend).error(0), 0.0, 1e-4);
}

}  // namespace task_priority_kinematic_control
