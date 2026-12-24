#include "task_priority_kinematic_control/core/hierarchy_solver.hpp"
#include "task_priority_kinematic_control/kinematics/kdl_kinematics_backend.hpp"
#include "task_priority_kinematic_control/tasks/end_effector_position_task.hpp"
#include "task_priority_kinematic_control/tasks/end_effectors_facing_task.hpp"
#include "task_priority_kinematic_control/tasks/frame_position_norm_limits_task.hpp"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <gtest/gtest.h>
#include <random>

using task_priority_kinematic_control::HierarchySolver;
using task_priority_kinematic_control::SolverMethod;
using task_priority_kinematic_control::TaskComputation;
using task_priority_kinematic_control::NullSpaceMethod;
using task_priority_kinematic_control::null_space_method_name;
using task_priority_kinematic_control::parse_null_space_method;

constexpr NullSpaceMethod kNullSpaceMethods[]{
  NullSpaceMethod::kGramSchmidt, NullSpaceMethod::kQr, NullSpaceMethod::kSvd, NullSpaceMethod::kBasis};

TEST(HierarchySolver, ConfiguresAndSolvesWithOneArm)
{
  using namespace task_priority_kinematic_control;
  const std::string urdf = R"(
    <robot name="single_arm">
      <link name="base"/>
      <link name="tool"/>
      <joint name="slide" type="prismatic">
        <parent link="base"/>
        <child link="tool"/>
        <axis xyz="1 0 0"/>
        <limit lower="-1" upper="1" effort="10" velocity="1"/>
      </joint>
    </robot>)";
  for (const std::string right_tip : {"", "tool", "absent_right_tool"}) {
    SCOPED_TRACE(right_tip);
    auto model = std::make_shared<WholeBodyModel>();
    model->configure("world", "base", "tool", right_tip, {"slide"}, {}, {2});
    auto backend = std::make_shared<KDLKinematicsBackend>();
    ASSERT_NO_THROW(backend->configure(*model, urdf, rclcpp::get_logger("single_arm_test")));
    WholeBodyState state;
    state.navigation_valid = state.joints_valid = true;
    state.joint_positions = state.joint_velocities = Eigen::VectorXd::Zero(1);
    backend->update(state);

    EndEffectorPositionTask position;
    const TaskContext context{model, backend};
    position.configure("position", "EndEffectorPositionTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "")},
      {"auto_update_target_pose", rclcpp::Parameter("auto_update_target_pose", false)},
      {"default_goal", rclcpp::Parameter("default_goal", std::vector<double>{0.25, 0.0, 0.0})}
    }, context);
    HierarchySolver solver;
    solver.configure(model->total_dofs());
    solver.set_method(SolverMethod::kPinv);
    const auto command = solver.solve({position.update(state, *backend)});
    ASSERT_EQ(command.generalized_velocity.size(), 2);
    EXPECT_NEAR(command.generalized_velocity(0), 0.0, 1e-9);
    EXPECT_NEAR(command.generalized_velocity(1), 0.25, 1e-9);

    EndEffectorsFacingTask facing;
    EXPECT_THROW(facing.configure("facing", "EndEffectorsFacingTask", {}, context),
      UnavailableTaskResource);
    FramePositionNormLimitsTask limit;
    EXPECT_THROW(limit.configure("right_limit", "FramePositionNormLimitsTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "absent_right_tool")}
    }, context), UnavailableTaskResource);
  }
}

TEST(HierarchySolver, SolvesSingleTask)
{
  HierarchySolver solver;
  solver.configure(2);
  solver.set_method(SolverMethod::kPinv);

  TaskComputation task;
  task.active = true;
  task.jacobian = Eigen::MatrixXd::Identity(2, 2);
  task.desired_velocity = Eigen::Vector2d(1.0, -1.0);
  task.error = task.desired_velocity;

  const auto command = solver.solve({task});
  ASSERT_EQ(command.generalized_velocity.size(), 2);
  EXPECT_NEAR(command.generalized_velocity(0), 1.0, 1e-3);
  EXPECT_NEAR(command.generalized_velocity(1), -1.0, 1e-3);
}

TEST(HierarchySolver, ScaledPrefixPreservesPriorityThroughRankChanges)
{
  HierarchySolver solver;
  solver.configure(3);
  solver.set_method(SolverMethod::kPinv);
  TaskComputation high, nominal;
  high.active = true;
  high.jacobian.resize(1,3);
  high.jacobian << 1.0, 1.0, 0.0;
  high.desired_velocity = Eigen::VectorXd::Constant(1,3.0);
  HierarchySolver::Prefix prefix;
  prefix.before_task = 1;
  prefix.scales = Eigen::Vector3d(0.1,0.5,0.5);
  for (int rank : {1,3,0,1}) {
    high.active = rank != 0;
    if (rank == 3) {
      high.jacobian = Eigen::Matrix3d::Identity();
      high.desired_velocity = Eigen::Vector3d::Constant(3.0);
    } else {
      high.jacobian.resize(1,3); high.jacobian << 1,1,0;
      high.desired_velocity = Eigen::VectorXd::Constant(1,3.0);
    }
    const auto legacy = solver.solve({high,nominal});
    const auto extended = solver.solve({high,nominal},nullptr,1e-6,&prefix);
    ASSERT_TRUE(legacy.generalized_velocity.isApprox(extended.generalized_velocity));
    ASSERT_EQ(prefix.rank,static_cast<size_t>(rank));
    ASSERT_EQ(prefix.basis.cols(),3-rank);
    if (rank) {
      EXPECT_LT((high.jacobian*prefix.scales.asDiagonal()*prefix.basis).norm(),1e-12);
      EXPECT_TRUE((high.jacobian*prefix.particular).isApprox(high.desired_velocity));
    }
    EXPECT_LT((prefix.basis.transpose()*prefix.basis-Eigen::MatrixXd::Identity(3-rank,3-rank)).norm(),1e-12);
  }
}

namespace
{

// The hierarchy written straight from its equations in extended precision.
Eigen::VectorXd textbook_hierarchy(
  const std::vector<TaskComputation> & tasks, const Eigen::VectorXd & weights, double damping)
{
  using Matrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
  using Vector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
  const Eigen::Index dofs = weights.size();
  const Matrix inverse_weights = weights.cast<long double>().cwiseInverse().asDiagonal();
  Matrix projector = Matrix::Identity(dofs, dofs);
  Vector velocity = Vector::Zero(dofs);
  for (const auto & task : tasks) {
    const Matrix jacobian = task.jacobian.cast<long double>();
    const Matrix projected = jacobian * projector;
    const Matrix metric = projected * inverse_weights * projected.transpose() +
      static_cast<long double>(damping * damping) * Matrix::Identity(jacobian.rows(), jacobian.rows());
    const Vector residual = task.desired_velocity.cast<long double>() - jacobian * velocity;
    velocity += projector * (inverse_weights * projected.transpose() * metric.inverse() * residual);
    const Eigen::JacobiSVD<Matrix> svd(projected, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Vector inverse = svd.singularValues();
    for (auto & value : inverse) {value = value > 1e-13L * jacobian.norm() ? 1.0L / value : 0.0L;}
    projector -= projector * svd.matrixV() * inverse.asDiagonal() * svd.matrixU().transpose() * projected;
  }
  return velocity.cast<double>();
}

}  // namespace

// A task close to singular followed by one that has no freedom left: rounding must not be
// taken for a free direction, or the tasks below lose one of theirs.
TEST(HierarchySolver, MatchesTheEquationsNextToSingularities)
{
  constexpr Eigen::Index dofs = 14;
  constexpr double damping = 0.05;
  std::mt19937 random(7);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  const auto matrix = [&](Eigen::Index rows, Eigen::Index cols) {
      return Eigen::MatrixXd::NullaryExpr(rows, cols, [&]() {return uniform(random);}).eval();
    };
  for (const double separation : {1.0, 1e-2, 2e-4, 0.0}) {
    for (int sample = 0; sample < 200; ++sample) {
      SCOPED_TRACE(testing::Message() << "separation " << separation << ", sample " << sample);
      std::vector<TaskComputation> tasks(4);
      tasks[0].jacobian = matrix(3, dofs);
      tasks[1].jacobian = matrix(4, dofs);
      tasks[1].jacobian.row(3) = matrix(1, 3) * tasks[1].jacobian.topRows(3) + separation * matrix(1, dofs);
      tasks[2].jacobian = matrix(1, 3) * tasks[1].jacobian.topRows(3);
      tasks[3].jacobian = Eigen::MatrixXd::Identity(dofs, dofs).bottomRows(dofs - 1);
      for (auto & task : tasks) {
        task.active = true;
        task.desired_velocity = matrix(task.jacobian.rows(), 1);
      }
      const Eigen::VectorXd weights = matrix(dofs, 1).array() + 2.0;
      HierarchySolver solver;
      solver.configure(dofs);
      solver.set_damping(damping);
      solver.set_weights(weights);
      solver.set_velocity_limits(Eigen::VectorXd::Constant(dofs, 1e6));
      const auto expected = textbook_hierarchy(tasks, weights, damping);
      for (const auto method : kNullSpaceMethods) {
        SCOPED_TRACE(null_space_method_name(method));
        solver.set_null_space_method(method);
        ASSERT_LT((solver.solve(tasks).generalized_velocity - expected).cwiseAbs().maxCoeff(), 1e-8);
      }
    }
  }
}

TEST(HierarchySolver, NullSpaceMethodNames)
{
  for (const auto method : kNullSpaceMethods) {
    NullSpaceMethod parsed{};
    EXPECT_TRUE(parse_null_space_method(null_space_method_name(method), parsed));
    EXPECT_EQ(parsed, method);
  }
  auto kept = NullSpaceMethod::kBasis;
  EXPECT_FALSE(parse_null_space_method("unknown", kept));
  EXPECT_EQ(kept, NullSpaceMethod::kBasis);
}

// Every method has to give the same projector and the same diagnosis at every point of the
// hierarchy, also with locked degrees of freedom and once no freedom is left.
TEST(HierarchySolver, NullSpaceMethodsAgree)
{
  constexpr Eigen::Index dofs = 10;
  std::mt19937 random(3);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  const auto matrix = [&](Eigen::Index rows, Eigen::Index cols) {
      return Eigen::MatrixXd::NullaryExpr(rows, cols, [&]() {return uniform(random);}).eval();
    };
  std::vector<TaskComputation> tasks(5);
  const Eigen::Index sizes[]{3, 4, 3, 6, 2};
  for (size_t i = 0; i < tasks.size(); ++i) {
    tasks[i].active = true;
    tasks[i].jacobian = matrix(sizes[i], dofs);
    tasks[i].desired_velocity = matrix(sizes[i], 1);
  }
  tasks[1].jacobian.row(2).setZero();
  tasks[1].structural_zero_rows = true;
  tasks[2].jacobian.row(1) = tasks[0].jacobian.row(0);
  // Not kPinv: it inverts the rounding left by a task without freedom, which differs by method.
  for (const auto solver_method : {SolverMethod::kDls, SolverMethod::kSvd}) {
    for (const size_t locked : {0, 2}) {
      for (size_t before = 0; before <= tasks.size(); ++before) {
        SCOPED_TRACE(testing::Message() << "solver " << static_cast<int>(solver_method) << ", locked " << locked << ", before task " << before);
        HierarchySolver solver;
        solver.configure(dofs);
        solver.set_method(solver_method);
        solver.set_velocity_limits(Eigen::VectorXd::Constant(dofs, 1e6));
        HierarchySolver::Prefix expected;
        HierarchySolver::Diagnostic diagnosis;
        expected.before_task = before;
        expected.locked_leading_dofs = locked;
        const auto command = solver.solve(tasks, &diagnosis, 1e-6, &expected);
        for (const auto method : kNullSpaceMethods) {
          SCOPED_TRACE(null_space_method_name(method));
          solver.set_null_space_method(method);
          HierarchySolver::Prefix prefix;
          HierarchySolver::Diagnostic diagnostic;
          prefix.before_task = before;
          prefix.locked_leading_dofs = locked;
          const auto other = solver.solve(tasks, &diagnostic, 1e-6, &prefix);
          EXPECT_LT((other.generalized_velocity - command.generalized_velocity).norm(), 1e-8);
          EXPECT_LT((prefix.projector - expected.projector).norm(), 1e-10);
          EXPECT_LT((prefix.particular - expected.particular).norm(), 1e-8);
          EXPECT_EQ(diagnostic.valid, diagnosis.valid);
          EXPECT_EQ(diagnostic.rank_deficient, diagnosis.rank_deficient);

          prefix.scales = Eigen::VectorXd::Constant(dofs, 0.5);
          solver.solve(tasks, nullptr, 1e-6, &prefix);
          EXPECT_LT((prefix.basis * prefix.basis.transpose() - expected.projector).norm(), 1e-10);
        }
      }
    }
  }
}
