#include "task_priority_kinematic_control/core/exploration_strategy.hpp"
#include "task_priority_kinematic_control/core/progress_reference.hpp"
#include "task_priority_kinematic_control/core/recovery_diagnostics.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace task_priority_kinematic_control
{
namespace
{
namespace sm = sura_manipulation_actions;

TEST(RecoveryDiagnosticsTest, SplitsTheErrorAndMeasuresCouplingAndProgress)
{
  Eigen::Matrix<double, 2, 3> jacobian;
  jacobian << 0.0, 3.0, 0.0,
    2.0, 0.0, 0.0;
  const Eigen::Vector3d basis = Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d derivative(5.0, 7.0, 2.0);
  const Eigen::Vector3d tangent(0.0, 0.0, 4.0);
  const auto along = recoveryDiagnostics(jacobian, jacobian * tangent, tangent, derivative, basis);
  EXPECT_NEAR(along.e_n_norm, 0.0, 1e-12);
  EXPECT_NEAR(along.rho, 1.0, 1e-12);
  EXPECT_DOUBLE_EQ(along.progress_predictor, 8.0);
  EXPECT_EQ(along.d_rec, 1);
  EXPECT_NEAR(along.sigma_min, 2.0, 1e-12);
  EXPECT_DOUBLE_EQ(along.e_h_norm, 0.0);
  EXPECT_DOUBLE_EQ(along.e_g_norm, 4.0);
  EXPECT_DOUBLE_EQ(along.operational_coupling, 0.0);

  const Eigen::Vector3d normal(1.0, -2.0, 0.0);
  const auto across = recoveryDiagnostics(jacobian, jacobian * normal, normal, derivative, basis);
  EXPECT_NEAR(across.e_t_norm, 0.0, 1e-12);
  EXPECT_NEAR(across.rho, 0.0, 1e-12);
  EXPECT_NEAR(across.operational_coupling, across.e_n_norm * across.e_n_norm, 1e-12);
  EXPECT_DOUBLE_EQ(across.progress_predictor, 0.0);

  const auto retreat =
    recoveryDiagnostics(jacobian, jacobian * normal, normal - tangent, derivative, basis);
  EXPECT_DOUBLE_EQ(retreat.progress_predictor, -8.0);
  EXPECT_NEAR(retreat.operational_coupling, normal.squaredNorm(), 1e-12);
}

TEST(RecoveryDiagnosticsTest, ReportsUndefinedRatiosAndEmptySpectra)
{
  const Eigen::Vector2d zero = Eigen::Vector2d::Zero();
  const auto empty = recoveryDiagnostics(
    Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), zero, zero, Eigen::Matrix2d::Identity());
  EXPECT_TRUE(std::isnan(empty.rho));
  EXPECT_TRUE(std::isnan(empty.sigma_min));
  EXPECT_EQ(empty.d_rec, 2);
  EXPECT_DOUBLE_EQ(empty.operational_coupling, 0.0);
  EXPECT_DOUBLE_EQ(empty.progress_predictor, 0.0);
}

class FramePoseReferenceTest : public testing::Test
{
protected:
  void SetUp() override
  {
    goal_.trajectory.start_pose.orientation.w = 1.0;
    goal_.trajectory.target_pose.position.x = 2.0;
    goal_.trajectory.target_pose.orientation.z = std::sin(0.5);
    goal_.trajectory.target_pose.orientation.w = std::cos(0.5);
    goal_.trajectory.duration = 4.0;
    goal_.tolerance_orientation.w = 1.0;
    goal_.path_tolerance.fill(0.1);
    std::string reason;
    ASSERT_TRUE(path_.initTimed(goal_.trajectory, reason)) << reason;
  }

  StpikAction::Goal goal_;
  StpikOptions options_;
  sm::CartesianPosePath path_;
};

TEST_F(FramePoseReferenceTest, SamplesGeometricPoseAndSignedVelocity)
{
  const FramePoseReference reference(path_, goal_, options_);
  Eigen::Isometry3d pose;
  sm::BaseCoordinates velocity;
  reference.sample(0.25, -0.5, pose, velocity);
  EXPECT_EQ(reference.wholeBodyNominal(), nullptr);
  EXPECT_DOUBLE_EQ(reference.duration(), 4.0);
  EXPECT_DOUBLE_EQ(pose.translation().x(), 0.5);
  EXPECT_TRUE(pose.linear().isApprox(
    Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitZ()).toRotationMatrix()));
  sm::BaseCoordinates expected;
  expected << -1.0, 0.0, 0.0, 0.0, 0.0, -0.5;
  EXPECT_TRUE(velocity.isApprox(expected));
  reference.sample(0.25, 0.0, pose, velocity);
  EXPECT_TRUE(velocity.isZero(0.0));
}

TEST_F(FramePoseReferenceTest, RejoinChecksBothPoseTolerances)
{
  const FramePoseReference reference(path_, goal_, options_);
  Eigen::Isometry3d pose;
  sm::BaseCoordinates velocity;
  reference.sample(0.5, 0.0, pose, velocity);
  pose.translation().y() += 0.5 * options_.rejoin_position_tolerance;
  EXPECT_TRUE(reference.rejoined(0.5, pose));
  pose.translation().y() += options_.rejoin_position_tolerance;
  EXPECT_FALSE(reference.rejoined(0.5, pose));
  pose.translation().y() = 0.0;
  pose.linear() = Eigen::AngleAxisd(
    0.5 + 2.0 * options_.rejoin_orientation_tolerance, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  EXPECT_FALSE(reference.rejoined(0.5, pose));
}

TEST_F(FramePoseReferenceTest, MeasuresProgressAndChecksTrackingTube)
{
  const FramePoseReference reference(path_, goal_, options_);
  Eigen::Isometry3d pose;
  sm::BaseCoordinates velocity;
  reference.sample(0.65, 0.0, pose, velocity);
  pose.translation().y() = 0.2;
  EXPECT_NEAR(reference.measuredProgress(0.2, pose), 0.65, 1e-12);
  EXPECT_NEAR(reference.measuredProgress(0.9, pose), 0.65, 1e-12);
  pose.translation().x() = 6.0;
  EXPECT_DOUBLE_EQ(reference.measuredProgress(0.9, pose), 1.0);
  EXPECT_NO_THROW(reference.checkTrackingTube(0.69, 0.65, 0.2));
  EXPECT_THROW(reference.checkTrackingTube(0.72, 0.65, 0.2), std::runtime_error);
  const sm::BaseCoordinates tracking_error = sm::BaseCoordinates::Constant(0.2);
  EXPECT_DOUBLE_EQ(reference.normalizedErrorSquared(tracking_error), 24.0);
}

TEST_F(FramePoseReferenceTest, PreservesProgressWhenPathMotionIsUnobservable)
{
  auto model = std::make_shared<WholeBodyModel>();
  model->configure("world", "base", "left", "right", {"l"}, {"r"}, {0, 1, 2, 3, 4, 5});
  FramePoseTask task;
  task.configure("base_pose", "FramePoseTask",
    {{"activation", rclcpp::Parameter("activation", std::vector<int64_t>{0, 1, 0, 0, 0, 0})}},
    TaskContext{model, {}});
  const FramePoseReference reference(path_, goal_, options_, &task);
  EXPECT_DOUBLE_EQ(reference.measuredProgress(0.25, path_.atProgress(0.75)), 0.25);
  EXPECT_NO_THROW(reference.checkTrackingTube(0.25, 0.25, 0.25));
  EXPECT_THROW(reference.checkTrackingTube(0.75, 0.25, 0.25), std::runtime_error);
}

TEST(FacingReferenceTest, SamplesOrientationAndDistancePhasesWithCyclicRoll)
{
  namespace facing = sm::facing;
  StpikAction::Goal goal;
  const facing::PureAxis left{0, 1}, right{0, -1};
  facing::Reference start{Eigen::Vector3d(std::cos(0.2), std::sin(0.2), 0.0),
    right.vector(), facing::kPi - 0.03, 0.10};
  facing::Reference split{left.vector(), right.vector(), -facing::kPi + 0.03, 0.10};
  auto end = split;
  end.distance = 0.16;
  facing::ToleranceRamp ramp;
  ramp.ramp = 1.0;
  goal.facing_path = facing::toMessage(left, right, {{0.0, start}, {0.5, split}, {1.0, end}}, ramp);
  goal.nominal_joints.points.resize(2);
  goal.nominal_joints.points.back().time_from_start.sec = 2;
  goal.path_tolerance.fill(0.05);
  goal.path_tolerance[5] = 0.005;
  goal.goal_tolerance = goal.path_tolerance;

  const FacingReference reference(goal, StpikOptions{}, 0.02, std::nullopt, {});
  const auto & geometry = reference.geometry();
  const auto turn = geometry.sample(0.25);
  EXPECT_NEAR(turn.left_axis.y(), std::sin(0.1), 1e-12);
  EXPECT_NEAR(std::abs(turn.roll), facing::kPi, 1e-12);
  EXPECT_DOUBLE_EQ(turn.distance, start.distance);
  const auto separate = geometry.command(0.75, -0.5);
  EXPECT_NEAR(separate.distance, 0.13, 1e-12);
  EXPECT_NEAR(separate.distance_rate, -0.06, 1e-12);
  EXPECT_DOUBLE_EQ(separate.roll_rate, 0.0);
  EXPECT_GT(geometry.tolerance(0.25)(0), geometry.tolerance(1.0)(0));
  EXPECT_DOUBLE_EQ(geometry.tolerance(0.25)(5), geometry.tolerance(1.0)(5));

  sm::ToolPoses measured;
  measured.right.translation().x() = separate.distance;
  measured.right.linear() = Eigen::AngleAxisd(0.03, Eigen::Vector3d::UnitX()).toRotationMatrix();
  EXPECT_NEAR(reference.measuredProgress(0.3, measured), 0.75, 1e-9);
  EXPECT_NEAR(reference.measuredProgress(0.6, measured), 0.75, 1e-9);
  EXPECT_NEAR(reference.measuredProgress(0.85, measured), 0.75, 1e-9);
  EXPECT_NO_THROW(reference.checkTrackingTube(0.78, 0.75, 0.6));
  EXPECT_THROW(reference.checkTrackingTube(0.85, 0.75, 0.6), std::runtime_error);
  EXPECT_TRUE(reference.rejoined(0.75, measured));
  EXPECT_FALSE(reference.rejoined(0.85, measured));

  measured.right.translation().x() = end.distance;
  measured.right.linear() = Eigen::AngleAxisd(-0.01, Eigen::Vector3d::UnitX()).toRotationMatrix();
  EXPECT_NEAR(geometry.error(1.0, measured).error(4), 0.04, 1e-12);
  EXPECT_NEAR(reference.normalizedErrorSquared(1.0, geometry.error(1.0, measured).error), 0.64, 1e-10);
  EXPECT_TRUE(reference.rejoined(1.0, measured));
  measured.right.linear() = Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitX()).toRotationMatrix();
  EXPECT_FALSE(reference.rejoined(1.0, measured));
}

TEST(ExplorationStrategyTest, GeneratesContinuationThenPhysicalGuidesAndSignedBasisColumns)
{
  Eigen::MatrixXd basis(2, 2);
  basis << 0.0, 1.0, 1.0, 0.0;
  std::vector<ExplorationCandidate> candidates;
  const auto collect = [&](const ExplorationCandidate & shot) {candidates.push_back(shot);};
  const auto available = [] {return false;};
  NominalStrategy().generate(collect, available);
  PhysicalProgressStrategy(0.4).generate(
    [&](const ExplorationCandidate & guide) {
      collect(guide);
      AxisStrategy(guide.progress, basis, 0.25).generate(collect, available);
    }, available);

  ASSERT_EQ(candidates.size(), 21u);
  EXPECT_TRUE(candidates.front().progress.follow_incumbent);
  EXPECT_DOUBLE_EQ(candidates.front().progress.speed, 1.0);
  EXPECT_FALSE(candidates.front().perturbation);
  size_t i = 1;
  for (double speed : {1.0, 0.5, 0.0, -0.5}) {
    const auto & guide = candidates[i++];
    EXPECT_FALSE(guide.progress.follow_incumbent);
    EXPECT_DOUBLE_EQ(guide.progress.speed, speed);
    EXPECT_FALSE(guide.perturbation);
    for (Eigen::Index col = 0; col < basis.cols(); ++col) {
      for (double sign : {1.0, -1.0}) {
        const auto & probe = candidates[i++];
        EXPECT_DOUBLE_EQ(probe.progress.speed, speed);
        EXPECT_FALSE(probe.progress.follow_incumbent);
        ASSERT_TRUE(probe.perturbation);
        EXPECT_EQ(*probe.perturbation, sign * 0.25 * basis.col(col));
      }
    }
  }
  const auto & retreat = candidates[16].progress;
  EXPECT_DOUBLE_EQ(retreat.at(0.7, 0.4, 1.0, 0.6), 0.6);
  EXPECT_DOUBLE_EQ(retreat.at(0.5, 0.4, 1.0, 0.6), 0.5);
}

TEST(ExplorationStrategyTest, ProgressPolicyFiltersPhysicalRatesAndConstrainsOtherProfiles)
{
  const auto rates = [](ProgressPolicy policy) {
      std::vector<double> result;
      PhysicalProgressStrategy(0.4, policy).generate(
        [&](const ExplorationCandidate & shot) {result.push_back(shot.progress.speed);},
        [] {return false;});
      return result;
    };
  EXPECT_EQ(rates(ProgressPolicy::Full), (std::vector<double>{1.0, 0.5, 0.0, -0.5}));
  EXPECT_EQ(rates(ProgressPolicy::Monotone), (std::vector<double>{1.0, 0.5, 0.0}));
  EXPECT_EQ(rates(ProgressPolicy::Hold), (std::vector<double>{0.0}));

  ProgressProfile follow{1.0, true};
  ASSERT_TRUE(applyProgressPolicy(ProgressPolicy::Hold, follow));
  EXPECT_DOUBLE_EQ(follow.speed, 0.0);
  EXPECT_FALSE(follow.follow_incumbent);
  EXPECT_EQ(parseProgressPolicy(""), ProgressPolicy::Full);
  EXPECT_THROW(parseProgressPolicy("unknown"), std::invalid_argument);
}

TEST(ExplorationStrategyTest, PreservesBudgetChecksAndZeroAdvance)
{
  std::vector<ExplorationCandidate> candidates;
  const auto collect = [&](const ExplorationCandidate & shot) {candidates.push_back(shot);};
  const auto expired = [&] {return !candidates.empty();};
  NominalStrategy().generate(collect, [] {return true;});
  PhysicalProgressStrategy(0.4).generate(collect, expired);
  ASSERT_EQ(candidates.size(), 1u);
  EXPECT_TRUE(candidates.front().progress.follow_incumbent);

  candidates.clear();
  PhysicalProgressStrategy(0.0).generate(collect, [] {return false;});
  ASSERT_EQ(candidates.size(), 1u);
  EXPECT_DOUBLE_EQ(candidates.front().progress.speed, 1.0);
  EXPECT_FALSE(candidates.front().progress.follow_incumbent);

  candidates.clear();
  const Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(2, 2);
  AxisStrategy({1.0, false}, basis, 0.25).generate(collect, expired);
  ASSERT_EQ(candidates.size(), 1u);
  ASSERT_TRUE(candidates.front().perturbation);
  EXPECT_EQ(*candidates.front().perturbation, 0.25 * basis.col(0));
}

TEST(ExplorationStrategyTest, ShiftsOnlyThePostureTargetInOffsetOrder)
{
  const std::vector<double> offsets{0.05, 0.1, 0.2};
  for (const double sign : {1.0, -1.0}) {
    std::vector<ExplorationCandidate> candidates;
    PostureStrategy(offsets, sign).generate(
      [&](const auto & candidate) {candidates.push_back(candidate);}, [] {return false;});
    ASSERT_EQ(candidates.size(), offsets.size());
    for (size_t i = 0; i < offsets.size(); ++i) {
      EXPECT_TRUE(candidates[i].progress.follow_incumbent);
      EXPECT_DOUBLE_EQ(candidates[i].progress.speed, 1.0);
      EXPECT_DOUBLE_EQ(candidates[i].posture_offset, sign * offsets[i]);
      EXPECT_FALSE(candidates[i].perturbation);
    }
  }
}

TEST(ExplorationStrategyTest, RandomDirectionsAreSeededAndStayInTheBasis)
{
  const Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(3, 2);
  const auto collect = [&](uint32_t seed) {
      std::vector<Eigen::VectorXd> directions;
      FreeRandomStrategy(basis, 0.3, 5, seed).generate(
        [&](const auto & candidate) {directions.push_back(*candidate.perturbation);},
        [] {return false;});
      return directions;
    };
  const auto first = collect(13);
  ASSERT_EQ(first.size(), 5u);
  EXPECT_EQ(first, collect(13));
  EXPECT_NE(first, collect(14));
  std::mt19937 engine(13);
  std::normal_distribution<double> gaussian;
  const double scale = 0.3 / std::sqrt(2.0);
  for (const auto & direction : first) {
    EXPECT_DOUBLE_EQ(direction(0), scale * gaussian(engine));
    EXPECT_DOUBLE_EQ(direction(1), scale * gaussian(engine));
    EXPECT_DOUBLE_EQ(direction(2), 0.0);
  }
}

TEST(ExplorationStrategyTest, CapsCombinationsAndVisitsBothSignsOfEachSingularVector)
{
  const Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(3, 3);
  std::vector<Eigen::VectorXd> directions;
  const auto collect = [&](const auto & candidate) {directions.push_back(*candidate.perturbation);};
  const auto available = [] {return false;};
  const double amplitude = 0.5;
  FreeCombinationStrategy(basis, amplitude, 5).generate(collect, available);
  ASSERT_EQ(directions.size(), 5u);
  const double a = amplitude / std::sqrt(2.0);
  EXPECT_EQ(directions[0], Eigen::Vector3d(a, a, 0));
  EXPECT_EQ(directions[1], Eigen::Vector3d(-a, -a, 0));
  EXPECT_EQ(directions[2], Eigen::Vector3d(a, -a, 0));
  EXPECT_EQ(directions[3], Eigen::Vector3d(-a, a, 0));
  EXPECT_EQ(directions[4], Eigen::Vector3d(a, 0, a));
  directions.clear();
  Eigen::MatrixXd singular_directions(3, 3);
  singular_directions << basis.col(2), -basis.col(0), basis.col(1);
  SvdStrategy(singular_directions, amplitude, 2).generate(collect, available);
  ASSERT_EQ(directions.size(), 4u);
  EXPECT_EQ(directions[0], amplitude * basis.col(2));
  EXPECT_EQ(directions[1], -amplitude * basis.col(2));
  EXPECT_EQ(directions[2], -amplitude * basis.col(0));
  EXPECT_EQ(directions[3], amplitude * basis.col(0));
  directions.clear();
  CostGradientStrategy([] {return Eigen::Vector3d(0, -3, 0);}, amplitude)
  .generate(collect, available);
  ASSERT_EQ(directions.size(), 1u);
  EXPECT_EQ(directions.front(), Eigen::Vector3d(0, -amplitude, 0));
}

TEST(ExplorationStrategyTest, ReprojectedPhysicalDirectionsPreserveThePrefix)
{
  HierarchySolver solver;
  solver.configure(4);
  TaskComputation task;
  task.active = true;
  task.jacobian.resize(2, 4);
  task.jacobian << 1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0;
  task.desired_velocity = Eigen::Vector2d::Zero();
  HierarchySolver::Prefix prefix;
  prefix.before_task = 1;
  prefix.scales = Eigen::Vector4d(0.1, 0.2, 0.5, 1.0);
  const TaskComputation inactive;
  solver.solve({task, inactive}, nullptr, 1e-6, &prefix);
  const Eigen::Vector4d d(1.0, -2.0, 0.5, 3.0);
  ASSERT_EQ(prefix.basis.cols(), 2);
  const Eigen::MatrixXd scaled_prefix = task.jacobian * prefix.scales.asDiagonal();
  EXPECT_LE((scaled_prefix * prefix.basis * (prefix.basis.transpose() * d)).norm(), 1e-12);
}

TEST(ExplorationStrategyTest, ProjectionRatioCoversAlignedOrthogonalMixedAndZeroTargets)
{
  const Eigen::MatrixXd basis = Eigen::Vector3d::UnitX();
  EXPECT_DOUBLE_EQ(projectionRatio(basis, Eigen::Vector3d(2, 0, 0)), 1.0);
  EXPECT_DOUBLE_EQ(projectionRatio(basis, Eigen::Vector3d(0, 2, 0)), 0.0);
  EXPECT_DOUBLE_EQ(projectionRatio(basis, Eigen::Vector3d(3, 4, 0)), 0.6);
  EXPECT_DOUBLE_EQ(projectionRatio(basis, Eigen::Vector3d::Zero()), 1.0);
  EXPECT_DOUBLE_EQ(projectionRatio(Eigen::MatrixXd(3, 0), Eigen::Vector3d::UnitX()), 0.0);
}

TEST(ExplorationStrategyTest, AdaptiveOrderAndBudgetWeightsUseDiagnosticsAndSuccessHistory)
{
  const std::vector<std::string> names{"nominal", "svd", "free_random", "forward_posture",
    "backward_posture", "physical_progress"};
  const std::vector<uint32_t> zeros(names.size(), 0);
  auto order = adaptiveStrategyOrder(names, zeros, 0.9, 0.8, 0.1, 1e-6);
  ASSERT_EQ(order.size(), 5u);
  EXPECT_EQ(order[0].index, 3u);
  EXPECT_EQ(order[1].index, 4u);
  EXPECT_NEAR(order[0].weight, 4.6, 1e-12);
  EXPECT_NEAR(order[2].weight, 1.4, 1e-12);
  EXPECT_DOUBLE_EQ(order.back().weight, 1.0);

  order = adaptiveStrategyOrder(names, zeros, 0.1, 0.2, 0.0, 1e-6);
  EXPECT_EQ(order[0].index, 1u);
  EXPECT_EQ(order[1].index, 2u);
  EXPECT_DOUBLE_EQ(order[0].weight, 6.0);
  auto history = zeros;
  history[2] = 3;
  const auto learned = adaptiveStrategyOrder(names, history, 0.1, 0.2, 0.0, 1e-6);
  EXPECT_EQ(learned.front().index, 2u);
  EXPECT_NEAR(learned.front().weight, 6.0 * (1.0 + std::log(4.0)), 1e-12);
  EXPECT_GT(learned.front().weight / (learned.front().weight + learned[1].weight), 0.5);

  const auto backward_only = adaptiveStrategyOrder(
    {"backward_posture", "free_random"}, {0, 0}, 0.95, 0.2, 0.1, 1e-6);
  EXPECT_EQ(backward_only.front().index, 1u);
}
}  // namespace
}  // namespace task_priority_kinematic_control
