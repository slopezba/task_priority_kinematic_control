#include "task_priority_kinematic_control/core/nominal_trajectory.hpp"
#include "task_priority_kinematic_control/core/stpik_check_io.hpp"
#include "task_priority_kinematic_control/core/task_manager.hpp"
#include "task_priority_kinematic_control/kinematics/kdl_kinematics_backend.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/end_effector_position_task.hpp"
#include "task_priority_kinematic_control/tasks/frame_position_norm_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/frame_orientation_norm_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/self_collision_avoidance_task.hpp"
#include "task_priority_kinematic_control/tasks/stabilize_limits_task.hpp"
#include "sura_manipulation_actions/cartesian_pose_path.hpp"
#include "sura_manipulation_actions/progress_nominal.hpp"
#include "sura_manipulation_actions/facing_timing.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"
#include "sura_manipulation_actions/cartesian_tracking.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <limits>
#include <thread>

namespace task_priority_kinematic_control
{
namespace
{
constexpr char robot[] = R"(
<robot name="nominal_fixture">
  <link name="base"/><link name="left"/><link name="right"/>
  <link name="left_end"/><link name="right_end"/>
  <joint name="l" type="prismatic"><parent link="base"/><child link="left"/>
    <axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
  <joint name="r" type="prismatic"><parent link="base"/><child link="right"/>
    <origin xyz="0.09 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
  <joint name="le" type="fixed"><parent link="left"/><child link="left_end"/><origin xyz="0 0 0.1"/></joint>
  <joint name="re" type="fixed"><parent link="right"/><child link="right_end"/><origin xyz="0 0 0.1"/></joint>
</robot>)";

class RobotNominalTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    model = std::make_shared<WholeBodyModel>();
    model->configure("world", "base", "left", "right", {"l"}, {"r"}, {0, 1, 2, 3, 4, 5});
    backend = std::make_shared<KDLKinematicsBackend>();
    backend->configure(*model, robot, rclcpp::get_logger("robot_nominal_test"));
    state.joints_valid = state.navigation_valid = state.ros_time_valid = true;
    state.ros_time_ns = 1000000000LL;
    state.joint_positions = state.joint_velocities = Eigen::VectorXd::Zero(2);
    backend->update(state);
    solver.configure(model->total_dofs());
    solver.set_velocity_limits(Eigen::VectorXd::Constant(model->total_dofs(), 1.0));
    context = TaskContext{model, backend};
  }
  std::shared_ptr<RobotNominalTask> nominal_task(const std::vector<std::string> & sync = {})
  {
    auto task = std::make_shared<RobotNominalTask>();
    task->configure("robot_nominal", "task_priority_kinematic_control/RobotNominalTask", {
      {"gain", rclcpp::Parameter("gain", std::vector<double>(model->total_dofs(), 1.0))},
      {"joint_command_timeout", rclcpp::Parameter("joint_command_timeout", 0.05)},
      {"sync_tasks", rclcpp::Parameter("sync_tasks", sync)}}, context);
    return task;
  }
  std::shared_ptr<WholeBodyModel> model;
  KinematicsBackendPtr backend;
  HierarchySolver solver;
  WholeBodyState state;
  TaskContext context;
};

TEST_F(RobotNominalTest, StreamsRowsAndExpires)
{
  auto task = nominal_task();
  EXPECT_FALSE(task->update(state, *backend).active);
  RobotNominalTask::Coordinates base;
  base << 0.1, -0.2, 0.3, 0.0, 0.0, 0.4;
  RobotNominalTask::Coordinates rates = RobotNominalTask::Coordinates::Zero();
  rates(0) = 0.05;
  std::string message;
  ASSERT_TRUE(task->set_reference(base, rates, Eigen::Vector2d(0.5, -0.5), Eigen::Vector2d(0.1, 0.0), message))
    << message;
  const auto out = task->update(state, *backend);
  ASSERT_TRUE(out.active);
  // Roll and pitch are inactive by default: x, y, z, yaw and both joints.
  ASSERT_EQ(out.jacobian.rows(), 6);
  EXPECT_NEAR(out.error(0), 0.1, 1e-12);
  EXPECT_NEAR(out.error(3), 0.4, 1e-12);
  EXPECT_NEAR(out.error(4), 0.5, 1e-12);
  EXPECT_NEAR(out.feedforward(0), 0.05, 1e-12);
  EXPECT_NEAR(out.feedforward(4), 0.1, 1e-12);
  EXPECT_DOUBLE_EQ(out.jacobian(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(out.jacobian(4, 6), 1.0);
  EXPECT_DOUBLE_EQ(out.jacobian(5, 7), 1.0);
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_FALSE(task->update(state, *backend).active);
  EXPECT_FALSE(task->has_live_reference());
}

TEST_F(RobotNominalTest, ReferenceSynchronizesHolds)
{
  auto base_hold = std::make_shared<FramePoseTask>();
  base_hold->configure("base_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "base")}}, context);
  auto arm_hold = std::make_shared<JointNominalTask>();
  arm_hold->configure("left_arm_nominal", "JointNominalTask", {
    {"joint_names", rclcpp::Parameter("joint_names", std::vector<std::string>{"l"})}}, context);
  auto task = nominal_task({"base_pose", "left_arm_nominal"});
  std::vector<std::shared_ptr<TaskBase>> tasks{base_hold, arm_hold, task};
  sura_manipulation_actions::msg::RobotNominalReference reference;
  reference.header.frame_id = "world";
  reference.base_pose.position.x = 0.3;
  reference.base_pose.orientation.w = 1.0;
  reference.joint_names = {"r", "l"};
  reference.positions = {0.2, 0.7};
  reference.velocities = {0.0, 0.0};
  std::string message;
  ASSERT_TRUE(apply_robot_nominal_reference(tasks, *task, reference, message)) << message;
  EXPECT_NEAR(arm_hold->current_target().at(0), 0.7, 1e-12);
  EXPECT_NEAR(base_hold->current_target().at(0), 0.3, 1e-12);
  EXPECT_NEAR(task->joint_target()(1), 0.2, 1e-12);
  reference.joint_names = {"l"};
  reference.positions = {0.1};
  reference.velocities = {0.0};
  EXPECT_FALSE(apply_robot_nominal_reference(tasks, *task, reference, message));
}

TEST_F(RobotNominalTest, MaskedBaseReferenceCommandsOnlyArmsAndKeepsTheBaseHold)
{
  auto base_hold = std::make_shared<FramePoseTask>();
  base_hold->configure("base_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "base")}}, context);
  base_hold->update(state, *backend);
  base_hold->capture_measured_target(Eigen::Isometry3d::Identity());
  auto arm_hold = std::make_shared<JointNominalTask>();
  arm_hold->configure("left_arm_nominal", "JointNominalTask", {
    {"joint_names", rclcpp::Parameter("joint_names", std::vector<std::string>{"l"})}}, context);
  auto task = nominal_task({"base_pose", "left_arm_nominal"});
  std::vector<std::shared_ptr<TaskBase>> tasks{base_hold, arm_hold, task};
  const auto held = base_hold->current_target();
  sura_manipulation_actions::msg::RobotNominalReference reference;
  reference.header.frame_id = "world";
  reference.base_pose.position.x = 0.3;
  reference.base_pose.orientation.w = 1.0;
  reference.joint_names = {"l", "r"};
  reference.positions = {0.7, 0.2};
  reference.velocities = {0.1, 0.0};
  reference.activation = {false, false, false, false, false, false, true, true};
  std::string message;
  ASSERT_TRUE(apply_robot_nominal_reference(tasks, *task, reference, message)) << message;
  EXPECT_TRUE(task->base_masked());
  EXPECT_EQ(base_hold->current_target(), held);
  EXPECT_NEAR(arm_hold->current_target().at(0), 0.7, 1e-12);
  auto out = task->update(state, *backend);
  ASSERT_TRUE(out.active);
  ASSERT_EQ(out.jacobian.rows(), 2);
  EXPECT_TRUE(out.jacobian.leftCols(6).isZero());
  EXPECT_NEAR(out.error(0), 0.7, 1e-12);
  EXPECT_NEAR(out.feedforward(0), 0.1, 1e-12);
  // The mask only removes rows: roll and pitch stay disabled by the configuration.
  reference.activation.assign(8, true);
  ASSERT_TRUE(apply_robot_nominal_reference(tasks, *task, reference, message)) << message;
  EXPECT_EQ(task->update(state, *backend).jacobian.rows(), 6);
  EXPECT_NEAR(base_hold->current_target().at(0), 0.3, 1e-12);
  // An empty mask is the previous behaviour; a wrong size is rejected.
  reference.activation.clear();
  ASSERT_TRUE(apply_robot_nominal_reference(tasks, *task, reference, message)) << message;
  EXPECT_FALSE(task->base_masked());
  reference.activation = {true, true};
  EXPECT_FALSE(apply_robot_nominal_reference(tasks, *task, reference, message));
}

TEST_F(RobotNominalTest, SamplerBuildsConsistentRestToRestMessages)
{
  std::vector<double> times{0.0, 0.5, 1.0};
  std::vector<sura_manipulation_actions::BaseCoordinates> base(3, sura_manipulation_actions::BaseCoordinates::Zero());
  base[1](0) = 0.1; base[2](0) = 0.2; base[2](5) = 0.3;
  std::vector<Eigen::VectorXd> joints{Eigen::Vector2d(0, 0), Eigen::Vector2d(0.2, 0), Eigen::Vector2d(0.4, 0.1)};
  trajectory_msgs::msg::JointTrajectory joint_msg;
  trajectory_msgs::msg::MultiDOFJointTrajectory base_msg;
  std::string error;
  ASSERT_TRUE(sura_manipulation_actions::buildWholeBodyNominal(times, base, joints, {"l", "r"}, "world",
    joint_msg, base_msg, error)) << error;
  sura_manipulation_actions::WholeBodyNominal nominal;
  ASSERT_TRUE(nominal.init(joint_msg, base_msg, error)) << error;
  sura_manipulation_actions::WholeBodyNominalSample sample;
  ASSERT_TRUE(nominal.sample(0.5, sample, error)) << error;
  EXPECT_NEAR(sample.base(0), 0.1, 1e-9);
  EXPECT_NEAR(sample.joints(0), 0.2, 1e-9);
  EXPECT_NEAR(sample.base_rates(0), 0.2, 1e-9);
  ASSERT_TRUE(nominal.sample(2.0, sample, error));
  EXPECT_NEAR(sample.base(5), 0.3, 1e-9);
  EXPECT_NEAR(sample.joint_velocities.norm(), 0.0, 1e-12);
}

class NominalPlannerTest : public RobotNominalTest
{
protected:
  void SetUp() override
  {
    RobotNominalTest::SetUp();
    auto limits = std::make_shared<JointLimitsTask>();
    limits->configure("joint_limits", "JointLimitsTask", {
      {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1, -1})},
      {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1, 1})}}, context);
    auto level = std::make_shared<FramePoseTask>();
    level->configure("stabilize", "FramePoseTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "base")},
      {"roll_pitch_control", rclcpp::Parameter("roll_pitch_control", true)},
      {"activation", rclcpp::Parameter("activation", std::vector<int64_t>{0, 0, 0, 1, 1, 0})}}, context);
    pose = std::make_shared<FramePoseTask>();
    pose->configure("left_pose", "FramePoseTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "left")},
      {"gain", rclcpp::Parameter("gain", std::vector<double>(6, 2.0))}}, context);
    auto base_hold = std::make_shared<FramePoseTask>();
    base_hold->configure("base_pose", "FramePoseTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "base")},
      {"activation", rclcpp::Parameter("activation", std::vector<int64_t>{1, 1, 1, 0, 0, 1})}}, context);
    for (const auto & task : std::vector<std::shared_ptr<TaskBase>>{limits, level, pose, base_hold}) {
      task->update(state, *backend);
    }
    robot_nominal = nominal_task({"base_pose"});
    tasks = {limits, level, pose, base_hold, robot_nominal};
  }
  Preparation::Goal request(double displacement, double duration)
  {
    const auto start = backend->get_frame_state("left").pose;
    auto target = start;
    target.translation().z() += displacement;
    target.translation().x() += 0.5 * displacement;
    sura_manipulation_actions::CartesianPosePath path;
    std::string reason;
    EXPECT_TRUE(path.init(start, target, 1, 1, 1, 1, 0.01, 0.05, 10000, reason)) << reason;
    Preparation::Goal out;
    out.trajectory = path.descriptor("world");
    out.trajectory.duration = duration;
    out.task_id = "left_pose"; out.tip_frame = "left";
    out.tolerance_orientation.w = 1.0;
    out.path_tolerance = {0.02, 0.02, 0.02, 0.3, 0.3, 0.3};
    out.goal_tolerance = {0.003, 0.003, 0.003, 0.03, 0.03, 0.03};
    out.goal_time_tolerance = 1.0;
    out.full_trajectory = true;
    return out;
  }
  void add_position_hold(const std::string & frame, const std::vector<int64_t> & axes)
  {
    auto hold = std::make_shared<FramePositionNormLimitsTask>();
    hold->configure(frame + "_position_norm", "FramePositionNormLimitsTask", {
      {"frame_id", rclcpp::Parameter("frame_id", frame)},
      {"axes", rclcpp::Parameter("axes", axes)},
      {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.05})},
      {"activation_margin", rclcpp::Parameter("activation_margin", std::vector<double>{0.01})},
      {"release_margin", rclcpp::Parameter("release_margin", std::vector<double>{0.02})},
      {"gain", rclcpp::Parameter("gain", std::vector<double>{0.0})}}, context);
    hold->update(state, *backend);
    tasks.insert(tasks.end() - 1, hold);
  }

  Eigen::Vector3d knot_position(const Eigen::VectorXd & knot, const std::string & frame)
  {
    auto measured = state;
    measured.base_position = knot.head<3>();
    measured.base_rpy = knot.segment<3>(3);
    measured.joint_positions = knot.tail(state.joint_positions.size());
    return backend->compute_frame_state(measured, frame).pose.translation();
  }

  StpikSnapshot snapshot() {return StpikTaskAccess::capture(state, model, backend, solver, tasks);}
  std::shared_ptr<FramePoseTask> pose;
  std::shared_ptr<RobotNominalTask> robot_nominal;
  std::vector<std::shared_ptr<TaskBase>> tasks;
};

TEST(NominalOptionsTest, EqualityToleranceDefaultsToTwoCentimetresAndRejectsInvalidValues)
{
  NominalOptions options;
  EXPECT_DOUBLE_EQ(options.equality_tolerance, 0.02);
  std::string reason;
  EXPECT_TRUE(options.valid(reason)) << reason;
  for (double tolerance : {0.0, -0.01, std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN()})
  {
    options.equality_tolerance = tolerance;
    EXPECT_FALSE(options.valid(reason));
    EXPECT_NE(reason.find("equality tolerance"), std::string::npos);
  }
}

TEST(PostureCostOptionsTest, LooksUpEachWeightByTaskId)
{
  PostureCostOptions options;
  options.joints = 2.0;
  options.task_weights["left_position_norm"] = 3.0;
  options.task_activation_weights["left_position_norm"] = 1.0;
  options.task_preferred_margin_weights["left_position_norm"] = 0.0;
  const auto hold = options.weights("left_position_norm");
  EXPECT_DOUBLE_EQ(hold.margin, 3.0);
  EXPECT_DOUBLE_EQ(hold.activation_time, 1.0);
  EXPECT_DOUBLE_EQ(hold.preferred_margin, 0.0);
  const auto defaults = options.weights("right_position_norm");
  EXPECT_DOUBLE_EQ(defaults.margin, 1.0);
  EXPECT_DOUBLE_EQ(defaults.activation_time, 0.01);
  EXPECT_DOUBLE_EQ(defaults.preferred_margin, 0.1);
  EXPECT_DOUBLE_EQ(options.weights("joint_limits").margin, 2.0);
}

TEST(PostureCostOptionsTest, ReadsNamedOverridesAndLiveChanges)
{
  auto context = std::make_shared<rclcpp::Context>();
  context->init(0, nullptr);
  rclcpp::Node node("posture_cost_options_test", rclcpp::NodeOptions().context(context)
    .parameter_overrides({rclcpp::Parameter("posture.task_weights.left_position_norm", 2.0)}));
  node.declare_parameter("task_ids", std::vector<std::string>{"left_position_norm", "joint_limits"});
  StpikCheckIO::declare_parameters(&node);
  const auto initial = StpikCheckIO::read_options(&node);
  auto hold = initial.cost.weights("left_position_norm");
  EXPECT_DOUBLE_EQ(hold.margin, 2.0);
  EXPECT_DOUBLE_EQ(hold.activation_time, 0.01);
  EXPECT_DOUBLE_EQ(hold.preferred_margin, 0.1);
  EXPECT_DOUBLE_EQ(initial.cost.weights("unnamed_hold").margin, 1.0);

  ASSERT_TRUE(node.set_parameters_atomically({
    rclcpp::Parameter("posture.task_activation_weights.left_position_norm", 1.0),
    rclcpp::Parameter("posture.task_preferred_margin_weights.left_position_norm", 0.25),
    rclcpp::Parameter("posture.joint_weight", 3.0),
    rclcpp::Parameter("posture.activation_time_weight", 0.02)}).successful);
  const auto updated = StpikCheckIO::read_options(&node);
  hold = updated.cost.weights("left_position_norm");
  EXPECT_DOUBLE_EQ(hold.margin, 2.0);
  EXPECT_DOUBLE_EQ(hold.activation_time, 1.0);
  EXPECT_DOUBLE_EQ(hold.preferred_margin, 0.25);
  EXPECT_DOUBLE_EQ(updated.cost.weights("joint_limits").margin, 3.0);
  EXPECT_DOUBLE_EQ(updated.cost.weights("joint_limits").activation_time, 0.02);

  ASSERT_TRUE(node.set_parameter(
    rclcpp::Parameter("posture.task_activation_weights.left_position_norm", 0.5)).successful);
  EXPECT_NE(updated.configuration_key(), StpikCheckIO::read_options(&node).configuration_key());
  ASSERT_TRUE(node.set_parameter(
    rclcpp::Parameter("posture.task_weights.left_position_norm", -1.0)).successful);
  EXPECT_THROW(StpikCheckIO::read_options(&node), std::invalid_argument);
}

TEST(NominalPreferenceTest, ComparesValidatedActivationBeforeCost)
{
  using sura_manipulation_actions::NominalPreference;
  using sura_manipulation_actions::preferNominal;
  const double tie = NominalOptions{}.activation_tie_tolerance;
  EXPECT_EQ(preferNominal(0.5, 2.0, 1.0, 1.0, tie), NominalPreference::Activation);
  EXPECT_EQ(preferNominal(1.0, 2.0, 1.0, 1.0, tie), NominalPreference::Keep);
  EXPECT_EQ(preferNominal(1.0 + tie / 2.0, 0.5, 1.0, 1.0, tie), NominalPreference::Cost);
  EXPECT_EQ(preferNominal(1.0 + 2.0 * tie, 0.5, 1.0, 1.0, tie), NominalPreference::Keep);
}

TEST_F(NominalPlannerTest, FullRankPostureReturnsTheMeasuredState)
{
  auto right = std::make_shared<FramePoseTask>();
  right->configure("right_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "right")}}, context);
  right->capture_measured_target(backend->get_frame_state("right").pose);
  tasks.insert(tasks.begin() + 2, right);
  state.joint_positions(1) = 0.9;
  backend->update(state);
  right->capture_measured_target(backend->get_frame_state("right").pose);
  const auto plan = optimize_posture(snapshot(), request(0.0, 1.0), {}, {}, {}, {});
  EXPECT_FALSE(plan.move);
  EXPECT_EQ(plan.summary.level, "stpik");
  EXPECT_NE(plan.summary.kept_reason.find("no null space"), std::string::npos);
  EXPECT_TRUE(plan.target.joint_positions.isApprox(state.joint_positions));
  EXPECT_DOUBLE_EQ(plan.summary.cost, plan.summary.baseline_cost);
}

TEST_F(NominalPlannerTest, ZeroBudgetsReturnTheValidatedRollout)
{
  const auto goal = request(0.0, 1.0);
  PostureOptions ip;
  NominalOptions wt;
  ip.budget = wt.budget = 0.0;
  const auto posture = optimize_posture(snapshot(), goal, {}, ip, {}, {});
  EXPECT_FALSE(posture.move);
  EXPECT_EQ(posture.summary.level, "stpik");
  EXPECT_DOUBLE_EQ(posture.summary.cost, posture.summary.baseline_cost);
  const auto plan = optimize_nominal_trajectory(posture, wt, {}, {});
  EXPECT_EQ(plan.validation.outcome, plan.validation.SUCCESS) << plan.validation.message;
  EXPECT_EQ(plan.method, "stpik_rollout");
  EXPECT_TRUE(plan.joints.points.empty());
  EXPECT_NEAR(plan.cost, posture.summary.cost, 1e-12);
}

TEST_F(NominalPlannerTest, GlobalSamplingEscapesAStationaryLocalPosture)
{
  // Cartesian motion lifts the base. The other arm can lower its hold point ahead of time,
  // but at rest the hold is centered and the posture cost has zero descent direction.
  std::string vertical_robot = robot;
  const auto right_axis = vertical_robot.find("<axis xyz=\"0 1 0\"/>");
  ASSERT_NE(right_axis, std::string::npos);
  vertical_robot.replace(right_axis, std::string("<axis xyz=\"0 1 0\"/>").size(), "<axis xyz=\"0 0 1\"/>");
  backend->configure(*model, vertical_robot, rclcpp::get_logger("posture_sampling_test"));
  backend->update(state);
  auto cap = solver.velocity_limits();
  cap(model->right_offset()) = 0.06;
  solver.set_velocity_limits(cap);

  add_position_hold("right", {0, 0, 1});

  const auto goal = request(0.04, 2.0);
  StpikOptions simulation;
  simulation.dt = 0.02;
  simulation.screening_dt = 0.05;
  simulation.cost.task_activation_weights["right_position_norm"] = 1.0;
  PostureOptions ip;
  ip.duration = 2.0;
  ip.joint_tolerance = 0.005;
  ip.radius = 0.025;
  ip.samples = 0;
  const auto local = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(local.summary.level, "stpik") << local.summary.kept_reason;
  ASSERT_GT(local.summary.cost, 0.0);
  ip.samples = 24;
  ip.refine_best = 1;
  const auto global = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(global.summary.level, "ip") << global.summary.kept_reason;
  ASSERT_FALSE(global.sampled_seeds.empty());
  EXPECT_LE(global.sampled_seeds.size(), global.options.nominal_seeds);
  for (const auto & seed : global.sampled_seeds) {
    EXPECT_GE(seed.path.size(), 2u);
    EXPECT_FALSE(seed.trace.times.empty());
  }
  EXPECT_EQ(global.summary.start_posture_source, "ip_sampled");
  EXPECT_GT(global.summary.samples_evaluated, global.summary.ip_candidates_validated);
  EXPECT_EQ(global.summary.ip_candidates_validated, ip.refine_best);
  EXPECT_GT(global.summary.ip_sampling_seconds, 0.0);
  EXPECT_GT(global.summary.ip_refinement_seconds, 0.0);
  EXPECT_GT(global.summary.ip_validation_seconds, 0.0);
  EXPECT_GT(global.summary.transition_movement_cost, 0.0);
  EXPECT_LT(global.target.joint_positions(1), 0.0);
  EXPECT_LT(global.summary.cost, local.summary.cost);
  const auto report = recheck_posture(global, {});
  ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
  EXPECT_NEAR(report.cost, global.summary.cost, 1e-8);
}

TEST_F(NominalPlannerTest, NominalKeepsTheHoldInsideTheActivationRadius)
{
  add_position_hold("right", {0, 1, 0});
  state.joint_positions(1) = 0.039;
  backend->update(state);
  StpikOptions simulation;
  simulation.dt = 0.02;
  simulation.screening_dt = 0.05;
  simulation.cost.task_weights["right_position_norm"] = 0.0;
  simulation.cost.task_activation_weights["right_position_norm"] = 0.0;
  simulation.cost.task_preferred_margin_weights["right_position_norm"] = 0.0;
  const auto goal = request(0.0, 1.0);
  PostureOptions ip;
  ip.budget = 0.0;
  const auto incumbent = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik");
  const auto wt = optimize_nominal_trajectory(incumbent, {}, {}, {});
  ASSERT_FALSE(wt.joints.points.empty()) << wt.kept_reason;
  EXPECT_GT(wt.cost, incumbent.summary.cost);
  EXPECT_LT(wt.planned_activation, wt.incumbent_activation - NominalOptions{}.activation_tie_tolerance);
  EXPECT_GT(wt.prevention_before, 0.0);
  EXPECT_NEAR(wt.prevention_after, 0.0, 1e-7);
  EXPECT_EQ(wt.relaxation_step, 0);
  EXPECT_EQ(wt.seed, "incumbent");
  for (const auto & knot : wt.knots) {
    EXPECT_LE(std::abs(knot_position(knot, "right").y()), NominalOptions{}.hold_band + 3e-5);
  }
  EXPECT_DOUBLE_EQ(wt.validation.set_based_active_percent, 0.0);
}

TEST_F(NominalPlannerTest, PreventsActivationDuringTheCartesianRollout)
{
  std::string vertical_robot = robot;
  const auto right_axis = vertical_robot.find("<axis xyz=\"0 1 0\"/>");
  ASSERT_NE(right_axis, std::string::npos);
  vertical_robot.replace(right_axis, std::string("<axis xyz=\"0 1 0\"/>").size(), "<axis xyz=\"0 0 1\"/>");
  backend->configure(*model, vertical_robot, rclcpp::get_logger("nominal_prevention_test"));
  backend->update(state);
  add_position_hold("right", {0, 0, 1});

  auto goal = request(0.044, 2.0);
  goal.path_tolerance[2] = goal.goal_tolerance[2] = 0.002;
  StpikOptions simulation;
  simulation.dt = 0.02;
  simulation.screening_dt = 0.05;
  simulation.cost.task_weights["right_position_norm"] = 0.0;
  simulation.cost.task_activation_weights["right_position_norm"] = 0.0;
  simulation.cost.task_preferred_margin_weights["right_position_norm"] = 0.0;
  PostureOptions ip;
  ip.budget = 0.0;
  const auto incumbent = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik");
  ASSERT_GT(incumbent.summary.set_based_active_percent, 0.0);
  const auto wt = optimize_nominal_trajectory(incumbent, {}, {}, {});
  ASSERT_FALSE(wt.joints.points.empty()) << wt.kept_reason;
  EXPECT_LT(wt.planned_activation, wt.incumbent_activation - NominalOptions{}.activation_tie_tolerance);
  EXPECT_DOUBLE_EQ(wt.validation.set_based_active_percent, 0.0);
}

TEST_F(NominalPlannerTest, RecoversLongSeedWithStartDriftAndAnActivatingHold)
{
  std::string vertical_robot = robot;
  const std::string lateral_axis = "<axis xyz=\"0 1 0\"/>";
  const auto right_axis = vertical_robot.find(lateral_axis);
  ASSERT_NE(right_axis, std::string::npos);
  vertical_robot.replace(right_axis, lateral_axis.size(), "<axis xyz=\"0 0 1\"/>");
  backend->configure(*model, vertical_robot, rclcpp::get_logger("long_nominal_test"));
  StpikOptions simulation;
  simulation.dt = 0.05;
  // The measured pitch is inside the tilt limits. The perturbed seed
  // crosses the upper bound by a milliradian with its start base locked.
  auto tilt = std::make_shared<StabilizeLimitsTask>();
  tilt->configure("stabilize_limits", "StabilizeLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-0.3, -0.3})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{0.3, 0.003})},
    {"alpha", rclcpp::Parameter("alpha", 0.0005)},
    {"delta", rclcpp::Parameter("delta", 0.001)}}, context);
  tasks.insert(tasks.begin() + 1, tilt);
  backend->update(state);
  add_position_hold("right", {0, 0, 1});
  constexpr double duration = 15.0;
  auto goal = request(0.044, duration);
  goal.trajectory.target_pose.position.x = goal.trajectory.start_pose.position.x;
  goal.path_tolerance[2] = goal.goal_tolerance[2] = 0.002;
  PostureOptions ip;
  ip.budget = 0.0;
  auto incumbent = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik") << incumbent.summary.kept_reason;
  ASSERT_GT(incumbent.summary.set_based_active_percent, 0.0);

  // Perturb the sampled start as an imperfectly settled IP rollout could do.
  // Keep the 15 s continuation from the validated measured-start check.
  incumbent.target.base_rpy.y() += 0.004;
  incumbent.target.joint_positions(0) -= 0.002;
  incumbent.target.joint_positions(1) += 0.029;
  NominalOptions options;
  options.budget = 30.0;
  options.equality_bands["left_pose"] = 1e-5;
  options.global_fallback = false;
  std::vector<std::string> phases;
  const auto wt = optimize_nominal_trajectory(incumbent, options, {},
    [&](const std::string & phase) {phases.push_back(phase);});
  ASSERT_FALSE(wt.joints.points.empty()) << wt.kept_reason;
  EXPECT_EQ(wt.knots.size(), 61u);
  EXPECT_EQ(wt.relaxation_step, 0);
  EXPECT_NEAR(wt.knots.front()(6), state.joint_positions(0), 10.0 * simulation.numerical_tolerance);
  for (const auto & knot : wt.knots) {
    EXPECT_LE(std::abs(knot_position(knot, "right").z()), options.hold_band + 3e-5);
  }
  EXPECT_EQ(wt.validation.outcome, wt.validation.SUCCESS) << wt.validation.message;
  EXPECT_DOUBLE_EQ(wt.validation.set_based_active_percent, 0.0);
  ASSERT_FALSE(phases.empty());
  EXPECT_NE(phases.front().find("locked start correction 0.004"), std::string::npos);
  EXPECT_NE(phases.front().find("safe true"), std::string::npos);
  EXPECT_NE(wt.selection_reason.find("incumbent step0"), std::string::npos);
}

TEST_F(NominalPlannerTest, RelaxesTheWholePathToTheFirstFeasibleBand)
{
  add_position_hold("left", {1, 0, 0});
  auto goal = request(0.0, 1.0);
  goal.trajectory.target_pose.position.x += 0.0115;
  goal.path_tolerance[0] = goal.goal_tolerance[0] = 0.004;
  NominalOptions options;
  options.band_ladder = {0.25, 0.5};
  options.hold_band_ladder = {0.01};
  const auto validate = [&](const NominalPlan & plan, const StpikOptions & simulation,
    const StpikCheck::Canceled & canceled, const StpikCheck::Observer & observe) {
      PosturePlan trial;
      trial.snapshot = snapshot();
      trial.request = goal;
      trial.simulation = simulation;
      set_posture_path(trial, plan.start_path);
      const auto continuation = nominal_tracking_goal(goal, plan);
      return recheck_posture(trial, canceled, nullptr, &continuation, observe);
    };
  // No incumbent cost comparison is needed to exercise the band ladder.
  const auto wt = optimize_nominal_trajectory(snapshot(), goal, {}, options, {}, {}, nullptr,
    validate, std::numeric_limits<double>::infinity());
  ASSERT_FALSE(wt.joints.points.empty()) << wt.kept_reason;
  EXPECT_EQ(wt.validation.outcome, wt.validation.SUCCESS);
  EXPECT_EQ(wt.relaxation_step, 1);
  EXPECT_DOUBLE_EQ(wt.path_band_fraction, 0.5);
  EXPECT_DOUBLE_EQ(wt.hold_band, 0.01);
  const double final_position = knot_position(wt.knots.back(), "left").x();
  EXPECT_GE(final_position, 0.0095 - 3e-5);
  EXPECT_LE(final_position, 0.01 + 3e-5);
}

TEST_F(NominalPlannerTest, LayeredSeedRecoversWhenTheIncumbentCannotReachTheHoldBand)
{
  add_position_hold("right", {0, 1, 0});
  state.joint_positions(1) = 0.037;
  backend->update(state);
  StpikOptions simulation;
  simulation.dt = 0.02;
  PostureOptions ip;
  ip.budget = 0.0;
  auto incumbent = optimize_posture(snapshot(), request(0.0, 1.0), simulation, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik");

  NominalOptions options;
  options.trust_joint = 0.015;
  options.iterations = 1;
  options.global_fallback = false;
  const auto infeasible = optimize_nominal_trajectory(incumbent, options, {}, {});
  EXPECT_TRUE(infeasible.joints.points.empty());
  EXPECT_NE(infeasible.kept_reason.find("No feasible"), std::string::npos);
  EXPECT_NE(infeasible.kept_reason.find("iteration limit"), std::string::npos);
  EXPECT_NE(infeasible.kept_reason.find("hold(right_position_norm)"), std::string::npos);
  EXPECT_EQ(infeasible.kept_reason.find("step1"), std::string::npos);

  options.global_fallback = true;
  const auto recovered = optimize_nominal_trajectory(incumbent, options, {}, {});
  ASSERT_FALSE(recovered.joints.points.empty()) << recovered.kept_reason;
  EXPECT_EQ(recovered.seed, "layered_dp");
  EXPECT_EQ(recovered.relaxation_step, 0);
  EXPECT_NEAR(recovered.prevention_after, 0.0, 1e-7);
  EXPECT_DOUBLE_EQ(recovered.validation.set_based_active_percent, 0.0);
}

TEST_F(NominalPlannerTest, ZeroActivationStopsBeforeOtherSeeds)
{
  add_position_hold("right", {0, 1, 0});
  state.joint_positions(1) = 0.037;
  backend->update(state);
  PostureOptions ip;
  ip.budget = 0.0;
  auto incumbent = optimize_posture(snapshot(), request(0.0, 1.0), {}, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik");
  incumbent.sampled_seeds.push_back({{state, state}, incumbent.trace});
  std::vector<std::string> phases;
  const auto wt = optimize_nominal_trajectory(incumbent, {}, {},
    [&](const std::string & phase) {phases.push_back(phase);});
  ASSERT_FALSE(wt.joints.points.empty()) << wt.kept_reason;
  EXPECT_EQ(wt.seed, "incumbent");
  EXPECT_NEAR(wt.prevention_after, 0.0, 1e-7);
  EXPECT_DOUBLE_EQ(wt.validation.set_based_active_percent, 0.0);
  ASSERT_EQ(phases.size(), 2u);
  EXPECT_EQ(phases.front().find("incumbent step0"), 0u);
  EXPECT_NE(phases.front().find("safe true"), std::string::npos);
  EXPECT_NE(phases.front().find("converged secondary"), std::string::npos);
  EXPECT_NE(phases.front().find("line search s"), std::string::npos);
  EXPECT_EQ(phases.back(), "Validating direct transcription candidate in STPIK");
}

TEST_F(NominalPlannerTest, GeometricNominalIncludesExactEndProgress)
{
  // The final time from duration * 51 / 51 rounds below this duration.
  const auto goal = request(0.03, 5.0264);
  NominalOptions options;
  options.knot_dt = 0.1;
  const auto plan = optimize_nominal_trajectory(snapshot(), goal, {}, options, {}, {}, nullptr, {},
    std::numeric_limits<double>::infinity());
  ASSERT_FALSE(plan.joints.points.empty()) << plan.kept_reason;
  ASSERT_EQ(plan.progress.size(), 52u);
  EXPECT_DOUBLE_EQ(plan.times.back(), goal.trajectory.duration);
  EXPECT_EQ(plan.progress.back(), 1.0);
  sura_manipulation_actions::ProgressNominal geometric;
  std::string error;
  ASSERT_TRUE(geometric.init(plan.joints, plan.base, plan.progress, error)) << error;
  EXPECT_TRUE(geometric.sample(0.4, 0.0).joints.allFinite());
}

TEST_F(NominalPlannerTest, SmoothnessReducesKnotAcceleration)
{
  auto goal = request(0.08, 2.0);
  goal.path_tolerance[0] = goal.goal_tolerance[0] = 0.03;
  goal.path_tolerance[2] = goal.goal_tolerance[2] = 0.03;
  NominalOptions options;
  options.smooth_weight = 0.0;
  const auto solve = [&](const NominalOptions & settings) {
      return optimize_nominal_trajectory(snapshot(), goal, {}, settings, {}, {}, nullptr, {},
        std::numeric_limits<double>::infinity());
    };
  const auto unsmoothed = solve(options);
  options.smooth_weight = 1.0;
  const auto smoothed = solve(options);
  ASSERT_FALSE(unsmoothed.knots.empty());
  ASSERT_FALSE(unsmoothed.joints.points.empty()) << unsmoothed.kept_reason;
  ASSERT_FALSE(smoothed.joints.points.empty()) << smoothed.kept_reason;
  const auto acceleration = [](const NominalPlan & plan) {
      double sum = 0.0;
      for (size_t k = 0; k < plan.knots.size(); ++k) {
        const auto previous = k == 0 ? 0 : k - 1;
        const auto next = std::min(k + 1, plan.knots.size() - 1);
        sum += (plan.knots[previous] - 2.0 * plan.knots[k] + plan.knots[next]).squaredNorm();
      }
      return sum;
    };
  EXPECT_LT(acceleration(smoothed), acceleration(unsmoothed));
}

TEST_F(NominalPlannerTest, AlreadyReachedPostureStartsTheValidatedContinuationImmediately)
{
  StpikOptions simulation;
  PostureOptions ip;
  ip.budget = 0.0;
  auto plan = optimize_posture(snapshot(), request(0.0, 1.0), simulation, ip, {}, {});
  auto target = state;
  target.joint_positions(1) += ip.joint_tolerance / 2.0;
  set_posture_path(plan, {state, target});
  EXPECT_FALSE(needs_posture_transition(plan));
  EXPECT_DOUBLE_EQ(transition_movement_cost(plan), 0.0);
  int64_t first_stamp = 0;
  const auto report = recheck_posture(plan, {}, nullptr, nullptr,
    [&](const WholeBodyState & measured, double time) {
      if (time == 0.0) {first_stamp = measured.ros_time_ns;}
    });
  ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
  EXPECT_EQ(first_stamp, state.ros_time_ns);
}

TEST_F(NominalPlannerTest, SettledTransitionDoesNotWaitForItsTimeout)
{
  PostureOptions ip;
  ip.budget = 0.0;
  auto plan = optimize_posture(snapshot(), request(0.0, 1.0), {}, ip, {}, {});
  auto target = state;
  target.joint_positions(1) += 2.0 * ip.joint_tolerance;
  set_posture_path(plan, {state, target});
  ASSERT_TRUE(needs_posture_transition(plan));
  int64_t first_stamp = 0;
  const auto report = recheck_posture(plan, {}, nullptr, nullptr,
    [&](const WholeBodyState & measured, double time) {
      if (time == 0.0) {first_stamp = measured.ros_time_ns;}
    });
  ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
  EXPECT_NEAR((first_stamp - state.ros_time_ns) * 1e-9, ip.duration, plan.simulation.dt);
}

TEST_F(NominalPlannerTest, FreeStartSqpReplaysAnImprovingTransitionInTheSharedSpace)
{
  tasks.front()->configure("joint_limits", "JointLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1.0, -1.0})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1.0, 1.0})},
    {"alpha", rclcpp::Parameter("alpha", 0.1)}, {"delta", rclcpp::Parameter("delta", 0.2)}}, context);
  state.joint_positions(1) = 0.875;
  backend->update(state);
  StpikOptions simulation;
  simulation.dt = 0.02;
  simulation.screening_dt = 0.05;
  simulation.cost.preferred_margin = 2.0;
  auto goal = request(0.0, 1.0);
  PostureOptions ip;
  ip.budget = 0.0;
  ip.duration = 0.5;  // A short, reachable transition for this one-second tool path.
  auto measured = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(measured.summary.level, "stpik");
  const auto wt = optimize_nominal_trajectory(measured, {}, {}, {});
  ASSERT_FALSE(wt.joints.points.empty()) << wt.kept_reason;
  ASSERT_GE(wt.start_path.size(), 2u);
  EXPECT_LT(wt.start_path.back().joint_positions(1), state.joint_positions(1));
  EXPECT_LT(wt.cost, measured.summary.cost);
  StartPostureSpace space(measured);
  for (const auto & waypoint : wt.start_path) {
    EXPECT_LE(space.update(waypoint), ip.nullspace_tolerance);
  }
  set_posture_path(measured, wt.start_path);
  const auto continuation = nominal_tracking_goal(goal, wt);
  const auto report = recheck_posture(measured, {}, nullptr, &continuation);
  ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
  EXPECT_NEAR(report.cost, wt.cost, 1e-8);

  // An incumbent with at least as little activation and lower cost stays selected.
  auto incumbent = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  incumbent.summary.cost = 0.0;
  incumbent.summary.task_costs.clear();
  const auto kept = optimize_nominal_trajectory(incumbent, {}, {}, {});
  EXPECT_TRUE(kept.joints.points.empty());
  EXPECT_DOUBLE_EQ(kept.cost, incumbent.summary.cost);
  EXPECT_FALSE(kept.kept_reason.empty());
}

TEST_F(NominalPlannerTest, PreventiveCostGradientsMatchFiniteDifferencesAcrossTheActivationBand)
{
  const auto & limits = tasks.front();
  limits->configure("joint_limits", "JointLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1.0, -1.0})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1.0, 1.0})},
    {"alpha", rclcpp::Parameter("alpha", 0.1)}, {"delta", rclcpp::Parameter("delta", 0.2)}}, context);
  constexpr double step = 1e-6;
  for (const bool activation : {false, true}) {
    PostureCostOptions options;
    options.joints = options.movement = options.tilt = 0.0;
    options.preferred_margin = activation ? 0.0 : 1.0;
    options.activation_time = activation ? 1.0 : 0.0;
    const auto origin = state;
    PostureCost cost(options, origin, tasks, model->active_base_dofs());
    for (double position : {0.86, 0.875, 0.925}) {
      auto measured = state;
      measured.joint_positions(0) = position;
      Eigen::RowVectorXd derivative = Eigen::RowVectorXd::Zero(model->total_dofs());
      const auto value = cost.sample(measured, 0.0, nullptr,
        [&](double residual, double weight, const auto & row) {
          derivative.noalias() += 2.0 * weight * residual * row;
        });
      EXPECT_GT(value.cost, 0.0);
      measured.joint_positions(0) += step;
      const double upper = cost.sample(measured).cost;
      measured.joint_positions(0) -= 2.0 * step;
      const double lower = cost.sample(measured).cost;
      EXPECT_GT(derivative(model->left_offset()), 0.0);
      EXPECT_NEAR(derivative(model->left_offset()), (upper - lower) / (2.0 * step), 1e-6);
    }
  }
}

TEST_F(NominalPlannerTest, RolloutWithLessSmoothActivationTimeHasLowerCost)
{
  tasks.front()->configure("joint_limits", "JointLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1.0, -1.0})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1.0, 1.0})},
    {"alpha", rclcpp::Parameter("alpha", 0.1)}, {"delta", rclcpp::Parameter("delta", 0.2)}}, context);
  StpikOptions options;
  options.cost.joints = options.cost.movement = options.cost.tilt = options.cost.preferred_margin = 0.0;
  options.cost.activation_time = 0.5;
  const auto hold = [&](double position, double duration) {
      state.joint_positions(0) = position;
      backend->update(state);
      const auto goal = posture_tracking_goal(request(0.0, duration));
      return StpikCheck::run(snapshot(), goal, options);
    };
  const auto comfortable = hold(0.825, 1.0);
  const auto close = hold(0.875, 1.0);
  const auto longer = hold(0.875, 2.0);
  ASSERT_EQ(comfortable.outcome, comfortable.SUCCESS) << comfortable.message;
  ASSERT_EQ(close.outcome, close.SUCCESS) << close.message;
  ASSERT_EQ(longer.outcome, longer.SUCCESS) << longer.message;
  EXPECT_EQ(close.set_based_active_percent, 0.0);
  EXPECT_GT(close.smooth_activation_seconds, comfortable.smooth_activation_seconds);
  EXPECT_LT(comfortable.cost, close.cost);
  EXPECT_NEAR(longer.smooth_activation_seconds, 2.0 * close.smooth_activation_seconds, 1e-9);
  EXPECT_NEAR(close.cost, options.cost.activation_time * close.smooth_activation_seconds, 1e-9);
}

TEST_F(NominalPlannerTest, ReportsNamedHoldCostInTheRolloutAndIncumbent)
{
  auto hold = std::make_shared<FramePositionNormLimitsTask>();
  hold->configure("right_position_norm", "FramePositionNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "right")},
    {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.05})},
    {"gain", rclcpp::Parameter("gain", std::vector<double>{0.0})}}, context);
  geometry_msgs::msg::PoseStamped target;
  target.pose.orientation.w = 1.0;
  target.pose.position.x = backend->get_frame_state("right").pose.translation().x() - 0.045;
  ASSERT_TRUE(hold->set_pose_goal(target));
  tasks.insert(tasks.begin() + 2, hold);
  StpikOptions options;
  options.cost.task_activation_weights[hold->id()] = 1.0;
  const auto goal = request(0.0, 1.0);
  const auto report = StpikCheck::run(snapshot(), posture_tracking_goal(goal), options);
  ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
  const auto item = std::find_if(report.task_costs.begin(), report.task_costs.end(),
    [&](const auto & entry) {return entry.task_id == hold->id();});
  ASSERT_NE(item, report.task_costs.end());
  EXPECT_GT(item->smooth_activation_seconds, 0.5);
  EXPECT_DOUBLE_EQ(item->smooth_activation_seconds, report.smooth_activation_seconds);
  EXPECT_GT(item->cost, item->smooth_activation_seconds);
  EXPECT_DOUBLE_EQ(item->cost, report.cost);

  PostureOptions ip;
  ip.budget = 0.0;
  const auto plan = optimize_posture(snapshot(), goal, options, ip, {}, {}, &report);
  EXPECT_EQ(plan.summary.level, "stpik");
  EXPECT_EQ(plan.summary.task_costs, report.task_costs);
  EXPECT_EQ(plan.summary.incumbent_task_costs, report.task_costs);
}

TEST_F(NominalPlannerTest, AFailedNominalSeedCannotBeReturnedAsAValidatedPlan)
{
  robot_nominal->set_priority(10);
  NominalOptions options;
  options.knot_dt = 0.25;
  const auto goal = request(0.0, 1.0);
  unsigned validations = 0;
  const auto failed = [&](const NominalPlan & candidate, const StpikOptions &,
      const StpikCheck::Canceled &, const StpikCheck::Observer & observe) {
      auto report = StpikAction::Result();
      report.outcome = report.FAIL;
      report.code = "PATH_TRACKING";
      if (candidate.joints.points.empty()) {
        auto shifted = state;
        shifted.joint_positions(1) = 0.2;  // A finite prefix with motion in a free joint.
        observe(state, 0.0);
        observe(shifted, 0.5);
      } else {
        ++validations;
      }
      return report;
    };
  const auto plan = optimize_nominal_trajectory(snapshot(), goal, {}, options, {}, {}, nullptr,
    failed, std::numeric_limits<double>::infinity());
  EXPECT_EQ(plan.validation.outcome, plan.validation.FAIL);
  EXPECT_TRUE(std::isinf(plan.cost));
  EXPECT_TRUE(plan.joints.points.empty());
  EXPECT_FALSE(plan.kept_reason.empty());
  EXPECT_GT(validations, 0u);
}

TEST_F(NominalPlannerTest, MissingNominalTaskKeepsTheValidatedRollout)
{
  tasks.pop_back();
  const auto plan = optimize_nominal_trajectory(snapshot(), request(0.0, 1.0), {}, {}, {}, {});
  EXPECT_EQ(plan.validation.outcome, plan.validation.SUCCESS);
  EXPECT_TRUE(plan.joints.points.empty());
  EXPECT_NE(plan.kept_reason.find("RobotNominalTask"), std::string::npos);
}

TEST_F(NominalPlannerTest, HierarchyValidationUsesEqualityMarginAndPreservesSetBasedLimit)
{
  auto equality = std::make_shared<EndEffectorPositionTask>();
  equality->configure("other_equality", "EndEffectorPositionTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "left")}}, context);
  tasks.insert(tasks.begin() + 2, equality);
  const auto computations = [&] {
      backend->update(state);
      std::vector<TaskComputation> out;
      for (const auto & task : tasks) {out.push_back(task->update(state, *backend));}
      return out;
    };
  auto relaxed = validate_posture_hierarchy(tasks, "left_pose", 1e-6, 0.02);
  auto strict = validate_posture_hierarchy(tasks, "left_pose", 1e-6, 0.001);
  relaxed(computations());
  strict(computations());
  state.base_position.y() = 0.015;
  auto shifted = computations();
  EXPECT_NO_THROW(relaxed(shifted));
  EXPECT_THROW(strict(shifted), std::runtime_error);

  state.base_position.y() = 0.0;
  backend->update(state);
  auto region = std::make_shared<FramePositionNormLimitsTask>();
  region->configure("tight_region", "FramePositionNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "left")},
    {"axes", rclcpp::Parameter("axes", std::vector<int64_t>{0, 1, 0})},
    {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.005})}}, context);
  tasks.insert(tasks.begin(), region);
  auto set_based = validate_posture_hierarchy(tasks, "left_pose", 1e-6, 0.02);
  set_based(computations());
  state.base_position.y() = 0.015;
  shifted = computations();
  EXPECT_THROW(set_based(shifted), std::runtime_error);
}

TEST_F(NominalPlannerTest, PreventiveNormMarginExistsBeforeActivationAndHasCorrectGradient)
{
  FramePositionNormLimitsTask norm;
  norm.configure("right_region", "FramePositionNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "right")},
    {"axes", rclcpp::Parameter("axes", std::vector<int64_t>{0, 1, 0})},
    {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.1})},
    {"activation_margin", rclcpp::Parameter("activation_margin", std::vector<double>{0.02})},
    {"release_margin", rclcpp::Parameter("release_margin", std::vector<double>{0.04})}}, context);
  norm.update(state, *backend);  // Capture center.
  state.joint_positions(1) = 0.07;
  backend->update(state);
  EXPECT_FALSE(norm.update(state, *backend).active);
  const auto margins = StpikTaskAccess::preventive_margins(norm, state);
  ASSERT_EQ(margins.size(), 1u);
  const double release = 0.1 - 0.04 + 1e-4;
  const double width = (0.1 - 0.02) - release;
  EXPECT_NEAR(margins[0].deficit, (0.07 - release) / width, 1e-9);
  EXPECT_NEAR(margins[0].gradient(7), 1.0 / width, 1e-9);
  state.joint_positions(1) += 1e-5;
  backend->update(state);
  norm.update(state, *backend);
  EXPECT_NEAR((StpikTaskAccess::preventive_margins(norm, state)[0].deficit -
    margins[0].deficit) / 1e-5, margins[0].gradient(7), 1e-6);
  norm.set_enabled(false);
  EXPECT_TRUE(StpikTaskAccess::preventive_margins(norm, state).empty());
}

TEST_F(NominalPlannerTest, AlwaysActiveNormIsNotAnActivationAvoidanceObjective)
{
  FramePositionNormLimitsTask norm;
  norm.configure("right_region", "FramePositionNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "right")},
    {"always_active", rclcpp::Parameter("always_active", true)}}, context);
  norm.update(state, *backend);
  EXPECT_TRUE(StpikTaskAccess::preventive_margins(norm, state).empty());
}

TEST_F(NominalPlannerTest, InactiveCollisionPairsHavePreventiveGradients)
{
  SelfCollisionAvoidanceTask collision;
  collision.configure("self_collision", "SelfCollisionAvoidanceTask", {
    {"capsule_names", rclcpp::Parameter("capsule_names", std::vector<std::string>{"a", "b"})},
    {"capsules.a.start_frame", rclcpp::Parameter("capsules.a.start_frame", "left")},
    {"capsules.a.end_frame", rclcpp::Parameter("capsules.a.end_frame", "left_end")},
    {"capsules.b.start_frame", rclcpp::Parameter("capsules.b.start_frame", "right")},
    {"capsules.b.end_frame", rclcpp::Parameter("capsules.b.end_frame", "right_end")},
    {"capsules.a.radius", rclcpp::Parameter("capsules.a.radius", 0.005)},
    {"capsules.b.radius", rclcpp::Parameter("capsules.b.radius", 0.005)},
    {"safe_distance", rclcpp::Parameter("safe_distance", 0.005)},
    {"activation_distance", rclcpp::Parameter("activation_distance", 0.075)},
    {"release_distance", rclcpp::Parameter("release_distance", 0.10)}}, context);
  EXPECT_FALSE(collision.update(state, *backend).active);
  const auto margins = StpikTaskAccess::preventive_margins(collision, state);
  ASSERT_EQ(margins.size(), 1u);
  EXPECT_NEAR(margins[0].deficit, 0.8, 1e-9);  // Clearance is 0.08 m.
  EXPECT_NEAR(margins[0].gradient(6), 40.0, 1e-9);
  state.joint_positions(0) += 1e-5;
  backend->update(state);
  collision.update(state, *backend);
  EXPECT_NEAR((StpikTaskAccess::preventive_margins(collision, state)[0].deficit -
    margins[0].deficit) / 1e-5, margins[0].gradient(6), 1e-6);
}

TEST_F(NominalPlannerTest, OrientationNormPreventionUsesAngularGradient)
{
  FrameOrientationNormLimitsTask norm;
  norm.configure("base_region", "FrameOrientationNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "base")},
    {"axes", rclcpp::Parameter("axes", std::vector<int64_t>{0, 0, 1})},
    {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.1})},
    {"activation_margin", rclcpp::Parameter("activation_margin", std::vector<double>{0.02})},
    {"release_margin", rclcpp::Parameter("release_margin", std::vector<double>{0.04})}}, context);
  norm.update(state, *backend);
  state.base_rpy.z() = 0.07;
  backend->update(state);
  EXPECT_FALSE(norm.update(state, *backend).active);
  const auto margins = StpikTaskAccess::preventive_margins(norm, state);
  ASSERT_EQ(margins.size(), 1u);
  const double release = 0.1 - 0.04 + 1e-4;
  const double width = (0.1 - 0.02) - release;
  EXPECT_NEAR(margins[0].deficit, (0.07 - release) / width, 1e-9);
  EXPECT_NEAR(margins[0].gradient(5), 1.0 / width, 1e-9);
}

// The left prismatic joint changes the distance between the facing tools.
namespace facing = sura_manipulation_actions::facing;

class FacingNominalTest : public NominalPlannerTest
{
protected:
  virtual bool has_right_yaw() const {return false;}

  void SetUp() override
  {
    NominalPlannerTest::SetUp();
    std::string facing_robot = robot;
    const auto right_joint = facing_robot.find("<joint name=\"r\"");
    const auto right_child = facing_robot.find("<child link=\"right\"/>", right_joint);
    facing_robot.replace(right_child, std::string("<child link=\"right\"/>").size(),
      "<child link=\"right_slide\"/>");
    facing_robot.insert(facing_robot.find("</robot>"), R"(
      <link name="right_slide"/>
      <joint name="right_roll" type="revolute">
        <parent link="right_slide"/><child link="right"/><axis xyz="1 0 0"/>
        <limit lower="-2" upper="2" effort="10" velocity="1"/>
      </joint>)");
    std::vector<std::string> right_joints{"r", "right_roll"};
    if (has_right_yaw()) {
      const auto wrist = facing_robot.find("<parent link=\"right_slide\"/><child link=\"right\"/>");
      facing_robot.replace(wrist, std::string("<parent link=\"right_slide\"/>").size(),
        "<parent link=\"right_wrist\"/>");
      facing_robot.insert(facing_robot.find("</robot>"), R"(
        <link name="right_wrist"/>
        <joint name="right_yaw" type="revolute">
          <parent link="right_slide"/><child link="right_wrist"/><axis xyz="0 0 1"/>
          <limit lower="-2" upper="2" effort="10" velocity="1"/>
        </joint>)");
      right_joints.insert(right_joints.begin() + 1, "right_yaw");
    }
    model->configure("world", "base", "left", "right", {"l"}, right_joints, {0, 1, 2, 3, 4, 5});
    backend->configure(*model, facing_robot, rclcpp::get_logger("facing_nominal_test"));
    state.joint_positions = state.joint_velocities = Eigen::VectorXd::Zero(model->all_joint_names().size());
    backend->update(state);
    solver.configure(model->total_dofs());
    solver.set_velocity_limits(Eigen::VectorXd::Constant(model->total_dofs(), 1.0));
    tasks[0]->configure("joint_limits", "JointLimitsTask", {
      {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>(state.joint_positions.size(), -1.0))},
      {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>(state.joint_positions.size(), 1.0))}}, context);
    robot_nominal = nominal_task({"base_pose"});

    const auto configure = [&](FacingTaskCommon & task, const std::string & id,
        const std::string & plugin, double priority, std::vector<double> gain,
        std::map<std::string, rclcpp::Parameter> parameters = {}) {
        parameters.insert({
          {"enabled", rclcpp::Parameter("enabled", true)},
          {"priority", rclcpp::Parameter("priority", priority)},
          {"left_frame", rclcpp::Parameter("left_frame", "left")},
          {"right_frame", rclcpp::Parameter("right_frame", "right")},
          {"gain", rclcpp::Parameter("gain", gain)}});
        task.configure(id, plugin, parameters, context);
      };
    configure(*facing_task, "Facing_pointing", "FacingPointingTask", 5.0, std::vector<double>(4, 2.0));
    configure(*roll, "Facing_roll", "FacingRollTask", 6.0, {2.0}, {
      {"mode", rclcpp::Parameter("mode", "set_based")},
      {"align_activate", rclcpp::Parameter("align_activate", 0.3)},
      {"activate_at", rclcpp::Parameter("activate_at", 0.4)},
      {"hold_at", rclcpp::Parameter("hold_at", 0.3)}});
    configure(*distance_task, "Facing_distance", "FacingDistanceTask", 7.0, {2.0}, {
      {"mode", rclcpp::Parameter("mode", "equality")},
      {"measure", rclcpp::Parameter("measure", "signed")}});
    configure(*guard, "Facing_max_distance", "FacingDistanceTask", 3.0, {2.0}, {
      {"mode", rclcpp::Parameter("mode", "set_based")},
      {"measure", rclcpp::Parameter("measure", "euclidean")},
      {"activate_at", rclcpp::Parameter("activate_at", 0.094)},
      {"hold_at", rclcpp::Parameter("hold_at", 0.092)},
      {"limit", rclcpp::Parameter("limit", 0.11)}});
    robot_nominal->set_priority(10);
    tasks = {tasks[0], guard, facing_task, roll, distance_task, robot_nominal};
    std::string reason;
    ASSERT_TRUE(facing::pureAxis(Eigen::Vector3d::UnitX(), left_goal, reason));
    ASSERT_TRUE(facing::pureAxis(-Eigen::Vector3d::UnitX(), right_goal, reason));
    ASSERT_TRUE(facing::endpoints(backend->get_frame_state("left").pose, backend->get_frame_state("right").pose,
      left_goal, right_goal, std::numeric_limits<double>::quiet_NaN(), 0.06, 0.02, from, to, reason)) << reason;
    goal = request(0.0, 1.0);
    goal.task_id = "Facing_pointing";
    goal.facing_tasks = {"Facing_pointing", "Facing_roll", "Facing_distance", "Facing_max_distance"};
    goal.facing_guard_tasks = {"Facing_max_distance"};
    set_path();
    goal.nominal_activation.assign(6 + state.joint_positions.size(), true);
    std::fill_n(goal.nominal_activation.begin(), 6, false);
    goal.path_tolerance = {0.1, 0.1, 0.1, 0.1, 0.15, 0.01};
    goal.goal_tolerance = {0.05, 0.05, 0.05, 0.05, 0.1, 0.003};
    simulation.dt = 0.02;
    simulation.screening_dt = 0.05;
    simulation.wall_timeout = 60;
    options.knot_dt = 0.2;
    options.budget = 60;
  }

  void set_path()
  {
    facing::Path path;
    facing::Timing timing;
    std::string reason;
    ASSERT_TRUE(facing::geometricPath(from, to, 0.5, 0.02, from.distance - 0.001, {},
      path, timing, reason)) << reason;
    goal.facing_path = facing::toMessage(left_goal, right_goal, path.knots());
    goal.facing_timing = timing.phases();
  }

  NominalPlan optimize()
  {
    return optimize_nominal_trajectory(snapshot(), goal, simulation, options, [] {return false;}, {});
  }

  std::shared_ptr<FacingPointingTask> facing_task = std::make_shared<FacingPointingTask>();
  std::shared_ptr<FacingRollTask> roll = std::make_shared<FacingRollTask>();
  std::shared_ptr<FacingDistanceTask> distance_task = std::make_shared<FacingDistanceTask>();
  std::shared_ptr<FacingDistanceTask> guard = std::make_shared<FacingDistanceTask>();
  facing::PureAxis left_goal, right_goal;
  facing::Reference from, to;
  Preparation::Goal goal;
  StpikOptions simulation;
  NominalOptions options;
};

TEST_F(FacingNominalTest, FacingRollErrorUsesTheNamedWeightInTheRollout)
{
  to.roll = facing::wrapAngle(from.roll + 0.06);
  set_path();
  PostureOptions ip;
  ip.budget = 0.0;
  const auto baseline = optimize_posture(snapshot(), goal, simulation, ip, {}, {}).summary;
  simulation.cost.task_weights[roll->id()] = 0.0;
  const auto unweighted = optimize_posture(snapshot(), goal, simulation, ip, {}, {}).summary;
  ASSERT_EQ(baseline.level, "stpik") << baseline.kept_reason;
  ASSERT_EQ(unweighted.level, "stpik") << unweighted.kept_reason;
  const auto roll_cost = [&](const PostureSummary & summary) {
      const auto item = std::find_if(summary.task_costs.begin(), summary.task_costs.end(),
        [&](const auto & task) {return task.task_id == roll->id();});
      EXPECT_NE(item, summary.task_costs.end());
      return item == summary.task_costs.end() ? 0.0 : item->cost;
    };
  EXPECT_GT(roll_cost(baseline), 0.0);
  EXPECT_DOUBLE_EQ(roll_cost(unweighted), 0.0);
  EXPECT_NEAR(baseline.cost - unweighted.cost, roll_cost(baseline), 1e-12);
}

TEST_F(FacingNominalTest, ZeroIncumbentActivationSkipsWholeTrajectorySearch)
{
  PostureOptions ip;
  ip.budget = 0.0;
  const auto incumbent = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik") << incumbent.summary.kept_reason;
  const auto wt = optimize_nominal_trajectory(incumbent, options, {},
    [](const std::string & phase) {ADD_FAILURE() << phase;});
  EXPECT_TRUE(wt.joints.points.empty());
  EXPECT_DOUBLE_EQ(wt.incumbent_activation, 0.0);
  EXPECT_EQ(wt.kept_reason, "incumbent already at zero activation");
  EXPECT_EQ(std::find(wt.prevention_task_ids.begin(), wt.prevention_task_ids.end(), roll->id()),
    wt.prevention_task_ids.end());
}

TEST_F(FacingNominalTest, LevelingEnvelopeAllowsInitialTiltAndRequiresConvergence)
{
  auto level = std::make_shared<FramePoseTask>();
  level->configure("stabilize", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "base")},
    {"roll_pitch_control", rclcpp::Parameter("roll_pitch_control", true)},
    {"activation", rclcpp::Parameter("activation", std::vector<int64_t>{0, 0, 0, 1, 1, 0})},
    {"gain", rclcpp::Parameter("gain", std::vector<double>{1.0, 1.0, 1.0, 0.7, 0.7, 0.7})}}, context);
  tasks.insert(tasks.begin() + 2, level);
  state.base_rpy.y() = 0.0357;
  state.joint_positions(2) = 0.96;
  backend->update(state);
  std::string reason;
  ASSERT_TRUE(facing::endpoints(backend->get_frame_state("left").pose,
    backend->get_frame_state("right").pose, left_goal, right_goal,
    std::numeric_limits<double>::quiet_NaN(), 0.06, 0.02, from, to, reason)) << reason;
  to.roll = facing::wrapAngle(from.roll - 0.25);
  set_path();
  sura_manipulation_actions::msg::FacingPhaseTiming timing;
  timing.end_progress = 1.0;
  timing.duration = 15.0;
  timing.acceleration_time = 1.0;
  goal.facing_timing = {timing};
  options.knot_dt = 0.25;
  goal.path_tolerance[4] = goal.goal_tolerance[4] = 0.35;
  PostureOptions ip;
  ip.budget = 0.0;
  options.budget = 30.0;
  options.equality_bands["stabilize"] = std::vector<double>{0.02, 0.02};
  options.global_fallback = false;
  options.band_ladder = {options.path_band_fraction};
  options.hold_band_ladder = {options.hold_band};

  const auto incumbent = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(incumbent.summary.level, "stpik") << incumbent.summary.kept_reason;
  std::vector<std::string> phases;
  const auto plan = optimize_nominal_trajectory(incumbent, options, {},
    [&](const std::string & phase) {phases.push_back(phase);});
  ASSERT_FALSE(plan.joints.points.empty()) << plan.kept_reason;
  EXPECT_EQ(plan.relaxation_step, 0);
  EXPECT_EQ(plan.knots.size(), 61u);
  EXPECT_NE(plan.selection_reason.find("converged secondary"), std::string::npos) << plan.selection_reason;
  ASSERT_FALSE(phases.empty());
  RecordProperty("nominal_attempt", phases.front());
  RecordProperty("sqp_seconds", std::to_string(plan.sqp_seconds));
  EXPECT_NEAR(plan.knots.front()(4), state.base_rpy.y(), 1e-9);
  for (size_t k = 1; k < plan.knots.size(); ++k) {
    const double limit = std::max(0.02, state.base_rpy.y() * std::exp(-0.7 * plan.times[k]));
    EXPECT_LE(std::abs(plan.knots[k](4)), limit + 2e-5);
  }
  EXPECT_LE(std::abs(plan.knots.back()(4)), 0.02 + 2e-5);

  simulation.fixed_base = true;
  const auto fixed = optimize_posture(snapshot(), goal, simulation, ip, {}, {});
  ASSERT_EQ(fixed.summary.level, "stpik");
  const auto rejected = optimize_nominal_trajectory(fixed, options, {}, {});
  EXPECT_TRUE(rejected.joints.points.empty());
  EXPECT_NE(rejected.kept_reason.find("task_equality(stabilize/1)"), std::string::npos);

  options.equality_bands["stabilize"] = std::vector<double>{0.02};
  const auto malformed = optimize_nominal_trajectory(incumbent, options, {}, {});
  EXPECT_TRUE(malformed.joints.points.empty());
  EXPECT_NE(malformed.kept_reason.find("Wrong equality band row count for stabilize"), std::string::npos);
}

TEST_F(FacingNominalTest, NullSpaceRollMotionPreservesFacingAndCostsAreIncremental)
{
  // Start close to the right roll joint limit with a facing goal that unwinds it.
  state.joint_positions(2) = 0.96;
  backend->update(state);
  std::string reason;
  ASSERT_TRUE(facing::endpoints(backend->get_frame_state("left").pose,
    backend->get_frame_state("right").pose, left_goal, right_goal,
    std::numeric_limits<double>::quiet_NaN(), from.distance, 0.02, from, to, reason)) << reason;
  to.roll = facing::wrapAngle(from.roll - 0.25);
  set_path();
  goal.path_tolerance[4] = 0.35;
  goal.goal_tolerance[4] = 0.35;
  PostureOptions settings;
  settings.radius = 0.04;
  const auto ip = optimize_posture(snapshot(), goal, simulation, settings, {}, {});
  ASSERT_TRUE(ip.move) << ip.summary.kept_reason;
  ASSERT_GE(ip.path.size(), 2u);
  EXPECT_LT(ip.summary.cost, ip.summary.baseline_cost);

  const auto transition = facing_posture_check_goal(ip);
  sura_manipulation_actions::WholeBodyNominal nominal;
  ASSERT_TRUE(nominal.init(transition.transition_joints, transition.transition_base, reason)) << reason;
  for (double t = 0.0; t < nominal.duration(); t += simulation.dt) {
    sura_manipulation_actions::WholeBodyNominalSample sample;
    ASSERT_TRUE(nominal.sample(t, sample, reason)) << reason;
    auto measured = state;
    measured.joint_positions = sample.joints;
    const auto left = backend->compute_frame_state(measured, "left").pose;
    const auto right = backend->compute_frame_state(measured, "right").pose;
    const auto rows = facing::evaluate(left, right, {}, {}, left_goal, right_goal, from, 0.02);
    ASSERT_TRUE(rows.valid);
    EXPECT_LT(rows.error.head<4>().cwiseAbs().maxCoeff(), settings.nullspace_tolerance);
    EXPECT_LT(std::abs(rows.error(5)), settings.nullspace_tolerance);
  }
  double observed = 0.0;
  const auto rollout = StpikCheck::run(snapshot(), transition, simulation, {}, {},
    [&](const WholeBodyState & measured, double time) {
      if (time > nominal.duration()) {return;}
      const auto left = backend->compute_frame_state(measured, "left").pose;
      const auto right = backend->compute_frame_state(measured, "right").pose;
      EXPECT_TRUE(facing::withinTransition(
        facing::evaluate(left, right, {}, {}, left_goal, right_goal, from, 0.02),
        Eigen::Map<const facing::Vector6>(goal.path_tolerance.data())));
      observed = time;
    });
  ASSERT_EQ(rollout.outcome, rollout.SUCCESS) << rollout.message;
  EXPECT_GE(observed, nominal.duration() - simulation.dt);

  auto seed_options = options;
  seed_options.budget = 0.0;
  const auto seed = optimize_nominal_trajectory(ip, seed_options, {}, {});
  ASSERT_FALSE(seed.knots.empty());
  EXPECT_TRUE(seed.knots.front().tail(ip.target.joint_positions.size()).isApprox(ip.target.joint_positions));
  EXPECT_DOUBLE_EQ(seed.cost, ip.summary.cost);

  const auto wt = optimize_nominal_trajectory(ip, options, {}, {});
  ASSERT_EQ(wt.validation.outcome, wt.validation.SUCCESS) << wt.validation.message;
  EXPECT_TRUE(StpikTaskAccess::prevention_task(*guard));
  EXPECT_FALSE(StpikTaskAccess::prevention_task(*roll));
  EXPECT_EQ(std::find(wt.prevention_task_ids.begin(), wt.prevention_task_ids.end(), roll->id()),
    wt.prevention_task_ids.end());
  EXPECT_NE(std::find(wt.prevention_task_ids.begin(), wt.prevention_task_ids.end(), guard->id()),
    wt.prevention_task_ids.end());
  if (wt.cost > ip.summary.cost) {
    EXPECT_LT(wt.planned_activation, wt.incumbent_activation - options.activation_tie_tolerance);
  }
  if (wt.joints.points.empty()) {
    EXPECT_TRUE(wt.knots.front().tail(ip.target.joint_positions.size()).isApprox(ip.target.joint_positions));
  } else {
    ASSERT_FALSE(wt.start_path.empty());
    EXPECT_FALSE(wt.start_path.back().joint_positions.isApprox(state.joint_positions));
    StartPostureSpace space(ip);
    for (const auto & waypoint : wt.start_path) {
      EXPECT_LE(space.update(waypoint), settings.nullspace_tolerance);
    }
    auto trial = ip;
    set_posture_path(trial, wt.start_path);
    const auto continuation = nominal_tracking_goal(goal, wt);
    const auto report = recheck_posture(trial, {}, nullptr, &continuation);
    EXPECT_EQ(report.outcome, report.SUCCESS) << report.message;
  }
}

TEST_F(FacingNominalTest, InitialPostureSearchCanStartWithoutAValidatedIncumbent)
{
  state.joint_positions(2) = 0.96;
  backend->update(state);
  std::string reason;
  ASSERT_TRUE(facing::endpoints(backend->get_frame_state("left").pose,
    backend->get_frame_state("right").pose, left_goal, right_goal,
    std::numeric_limits<double>::quiet_NaN(), from.distance, 0.02, from, to, reason)) << reason;
  to.roll = facing::wrapAngle(from.roll - 0.25);
  set_path();
  goal.path_tolerance[4] = goal.goal_tolerance[4] = 0.35;
  goal.baseline_failed = true;
  PostureOptions settings;
  settings.radius = 0.04;
  const auto ip = optimize_posture(snapshot(), goal, simulation, settings, {}, {});
  ASSERT_TRUE(ip.move) << ip.summary.kept_reason;
  EXPECT_EQ(ip.summary.level, "ip");
  EXPECT_FALSE(ip.summary.baseline_feasible);
  EXPECT_TRUE(std::isinf(ip.summary.baseline_cost));
  EXPECT_TRUE(std::isfinite(ip.summary.cost));

  goal.transition_timeout = settings.duration * 0.5;
  const auto rejected = optimize_posture(snapshot(), goal, simulation, settings, {}, {});
  EXPECT_FALSE(rejected.move);
  EXPECT_TRUE(rejected.summary.level.empty());
  EXPECT_TRUE(std::isinf(rejected.summary.cost));
  EXPECT_FALSE(rejected.summary.kept_reason.empty());
}

class FacingTransitionTest : public FacingNominalTest
{
protected:
  bool has_right_yaw() const override {return true;}

  void SetUp() override
  {
    FacingNominalTest::SetUp();
    if (HasFatalFailure()) {return;}
    using Side = FacingTaskCommon::Side;
    Eigen::Isometry3d shift = Eigen::Isometry3d::Identity();
    shift.translation().x() = 0.02;
    std::string reason;
    for (const auto & follower : {std::static_pointer_cast<FacingTaskCommon>(facing_task),
        std::static_pointer_cast<FacingTaskCommon>(distance_task),
        std::static_pointer_cast<FacingTaskCommon>(roll)})
    {
      ASSERT_TRUE(follower->offset(Side::Right).set_timeout(0.0));
      ASSERT_TRUE(follower->offset(Side::Right).set(shift));
      ASSERT_TRUE(follower->offset(Side::Right).set_use(true, reason)) << reason;
      follower->update(state, *backend);
    }
    const auto left = facing_task->side_state(*backend, Side::Left);
    const auto right = facing_task->side_state(*backend, Side::Right);
    ASSERT_TRUE(facing::endpoints(left.pose, right.pose, left_goal, right_goal,
      std::numeric_limits<double>::quiet_NaN(), 0.08, facing_task->min_distance(), from, to, reason)) << reason;
    set_path();
    goal.path_tolerance[3] = 0.02;
    goal.goal_time_tolerance = 1.0;
  }

  facing::Rows rows_at(const WholeBodyState & measured)
  {
    using Side = FacingTaskCommon::Side;
    backend->update(measured);
    const auto left = facing_task->side_state(*backend, Side::Left);
    const auto right = facing_task->side_state(*backend, Side::Right);
    return facing::evaluate(left.pose, right.pose, {}, {}, left_goal, right_goal,
      from, facing_task->min_distance());
  }

  PosturePlan off_manifold_plan()
  {
    PosturePlan plan;
    plan.snapshot = snapshot();
    plan.request = goal;
    plan.options.duration = 4.0;
    plan.move = true;
    plan.target = state;
    plan.target.joint_positions(2) = 0.015;  // Right pointing row 3, off the held manifold.
    plan.target.joint_positions(3) = 0.08;   // Free roll.
    plan.path = {state, plan.target};
    return plan;
  }
};

TEST_F(FacingTransitionTest, StpikProjectsAnOffManifoldJointPathThroughFacingFeedback)
{
  const auto plan = off_manifold_plan();
  EXPECT_GT(std::abs(rows_at(plan.target).error(3)), PostureOptions{}.nullspace_tolerance);
  double maximum_pointing_error = 0.0, roll_at_end = 0.0;
  const auto transition = facing_posture_check_goal(plan);
  const auto result = StpikCheck::run(snapshot(), transition, simulation, {}, {},
    [&](const WholeBodyState & measured, double time) {
      if (time > plan.options.duration) {return;}
      maximum_pointing_error = std::max(maximum_pointing_error, std::abs(rows_at(measured).error(3)));
      roll_at_end = measured.joint_positions(3);
    });
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << " " << result.message;
  EXPECT_LT(maximum_pointing_error, goal.path_tolerance[3] / 10.0);
  EXPECT_NEAR(roll_at_end, plan.target.joint_positions(3), goal.transition_joint_tolerance);
}

TEST_F(FacingTransitionTest, RejectsFacingDivergenceDuringTheTransition)
{
  const auto plan = off_manifold_plan();
  const auto transition = facing_posture_check_goal(plan);
  auto divergent = snapshot();
  divergent.initial_state.joint_positions(2) += 2.0 * goal.path_tolerance[3];
  const auto result = StpikCheck::run(std::move(divergent), transition, simulation);
  EXPECT_EQ(result.outcome, result.FAIL);
  EXPECT_EQ(result.code, "TRANSITION_TRACKING");
}

TEST_F(FacingTransitionTest, ControllerProjectsTheBundledJointPathAndCorrectsPointingDrift)
{
  using namespace sura_manipulation_actions;
  const auto plan = off_manifold_plan();
  const double open_loop_error = std::abs(rows_at(plan.target).error(3));
  EXPECT_GT(open_loop_error, PostureOptions{}.nullspace_tolerance);

  const auto transition = facing_posture_check_goal(plan);
  WholeBodyNominal nominal;
  std::string reason;
  ASSERT_TRUE(nominal.init(transition.transition_joints, transition.transition_base, reason)) << reason;
  facing::Path path;
  ASSERT_TRUE(facing::fromMessage(goal.facing_path, left_goal, right_goal, path, reason)) << reason;
  sura_manipulation_actions::msg::RobotNominalReference reference;
  reference.transition_facing_tasks = {facing_task->id(), roll->id(), distance_task->id()};
  reference.transition_facing_hold = facing::referenceMessage(left_goal, right_goal, path, 0.0, 0.0);
  WholeBodyNominalSample workspace;
  std::vector<TaskComputation> computations(tasks.size());
  for (size_t i = 0; i < tasks.size(); ++i) {tasks[i]->prepare_computation(computations[i]);}
  const auto send = [&](double elapsed) {
      if (!nominal.reference(elapsed, builtin_interfaces::msg::Time(), reference, reason, workspace)) {
        return false;
      }
      reference.activation = goal.nominal_activation;
      return apply_robot_nominal_reference(tasks, *robot_nominal, reference, reason);
    };

  auto measured = state;
  measured.joint_positions(2) = 0.002;
  const double initial_pointing_error = std::abs(rows_at(measured).error(3));
  ASSERT_TRUE(send(0.0)) << reason;
  distance_task->set_enabled(false);
  TaskManager::update_tasks_into(tasks, computations, measured, *backend);
  EXPECT_FALSE(computations.back().active) << "Joint motion must wait for distance feedback";
  distance_task->set_enabled(true);
  double maximum_pointing_error = 0.0;
  for (double time = 0.0; time <= nominal.duration(); time += simulation.dt) {
    backend->update(measured);
    ASSERT_TRUE(send(time)) << reason;
    // A standalone reference already queued in the controller must not replace the hold.
    auto other = reference.transition_facing_hold;
    other.right_pointing_axis = facing::toMessage(Eigen::Vector3d::UnitY());
    ASSERT_TRUE(facing_task->set_facing_reference(other, reason)) << reason;
    TaskManager::update_tasks_into(tasks, computations, measured, *backend);
    ASSERT_TRUE(computations[2].active);
    ASSERT_TRUE(computations[4].active);
    ASSERT_TRUE(computations.back().active) << computations.back().status_message;
    auto command = solver.solve(computations);
    TaskManager::finalize_tasks_command(tasks, computations, *model, command, measured.ros_time_ns);
    measured.joint_positions += simulation.dt * command.generalized_velocity.tail(measured.joint_positions.size());
    maximum_pointing_error = std::max(maximum_pointing_error, std::abs(rows_at(measured).error(3)));
  }
  EXPECT_LT(maximum_pointing_error, goal.path_tolerance[3] / 6.0);
  EXPECT_LT(std::abs(rows_at(measured).error(3)), initial_pointing_error / 4.0);
  EXPECT_NEAR(measured.joint_positions(3), plan.target.joint_positions(3), goal.transition_joint_tolerance);

  std::fill(reference.activation.begin(), reference.activation.end(), false);
  ASSERT_TRUE(apply_robot_nominal_reference(tasks, *robot_nominal, reference, reason)) << reason;
  EXPECT_FALSE(robot_nominal->has_live_reference());
}

TEST_F(FacingNominalTest, AnInvalidTransitionLeavesTheValidatedGeometricPlan)
{
  state.joint_positions(2) = 0.96;
  backend->update(state);
  std::string reason;
  ASSERT_TRUE(facing::endpoints(backend->get_frame_state("left").pose,
    backend->get_frame_state("right").pose, left_goal, right_goal,
    std::numeric_limits<double>::quiet_NaN(), from.distance, 0.02, from, to, reason)) << reason;
  to.roll = facing::wrapAngle(from.roll - 0.25);
  set_path();
  goal.path_tolerance[4] = goal.goal_tolerance[4] = 0.35;
  PostureOptions settings;
  settings.radius = 0.04;
  // Any movement candidate needs the full transition duration, regardless of its cost.
  goal.transition_timeout = settings.duration * 0.5;
  const auto incumbent = optimize_posture(snapshot(), goal, simulation, settings, {}, {});
  EXPECT_EQ(incumbent.summary.level, "stpik");
  EXPECT_TRUE(incumbent.summary.baseline_feasible);
  EXPECT_EQ(incumbent.summary.cost, incumbent.summary.baseline_cost);
  EXPECT_FALSE(incumbent.move);
  EXPECT_TRUE(incumbent.target.joint_positions.isApprox(state.joint_positions));
}

TEST_F(FacingNominalTest, PrimaryPathUsesTheReferenceTaskControlledPoints)
{
  using Side = FacingTaskCommon::Side;
  Eigen::Isometry3d shift = Eigen::Isometry3d::Identity();
  shift.translation().x() = 0.02;
  std::string reason;
  for (const auto & task : goal.facing_tasks) {
    if (task == "Facing_max_distance") {continue;}
    const auto follower = std::dynamic_pointer_cast<FacingTaskCommon>(
      *std::find_if(tasks.begin(), tasks.end(), [&](const auto & candidate) {return candidate->id() == task;}));
    ASSERT_TRUE(follower->offset(Side::Right).set(shift));
    ASSERT_TRUE(follower->offset(Side::Right).set_use(true, reason));
  }
  from.distance += 0.02;
  to.distance += 0.02;
  set_path();
  const auto plan = optimize();
  const auto & report = plan.validation;
  ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
  ASSERT_EQ(report.joint_names, model->all_joint_names());
  ASSERT_EQ(report.joint_positions.size(), static_cast<size_t>(state.joint_positions.size()));
  // The rollout may reach the goal during settling, after the last timed knot.
  auto settled = state;
  settled.joint_positions = Eigen::Map<const Eigen::VectorXd>(
    report.joint_positions.data(), report.joint_positions.size());
  const auto left = backend->compute_frame_state(settled, "left").pose;
  const auto right = backend->compute_frame_state(settled, "right").pose * shift;
  const double distance = (right.translation() - left.translation()).norm();
  EXPECT_NEAR(distance, to.distance, 0.004);
  EXPECT_NEAR(report.tracking_error[5], to.distance - distance, 1e-9);
}

}  // namespace
}  // namespace task_priority_kinematic_control
