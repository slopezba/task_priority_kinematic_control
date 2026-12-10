#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "task_priority_kinematic_control/core/disturbance.hpp"
#include "task_priority_kinematic_control/core/runtime_node.hpp"
#include "task_priority_kinematic_control/core/initial_posture.hpp"
#include "task_priority_kinematic_control/kinematics/kdl_kinematics_backend.hpp"
#include "task_priority_kinematic_control/tasks/frame_pose_task.hpp"
#include "task_priority_kinematic_control/tasks/frame_position_norm_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/joint_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/stabilize_limits_task.hpp"
#include "task_priority_kinematic_control/tasks/self_collision_avoidance_task.hpp"
#include "sura_manipulation_actions/facing_messages.hpp"
#include "sura_manipulation_actions/cartesian_pose_path.hpp"
#include "sura_manipulation_actions/progress_nominal.hpp"
#include <gtest/gtest.h>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include "task_priority_kinematic_control/core/local_prediction.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"
#include "sura_manipulation_actions/whole_body_nominal.hpp"
#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <iterator>
#include <limits>
#include "task_priority_kinematic_control/core/stpik_check_io.hpp"
#include "task_priority_kinematic_control/tasks/end_effectors_facing_task.hpp"
#include "task_priority_kinematic_control/tasks/facing_tasks.hpp"

namespace task_priority_kinematic_control
{
namespace
{
using Params = std::map<std::string, rclcpp::Parameter>;
constexpr char robot[] = R"(
<robot name="stpik_fixture">
  <link name="base"/><link name="left"/><link name="right"/>
  <link name="left_end"/><link name="right_end"/>
  <joint name="l" type="prismatic"><parent link="base"/><child link="left"/>
    <axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="10" velocity="0.001"/></joint>
  <joint name="r" type="prismatic"><parent link="base"/><child link="right"/>
    <origin xyz="0.09 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="0.001"/></joint>
  <joint name="le" type="fixed"><parent link="left"/><child link="left_end"/><origin xyz="0 0 0.1"/></joint>
  <joint name="re" type="fixed"><parent link="right"/><child link="right_end"/><origin xyz="0 0 0.1"/></joint>
</robot>)";

class StpikTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    model = std::make_shared<WholeBodyModel>();
    model->configure("world", "base", "left", "right", {"l"}, {"r"}, {0,1,2,3,4,5});
    backend = std::make_shared<KDLKinematicsBackend>();
    backend->configure(*model, robot, rclcpp::get_logger("stpik_test"));
    state.joints_valid = state.navigation_valid = state.ros_time_valid = true;
    state.ros_time_ns = 1000000000LL;
    state.joint_positions = state.joint_velocities = Eigen::VectorXd::Zero(2);
    backend->update(state);
    solver.configure(model->total_dofs());
    solver.set_velocity_limits(Eigen::VectorXd::Constant(model->total_dofs(), 1.0));
    pose = std::make_shared<FramePoseTask>();
    pose->configure("left_pose", "task_priority_kinematic_control/FramePoseTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "left")},
      {"gain", rclcpp::Parameter("gain", std::vector<double>(6, 2.0))}}, TaskContext{model, backend});
    pose->update(state, *backend);  // Capture the same initialized real target.
    tasks = {pose};
    options.wall_timeout = 60.0;
  }
  StpikAction::Goal goal(double displacement = 0.03, double angle = 0.1, double duration = 2.0)
  {
    auto start = backend->get_frame_state("left").pose;
    auto target = start;
    target.translation().z() += displacement;
    target.linear() = Eigen::AngleAxisd(angle, Eigen::Vector3d(1,2,3).normalized()).toRotationMatrix() * start.rotation();
    sura_manipulation_actions::CartesianPosePath path;
    std::string reason;
    EXPECT_TRUE(path.init(start, target, 1,1,1,1,0.01,0.05,10000,reason)) << reason;
    StpikAction::Goal out;
    out.trajectory = path.descriptor("world"); out.trajectory.duration = duration;
    out.task_id = "left_pose"; out.tip_frame = "left";
    out.tolerance_orientation.w = 1.0;
    out.path_tolerance = {0.02,0.02,0.02,0.3,0.3,0.3};
    out.goal_tolerance = {0.002,0.002,0.002,0.02,0.02,0.02};
    out.goal_time_tolerance = 0.5; return out;
  }
  StpikSnapshot snapshot() {return StpikTaskAccess::capture(state, model, backend, solver, tasks);}
  StpikAction::Result run(const StpikAction::Goal & input) {return StpikCheck::run(snapshot(), input, options);}
  void configure_local_joint_caps(double left, double right)
  {
    // Local fixtures define their velocity limits on the controller's KDL model.
    std::string description = robot;
    const std::string old_cap = "velocity=\"0.001\"";
    for (double cap : {left, right}) {
      const auto i = description.find(old_cap);
      ASSERT_NE(i, std::string::npos);
      description.replace(i, old_cap.size(), "velocity=\"" + std::to_string(cap) + "\"");
    }
    backend->configure(*model, description, rclcpp::get_logger("stpik_test"));
    backend->update(state);
  }

  StpikAction::Goal local_goal(bool moving)
  {
    configure_local_joint_caps(1.0, 1.0);
    auto request = goal(moving ? 0.05 : 0,0,2);
    auto nominal = std::make_shared<RobotNominalTask>();
    nominal->configure("robot_nominal","RobotNominalTask",{
      {"gain",rclcpp::Parameter("gain",std::vector<double>(8,0.0))}
    },TaskContext{model,backend});
    tasks.push_back(nominal);
    auto & p = request.prediction;
    p.global_progress = {0,1};
    p.start_progress = p.maximum_progress = moving ? 0.0 : 0.4;
    p.progress_rate_scale = moving ? 1.0 : 0.0;
    p.horizon = 0.2; p.budget = 10; p.improvement = 0;
    p.recovery_threshold = 0.02; p.gain = 2.5;
    options.dt = 0.025;
    std::vector<sura_manipulation_actions::BaseCoordinates> base(2,sura_manipulation_actions::BaseCoordinates::Zero());
    base.back()(2) = moving ? 0.05 : 0;
    std::string reason;
    EXPECT_TRUE(sura_manipulation_actions::buildWholeBodyNominal({0,2},base,
      {Eigen::Vector2d::Zero(),Eigen::Vector2d::Zero()},model->all_joint_names(),"world",
      request.nominal_joints,request.nominal_base,reason)) << reason;
    return request;
  }
  std::pair<StpikAction::Result,StpikAction::Result> compare(StpikAction::Goal request)
  {
    const auto start = snapshot();
    auto trial = [&](bool explore) {
      request.prediction.explore = explore;
      const auto report = predict_local_segment(start,request,options);
      const auto name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
      std::cout << "LOCAL_TRIAL," << name << "," << explore << "," << report.code << ","
                << report.configuration_error << "," << report.hierarchy_rank << ","
                << report.candidates << "," << report.compute_seconds << std::endl;
      if (const char * path = std::getenv("SURA_LOCAL_PLANNER_CSV")) {
        std::ofstream csv(path,std::ios::app);
        const auto write_prefix = [&] {
          csv << name << ',' << explore << ',' << report.code << ',' << report.compute_seconds << ',';
        };
        const auto write_diagnostics = [&](const auto & d) {
          csv << ',' << d.e_h_norm << ',' << d.e_g_norm << ',' << d.e_t_norm << ','
              << d.e_n_norm << ',' << d.operational_coupling << ',' << d.progress_predictor
              << ',' << d.d_rec << ',' << d.rho << ',' << d.r_g << ',' << d.sigma_min;
        };
        for (const auto & step : report.trace) {
          write_prefix();
          csv << step.elapsed << ',' << step.progress << ',' << step.confirmed_progress << ','
              << step.configuration_error << ',' << step.hierarchy_rank << ',' << step.clearance;
          for (double e : step.cartesian_error) {csv << ',' << e;}
          csv << ',';
          for (const auto & id : step.active_constraints) {csv << id << ' ';}
          write_diagnostics(step);
          csv << ",trace,," << report.selected_strategy << ",\n";
        }
        // Decision and candidate rows leave unavailable trace columns empty.
        const std::string empty_trace(12, ',');
        write_prefix();
        csv << "0," << request.prediction.start_progress << std::string(11, ',');
        write_diagnostics(report.decision_diagnostics);
        csv << ",decision,,,\n";
        for (size_t i = 0; i < report.explored_paths.size(); ++i) {
          const auto & candidate = report.explored_paths[i];
          const auto write_endpoint = [&](const auto & diagnostics, const char * kind) {
            write_prefix();
            csv << empty_trace;
            write_diagnostics(diagnostics);
            csv << ',' << kind << ',' << i << ',' << candidate.strategy << ','
                << candidate.mean_progress_rate_sign << '\n';
          };
          write_endpoint(candidate.first_diagnostics, "candidate_first");
          write_endpoint(candidate.last_diagnostics, "candidate_last");
        }
      }
      return report;
    };
    auto baseline = trial(false);
    return {baseline,trial(true)};
  }
  void block_motion()
  {
    auto base = std::make_shared<FramePoseTask>();
    base->configure("hold_base", "FramePoseTask", {}, TaskContext{model, backend});
    base->update(state, *backend);
    auto joints = std::make_shared<JointNominalTask>();
    joints->configure("hold_joints", "JointNominalTask", {}, TaskContext{model, backend});
    tasks = {base, joints, pose};
  }
  void collision(double radius, const std::string & id = "collision")
  {
    auto task = std::make_shared<SelfCollisionAvoidanceTask>();
    task->configure(id, "SelfCollisionAvoidanceTask", {
      {"capsule_names", rclcpp::Parameter("capsule_names", std::vector<std::string>{"a","b"})},
      {"capsules.a.start_frame", rclcpp::Parameter("capsules.a.start_frame", "left")},
      {"capsules.a.end_frame", rclcpp::Parameter("capsules.a.end_frame", "left_end")},
      {"capsules.b.start_frame", rclcpp::Parameter("capsules.b.start_frame", "right")},
      {"capsules.b.end_frame", rclcpp::Parameter("capsules.b.end_frame", "right_end")},
      {"capsules.a.radius", rclcpp::Parameter("capsules.a.radius", radius)},
      {"capsules.b.radius", rclcpp::Parameter("capsules.b.radius", radius)},
      {"safe_distance", rclcpp::Parameter("safe_distance", 0.02)},
      {"activation_distance", rclcpp::Parameter("activation_distance", 0.06)},
      {"release_distance", rclcpp::Parameter("release_distance", 0.08)}}, TaskContext{model, backend});
    tasks.insert(tasks.begin(), task);
  }
  std::shared_ptr<WholeBodyModel> model;
  KinematicsBackendPtr backend;
  HierarchySolver solver;
  WholeBodyState state;
  std::shared_ptr<FramePoseTask> pose;
  std::vector<std::shared_ptr<TaskBase>> tasks;
  StpikOptions options;
};

DisturbanceAnchor disturbance_anchor(const StpikAction::Goal & goal, bool fixed_base = false)
{
  DisturbanceAnchor anchor;
  anchor.position_scale = 0.1;
  anchor.angle_scale = 0.5;
  anchor.fixed_base = fixed_base;
  anchor.progress = 0.4;
  anchor.pose_task = goal.task_id;
  anchor.pose_target = goal.trajectory.start_pose;
  anchor.command.header.frame_id = "world";
  anchor.command.base_pose.orientation.w = 1.0;
  anchor.command.joint_names = {"l", "r"};
  anchor.command.positions = anchor.command.velocities = {0.0, 0.0};
  anchor.nominal = anchor.command;
  return anchor;
}

TEST_F(StpikTest, DisturbanceInManifoldPreservesTheCartesianTaskAndIsSeeded)
{
  const auto anchor = disturbance_anchor(local_goal(false));
  DisturbanceRequest request;
  request.mode = "in_manifold";
  request.tangent_norm = 0.15;
  request.duration = 0.2;
  request.seed = 7;

  DisturbancePlanner planner(snapshot(), anchor, options);
  const auto plan = planner.plan(request, false);
  DisturbanceResult result;
  for (const auto & point : plan.path) {
    planner.measure(point, result);
    EXPECT_NEAR(result.hierarchy_error_norm, 0.0, 1e-8);
  }
  EXPECT_DOUBLE_EQ(plan.duration, request.duration);
  EXPECT_NEAR(result.tangent_norm, request.tangent_norm, 1e-5);
  EXPECT_NEAR(result.normal_norm, 0.0, 1e-8);

  DisturbancePlanner repeated(snapshot(), anchor, options);
  const auto second = repeated.plan(request, false);
  DisturbanceResult again;
  repeated.measure(second.path.back(), again);
  EXPECT_EQ(result.delta_joints, again.delta_joints);
  EXPECT_EQ(result.delta_base, again.delta_base);
}

TEST_F(StpikTest, DisturbanceNormalAndCombinedReachRequestedNorms)
{
  auto anchor = disturbance_anchor(local_goal(false), true);
  // A fixed-base run excludes all six base coordinates even if the global
  // nominal base differs from the measured base.
  anchor.nominal.base_pose.position.x = 0.5;
  for (const auto & mode : {"off_manifold", "combined"}) {
    DisturbanceRequest request;
    request.mode = mode;
    request.normal_norm = 0.1;
    request.tangent_norm = request.mode == "combined" ? 0.15 : 0.0;
    request.seed = 7;
    DisturbancePlanner planner(snapshot(), anchor, options);
    const auto plan = planner.plan(request, false);
    DisturbanceResult result;
    planner.measure(plan.path.back(), result);
    EXPECT_NEAR(result.tangent_norm, request.tangent_norm, 1e-8);
    EXPECT_NEAR(result.normal_norm, request.normal_norm, 1e-8);
    for (double axis : result.delta_base) {EXPECT_DOUBLE_EQ(axis, 0.0);}
    EXPECT_TRUE(plan.path.back().base_position.isZero(0.0));
    EXPECT_TRUE(plan.path.back().base_rpy.isZero(0.0));
  }
}

TEST_F(StpikTest, DisturbanceRejectsJointLimitAndCollisionAlongThePath)
{
  const auto anchor = disturbance_anchor(local_goal(false), true);
  DisturbanceRequest request;
  request.mode = "off_manifold";
  request.normal_norm = 0.5;
  request.seed = 7;
  const auto expect_rejection = [&](const std::string & reason) {
      DisturbancePlanner planner(snapshot(), anchor, options);
      try {
        planner.plan(request, false);
        ADD_FAILURE() << "Unsafe disturbance was accepted";
      } catch (const std::runtime_error & exception) {
        EXPECT_NE(std::string(exception.what()).find(reason), std::string::npos) << exception.what();
      }
    };
  auto limits = std::make_shared<JointLimitsTask>();
  limits->configure("joint_limits", "JointLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-0.02, -1.0})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{0.02, 1.0})}},
    TaskContext{model, backend});
  tasks.insert(tasks.begin(), limits);
  expect_rejection("JOINT_LIMIT");
  tasks.erase(tasks.begin());
  collision(0.02);
  expect_rejection("COLLISION_CLEARANCE");
}

class DisturbanceRuntimeTest : public StpikTest
{
protected:
  // RuntimeNode creates a TF listener whose internal node uses the default context.
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void exercise(bool enabled)
  {
    using namespace std::chrono_literals;
    using Service = sura_manipulation_actions::srv::InjectDisturbance;
    rclcpp::NodeOptions node_options;
    node_options.automatically_declare_parameters_from_overrides(true);
    node_options.parameter_overrides({
      rclcpp::Parameter("robot_description", robot),
      rclcpp::Parameter("world_frame", "world"), rclcpp::Parameter("base_frame", "base"),
      rclcpp::Parameter("left_tip_frame", "left"), rclcpp::Parameter("right_tip_frame", "right"),
      rclcpp::Parameter("left_arm_joints", std::vector<std::string>{"l"}),
      rclcpp::Parameter("right_arm_joints", std::vector<std::string>{"r"}),
      rclcpp::Parameter("task_ids", std::vector<std::string>{"left_pose", "robot_nominal"}),
      rclcpp::Parameter("tasks.left_pose.plugin", "task_priority_kinematic_control/FramePoseTask"),
      rclcpp::Parameter("tasks.left_pose.frame_id", "left"),
      rclcpp::Parameter("tasks.robot_nominal.plugin", "task_priority_kinematic_control/RobotNominalTask"),
      rclcpp::Parameter("tasks.robot_nominal.priority", 10.0),
      rclcpp::Parameter("navigator_topic", "/j3/navigation"),
      rclcpp::Parameter("joint_states_topic", "/j3/joints"),
      rclcpp::Parameter("base_command_topic", "/j3/base_command"),
      rclcpp::Parameter("left_arm_command_topic", "/j3/left_arm_command"),
      rclcpp::Parameter("right_arm_command_topic", "/j3/right_arm_command"),
      rclcpp::Parameter("rate_hz", 200.0)});
    if (enabled) {
      node_options.append_parameter_override("disturbance.enabled", true);
      node_options.append_parameter_override("disturbance.kinematic", true);
    }
    auto runtime = std::make_shared<RuntimeNode>(node_options);
    auto peer = std::make_shared<rclcpp::Node>("disturbance_test");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(runtime);
    executor.add_node(peer);
    auto client = peer->create_client<Service>("/task_priority_runtime/inject_disturbance");
    auto request = std::make_shared<Service::Request>();
    request->mode = "in_manifold";
    request->duration = 0.3;
    request->trigger_progress = 0.4;
    request->tangent_norm = 0.15;
    request->seed = 7;

    ASSERT_TRUE(client->wait_for_service(2s));
    auto armed = client->async_send_request(request);
    ASSERT_EQ(executor.spin_until_future_complete(armed, 2s), rclcpp::FutureReturnCode::SUCCESS);
    const auto response = armed.get();
    ASSERT_EQ(response->accepted, enabled) << response->message;
    if (!enabled) {
      EXPECT_NE(response->message.find("disabled"), std::string::npos);
      return;
    }

    auto navigator = peer->create_publisher<sura_msgs::msg::Navigator>("/j3/navigation", 10);
    auto joints = peer->create_publisher<sensor_msgs::msg::JointState>("/j3/joints", 10);
    auto publisher = peer->create_publisher<DisturbanceAnchor>(
      "/task_priority/check_cartesian_trajectory/disturbance/anchor", 1);
    auto anchor = disturbance_anchor(goal(0.0, 0.0));
    anchor.id = response->id;
    anchor.progress = 0.39;
    sensor_msgs::msg::JointState observed;
    observed.name = {"l", "r"};
    observed.position = {0.0, 0.0};
    DisturbanceResult::ConstSharedPtr result;
    size_t results = 0;
    const auto qos = rclcpp::QoS(1).reliable().transient_local();
    auto subscription = peer->create_subscription<DisturbanceResult>(
      "/task_priority_runtime/disturbance_result", qos,
      [&](DisturbanceResult::ConstSharedPtr message) {result = std::move(message); ++results;});
    bool state_ready = false;
    auto task_state = peer->create_subscription<msg::TaskState>(
      "/task_priority/tasks/left_pose/state", rclcpp::QoS(1).best_effort(),
      [&](msg::TaskState::ConstSharedPtr message) {
        state_ready = message->active && message->has_frame_pose;
      });
    auto timer = peer->create_wall_timer(10ms, [&] {
        navigator->publish(sura_msgs::msg::Navigator());
        joints->publish(observed);
        publisher->publish(anchor);
      });
    const auto discovery_deadline = std::chrono::steady_clock::now() + 5s;
    while ((!state_ready || publisher->get_subscription_count() == 0 ||
      subscription->get_publisher_count() == 0) && std::chrono::steady_clock::now() < discovery_deadline)
    {executor.spin_once(10ms);}
    ASSERT_TRUE(state_ready);
    ASSERT_GT(publisher->get_subscription_count(), 0u);
    ASSERT_GT(subscription->get_publisher_count(), 0u);
    const auto before_trigger = std::chrono::steady_clock::now() + 300ms;
    while (std::chrono::steady_clock::now() < before_trigger) {executor.spin_once(10ms);}
    ASSERT_FALSE(result);
    anchor.progress = 0.4;
    const auto triggered = std::chrono::steady_clock::now();
    while (!result && std::chrono::steady_clock::now() - triggered < 5s) {executor.spin_once(10ms);}
    ASSERT_TRUE(result);
    EXPECT_EQ(result->id, response->id);
    EXPECT_FALSE(result->infeasible) << result->reason;
    EXPECT_DOUBLE_EQ(result->trigger_progress, 0.4);
    EXPECT_NEAR(result->tangent_norm, 0.15, 1e-5);
    EXPECT_GE(std::chrono::steady_clock::now() - triggered, 290ms);
    const auto after_trigger = std::chrono::steady_clock::now() + 300ms;
    while (std::chrono::steady_clock::now() < after_trigger) {executor.spin_once(10ms);}
    EXPECT_EQ(results, 1u);

    // A late subscriber still receives that one terminal result.
    DisturbanceResult::ConstSharedPtr late;
    auto latched = peer->create_subscription<DisturbanceResult>(
      "/task_priority_runtime/disturbance_result", qos,
      [&](DisturbanceResult::ConstSharedPtr message) {late = std::move(message);});
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!late && std::chrono::steady_clock::now() < deadline) {executor.spin_once(10ms);}
    ASSERT_TRUE(late);
    EXPECT_EQ(late->id, result->id);
  }
};

TEST_F(DisturbanceRuntimeTest, DisabledServiceRejectsRequest) {exercise(false);}
TEST_F(DisturbanceRuntimeTest, FiresOnceAtProgressAndLatchesResult) {exercise(true);}

// Facing fixture: both tools on the world X axis; the left prismatic joint changes the distance.
class FacingStpikTest : public StpikTest
{
protected:
  void SetUp() override
  {
    StpikTest::SetUp();
    facing = std::make_shared<EndEffectorsFacingTask>();
    facing->configure("facing", "EndEffectorsFacingTask", {
      {"enabled", rclcpp::Parameter("enabled", true)},
      {"priority", rclcpp::Parameter("priority", 1.0)},
      {"left_frame", rclcpp::Parameter("left_frame", "left")},
      {"right_frame", rclcpp::Parameter("right_frame", "right")},
      {"left_pointing_axis", rclcpp::Parameter("left_pointing_axis", std::vector<double>{1, 0, 0})},
      {"right_pointing_axis", rclcpp::Parameter("right_pointing_axis", std::vector<double>{-1, 0, 0})},
      {"gain", rclcpp::Parameter("gain", std::vector<double>(6, 2.0))}}, TaskContext{model, backend});
    nominal = std::make_shared<RobotNominalTask>();
    nominal->configure("robot_nominal", "RobotNominalTask", {
      {"enabled", rclcpp::Parameter("enabled", true)},
      {"priority", rclcpp::Parameter("priority", 2.0)},
      {"gain", rclcpp::Parameter("gain", std::vector<double>(8, 1.0))}},
      TaskContext{model, backend});
    tasks = {facing, nominal};
  }
  StpikAction::Goal facing_goal(int duration = 2)
  {
    StpikAction::Goal out;
    out.trajectory.header.frame_id = "world";
    out.task_id = "facing";
    out.nominal_activation = {false, false, false, false, false, false, true, true};
    out.nominal_base.header.frame_id = "world";
    out.nominal_base.joint_names = {"floating_base"};
    out.facing_path.left_goal_axis.x = 1.0;
    out.facing_path.right_goal_axis.x = -1.0;
    for (int i = 0; i <= 1; ++i) {
      sura_manipulation_actions::msg::FacingPathPoint point;
      point.progress = i;
      point.left_pointing_axis.x = 1.0;
      point.right_pointing_axis.x = -1.0;
      point.roll_angle = std::acos(-1.0);
      point.distance = 0.09 + 0.03 * i;
      out.facing_path.points.push_back(point);
      trajectory_msgs::msg::JointTrajectoryPoint joint;
      joint.positions = {-0.03 * i, 0.0};
      joint.time_from_start.sec = duration * i;
      out.nominal_joints.points.push_back(joint);
      // A base pose far from the measured one: the mask must keep it from moving the base.
      sura_manipulation_actions::BaseCoordinates base = sura_manipulation_actions::BaseCoordinates::Zero();
      base(0) = 0.5;
      out.nominal_base.points.push_back(sura_manipulation_actions::baseTrajectoryPoint(
        base, sura_manipulation_actions::BaseCoordinates::Zero(),
        sura_manipulation_actions::BaseCoordinates::Zero(), joint.time_from_start));
    }
    out.nominal_joints.joint_names = {"l", "r"};
    out.nominal_progress = {0.0, 1.0};
    out.path_tolerance = {0.05, 0.05, 0.05, 0.05, 0.05, 0.005};
    out.goal_tolerance = {0.01, 0.01, 0.01, 0.01, 0.01, 0.001};
    out.goal_time_tolerance = 1.0;
    return out;
  }
  std::shared_ptr<EndEffectorsFacingTask> facing;
  std::shared_ptr<RobotNominalTask> nominal;
};

TEST_F(FacingStpikTest, DisturbanceUsesFrozenFacingReferenceWithFixedBase)
{
  const auto goal = facing_goal();
  auto anchor = disturbance_anchor(goal, true);
  anchor.pose_task.clear();
  anchor.facing_tasks = {"facing"};
  namespace facing_geometry = sura_manipulation_actions::facing;
  const facing_geometry::PureAxis left{0, 1.0}, right{0, -1.0};
  const facing_geometry::Reference target{left.vector(), right.vector(), std::acos(-1.0), 0.09};
  facing_geometry::Path path;
  std::string reason;
  ASSERT_TRUE(path.init({{0.0, target}, {1.0, target}}, reason)) << reason;
  anchor.facing_target = facing_geometry::referenceMessage(left, right, path, 0.0, 0.0);
  anchor.command.activation = goal.nominal_activation;
  DisturbanceRequest request;
  request.mode = "off_manifold";
  request.normal_norm = 0.15;
  request.seed = 7;

  DisturbancePlanner planner(snapshot(), anchor, options);
  const auto plan = planner.plan(request, false);
  DisturbanceResult result;
  planner.measure(plan.path.back(), result);
  EXPECT_NEAR(result.normal_norm, request.normal_norm, 1e-8);
  EXPECT_NEAR(result.tangent_norm, 0.0, 1e-8);
  EXPECT_EQ(result.delta_base, (std::array<double, 6>{}));
}

TEST_F(FacingStpikTest, SimulatesTheFacingPathWithTheMaskedRobotNominal)
{
  const auto result = run(facing_goal());
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.code << ": " << result.message;
  ASSERT_EQ(result.joint_positions.size(), 2u);
  EXPECT_NEAR(result.joint_positions[0], -0.03, 0.002);
  EXPECT_NEAR(result.base_pose.position.x, 0.0, 1e-9);
  // The live tasks are untouched by the isolated simulation.
  EXPECT_FALSE(nominal->has_live_reference());
}

class SplitFacingStpikTest : public FacingStpikTest
{
protected:
  void SetUp() override
  {
    FacingStpikTest::SetUp();
    const auto configure = [this](FacingTaskCommon & task, const std::string & id,
        const std::string & plugin, double priority, std::vector<double> gain, Params parameters = {}) {
        parameters.insert({
          {"enabled", rclcpp::Parameter("enabled", true)},
          {"priority", rclcpp::Parameter("priority", priority)},
          {"left_frame", rclcpp::Parameter("left_frame", "left")},
          {"right_frame", rclcpp::Parameter("right_frame", "right")},
          {"offset_timeout", rclcpp::Parameter("offset_timeout", 0.0)},
          {"gain", rclcpp::Parameter("gain", gain)}});
        task.configure(id, plugin, parameters, TaskContext{model, backend});
      };
    configure(*pointing, "Facing_pointing", "FacingPointingTask", 24.0, std::vector<double>(4, 2.0));
    configure(*roll, "Facing_roll", "FacingRollTask", 25.0, {2.0}, {
      {"mode", rclcpp::Parameter("mode", "set_based")},
      {"align_activate", rclcpp::Parameter("align_activate", 0.3)},
      {"activate_at", rclcpp::Parameter("activate_at", 0.4)},
      {"hold_at", rclcpp::Parameter("hold_at", 0.3)}});
    configure(*distance, "Facing_distance", "FacingDistanceTask", 26.0, {2.0}, {
      {"mode", rclcpp::Parameter("mode", "equality")},
      {"measure", rclcpp::Parameter("measure", "signed")}});
    configure(*max_distance, "Facing_max_distance", "FacingDistanceTask", 3.0, {2.0}, {
      {"mode", rclcpp::Parameter("mode", "set_based")},
      {"measure", rclcpp::Parameter("measure", "euclidean")},
      {"activate_at", rclcpp::Parameter("activate_at", 0.125)},
      {"hold_at", rclcpp::Parameter("hold_at", 0.12)},
      {"limit", rclcpp::Parameter("limit", 0.14)}});
    nominal->set_priority(29.0);
    facing->set_enabled(false);
    tasks = {facing, max_distance, pointing, roll, distance, nominal};
    Eigen::Isometry3d shift = Eigen::Isometry3d::Identity();
    shift.translation().x() = 0.04;
    std::string reason;
    for (const auto & task : {static_cast<FacingTaskCommon *>(pointing.get()),
        static_cast<FacingTaskCommon *>(roll.get()), static_cast<FacingTaskCommon *>(distance.get())})
    {
      auto & offset = task->offset(FacingTaskCommon::Side::Right);
      ASSERT_TRUE(offset.set(shift));
      ASSERT_TRUE(offset.set_use(true, reason)) << reason;
    }
  }

  StpikAction::Goal split_goal()
  {
    auto request = facing_goal();
    request.task_id = pointing->id();
    request.facing_tasks = {pointing->id(), roll->id(), distance->id(), max_distance->id()};
    for (auto & sample : request.facing_path.points) {sample.distance += 0.04;}
    return request;
  }

  Preparation::Goal posture_goal(const StpikAction::Goal & check)
  {
    Preparation::Goal request;
    sura_manipulation_actions::facing::copyCheckSettings(check, request);
    request.facing_transition_base = check.nominal_base.points.front();
    request.robot_description = robot;
    request.robot_description_semantic = R"(<robot name="stpik_fixture"><virtual_joint
      name="root" type="floating" parent_frame="world" child_link="base"/></robot>)";
    request.scene.robot_model_name = "stpik_fixture";
    request.scene.robot_state.joint_state.name = model->all_joint_names();
    request.scene.robot_state.joint_state.position = {state.joint_positions(0), state.joint_positions(1)};
    return request;
  }

  void add_joint_limits()
  {
    auto joint_limits = std::make_shared<JointLimitsTask>();
    joint_limits->configure("joint_limits", "JointLimitsTask", {
      {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-2.0, -2.0})},
      {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{2.0, 2.0})}},
      TaskContext{model, backend});
    tasks.insert(tasks.begin(), joint_limits);
  }

  std::shared_ptr<FacingPointingTask> pointing = std::make_shared<FacingPointingTask>();
  std::shared_ptr<FacingRollTask> roll = std::make_shared<FacingRollTask>();
  std::shared_ptr<FacingDistanceTask> distance = std::make_shared<FacingDistanceTask>();
  std::shared_ptr<FacingDistanceTask> max_distance = std::make_shared<FacingDistanceTask>();
};

class FacingPredictionTest : public SplitFacingStpikTest
{
protected:
  void SetUp() override
  {
    SplitFacingStpikTest::SetUp();
    configure_local_joint_caps(1.0, 1.0);
  }

  StpikAction::Goal predictive_goal()
  {
    auto request = split_goal();
    request.facing_guard_tasks = {max_distance->id()};
    auto & prediction = request.prediction;
    prediction.global_progress = request.nominal_progress;
    prediction.horizon = 0.2;
    prediction.budget = 5.0;
    prediction.improvement = 0.0;
    prediction.recovery_threshold = 0.05;
    options.dt = 0.025;
    return request;
  }
};

TEST_F(FacingPredictionTest, KeepsTheFeasibleNominalAndReportsBothToolsWithoutAPlanningScene)
{
  const auto request = predictive_goal();
  EXPECT_TRUE(request.prediction.robot_description.empty());
  EXPECT_TRUE(request.prediction.robot_description_semantic.empty());
  EXPECT_TRUE(request.prediction.scene.robot_model_name.empty());
  PredictionVisualization visualize;
  const auto result = predict_local_segment(snapshot(), request, options, {}, &visualize);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << ": " << result.message;
  EXPECT_EQ(result.selected_strategy, "nominal");
  EXPECT_DOUBLE_EQ(result.segment_cost, result.continuation_cost);
  EXPECT_EQ(result.candidates, 1u);
  EXPECT_NEAR(result.segment.progress.back(), 0.1, 1e-12);
  EXPECT_EQ(result.prefix_rank, 2u);
  EXPECT_EQ(result.null_space_dimension, 0u);
  EXPECT_NEAR(result.base_pose.position.x, 0.0, 1e-12);
  ASSERT_FALSE(result.trace.empty());
  const auto & first = result.trace.front();
  EXPECT_DOUBLE_EQ(result.decision_diagnostics.d_rec, result.null_space_dimension);
  EXPECT_DOUBLE_EQ(result.decision_diagnostics.e_g_norm, first.e_g_norm);
  EXPECT_DOUBLE_EQ(first.e_g_norm, 0.0);
  EXPECT_TRUE(std::isnan(first.rho));
  EXPECT_DOUBLE_EQ(first.e_t_norm, 0.0);
  EXPECT_DOUBLE_EQ(first.progress_predictor, 0.0);
  EXPECT_TRUE(std::isfinite(first.e_h_norm));
  EXPECT_TRUE(std::isfinite(first.e_n_norm));
  EXPECT_TRUE(std::isfinite(first.operational_coupling));
  EXPECT_TRUE(std::isfinite(first.sigma_min));
  // The maximum-distance guard uses the unshifted tools (0.09 m apart).
  EXPECT_NEAR(first.r_g, (0.125 - 0.09) / request.prediction.position_scale, 1e-12);
  EXPECT_NEAR(first.right_tool_pose.position.x - first.tip_pose.position.x, 0.13, 1e-12);
  EXPECT_TRUE(result.explored_paths.empty());
  EXPECT_FALSE(visualize);
  ASSERT_EQ(result.trace.size(), 5u);
  EXPECT_DOUBLE_EQ(result.trace[1].elapsed, request.prediction.dt);
  EXPECT_EQ(first.clearance, std::numeric_limits<double>::infinity());
  EXPECT_LT(result.compute_seconds, 1.0);
}

TEST_F(FacingPredictionTest, ExtendsExploredAndAcceptedToolPathsUntilRejoin)
{
  state.joint_positions(0) = 0.004;
  auto request = predictive_goal();
  request.prediction.visualization_budget = 2.0;
  request.prediction.strategies = {"nominal", "forward_posture"};
  request.prediction.posture_offsets = {0.05, 0.1};
  request.prediction.incumbent_strategy = "forward_posture";
  request.prediction.rejoin_periods = 2;
  options.rejoin_position_tolerance = 0.001;
  PredictionVisualization visualize;
  const auto result = predict_local_segment(snapshot(), request, options, {}, &visualize);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << ": " << result.message;
  EXPECT_TRUE(result.explored_paths.empty());
  ASSERT_TRUE(visualize);
  const auto paths = visualize([] {return false;});
  ASSERT_GT(paths.explored_paths.size(), 1u);
  for (const auto & candidate : paths.explored_paths) {
    EXPECT_TRUE(candidate.rejoined) << candidate.strategy << ", cost=" << candidate.cost;
    EXPECT_EQ(candidate.poses.size(), candidate.right_poses.size());
    EXPECT_TRUE(std::isfinite(candidate.first_diagnostics.sigma_min));
    EXPECT_TRUE(std::isfinite(candidate.last_diagnostics.e_g_norm));
    EXPECT_DOUBLE_EQ(candidate.first_diagnostics.d_rec, 0.0);
    EXPECT_DOUBLE_EQ(candidate.mean_progress_rate_sign, 1.0);
  }
  ASSERT_GT(paths.left_path.poses.size(), result.trace.size());
  ASSERT_EQ(paths.left_path.poses.size(), paths.right_path.poses.size());
  EXPECT_EQ(paths.left_path.poses.front().pose, result.trace.front().tip_pose);
  EXPECT_EQ(paths.right_path.poses.front().pose, result.trace.front().right_tool_pose);
}

TEST_F(FacingPredictionTest, ChecksTheTimedNominalWithoutSelectingAnExplorationStrategy)
{
  auto request = predictive_goal();
  const auto baseline = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(baseline.outcome, baseline.SUCCESS) << baseline.message;

  request.prediction.global_continuation = baseline.segment;
  request.prediction.strategies = {"physical_progress"};
  const auto result = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.message;
  EXPECT_TRUE(result.nominal_checked);
  EXPECT_FALSE(result.recovery_required);
  EXPECT_EQ(result.selected_strategy, "nominal");
  EXPECT_EQ(result.segment, request.prediction.global_continuation);
  EXPECT_EQ(result.candidates, 1u);
}

TEST_F(FacingPredictionTest, ProjectsTheMeasuredStateWithTheTimedStream)
{
  const auto request = predictive_goal();
  const auto result = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.message;
  auto prediction = request.prediction;
  prediction.streamed_prefix = result.segment;
  prediction.streamed_stamp.sec = 1;
  auto measured = state;
  measured.joint_positions(0) += 0.001;
  sura_manipulation_actions::WholeBodyNominal nominal;
  std::string reason;
  ASSERT_TRUE(nominal.init(result.segment.joints, result.segment.base, reason)) << reason;
  sura_manipulation_actions::WholeBodyNominalSample before, after;
  ASSERT_TRUE(nominal.sample(0.1, before, reason)) << reason;
  ASSERT_TRUE(nominal.sample(0.2, after, reason)) << reason;
  ASSERT_TRUE(project_streamed_state(measured, prediction, 1100000000, 0.2,
    model->all_joint_names(), reason)) << reason;
  EXPECT_TRUE(measured.joint_positions.isApprox(state.joint_positions +
    (Eigen::Vector2d() << 0.001, 0.0).finished() + after.joints - before.joints));
  EXPECT_FALSE(project_streamed_state(measured, prediction, 1100000000, 0.3,
    model->all_joint_names(), reason));
}

TEST_F(FacingPredictionTest, SnapshotIgnoresBaseDriftAndChecksJointDrift)
{
  const auto captured = StpikTaskAccess::capture(state, model, backend, solver, tasks, {},
    std::nullopt, {pointing->id(), roll->id(), distance->id()});
  state.base_position.x() += 0.10;
  state.base_rpy.z() += 0.10;
  state.joint_positions(0) += 0.019;
  std::string reason;
  const auto compatible = [&] {
      return StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason);
    };
  EXPECT_TRUE(compatible()) << reason;
  state.joint_positions(0) += 0.002;
  EXPECT_FALSE(compatible());
  EXPECT_EQ(reason, "Robot configuration changed since STPIK snapshot");
}

TEST_F(FacingPredictionTest, StartsFromTheFirstMovingPhase)
{
  auto request = predictive_goal();
  auto stationary = request.facing_path.points.front();
  stationary.progress = 0.4;
  request.facing_path.points.insert(request.facing_path.points.begin() + 1, stationary);
  request.prediction.global_progress.front() = 0.4;
  request.prediction.start_progress = request.prediction.maximum_progress = 0.4;
  const auto result = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << ": " << result.message;
  EXPECT_EQ(result.selected_strategy, "nominal");
  EXPECT_NEAR(result.segment.progress.front(), 0.4, 1e-12);
  EXPECT_NEAR(result.segment.progress.back(), 0.5, 1e-12);
}

TEST_F(FacingPredictionTest, SnapshotAllowsStreamedFollowerTargetsButChecksGuardTargets)
{
  namespace facing = sura_manipulation_actions::facing;
  using Side = FacingTaskCommon::Side;
  const auto captured = StpikTaskAccess::capture(state, model, backend, solver, tasks, {},
    std::nullopt, {pointing->id(), roll->id(), distance->id()});
  const auto request = predictive_goal();
  facing::PureAxis left, right;
  facing::Path path;
  std::string reason;
  ASSERT_TRUE(facing::fromMessage(request.facing_path, left, right, path, reason)) << reason;
  const auto command = facing::referenceMessage(left, right, path, 0.5, 0.1);
  ASSERT_TRUE(pointing->set_facing_reference(command, reason)) << reason;
  ASSERT_TRUE(roll->set_facing_reference(command, reason)) << reason;
  ASSERT_TRUE(distance->set_facing_reference(command, reason)) << reason;
  const auto compatible = [&] {
      return StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason);
    };
  EXPECT_TRUE(compatible()) << reason;
  auto & guard_offset = max_distance->offset(Side::Right);
  ASSERT_TRUE(guard_offset.set(Eigen::Isometry3d::Identity()));
  ASSERT_TRUE(guard_offset.set_use(true, reason)) << reason;
  EXPECT_FALSE(compatible());
}

TEST_F(FacingPredictionTest, SlowsTheFacingProgressWhenAFullSpeedContinuationExceedsAJointLimit)
{
  state.joint_positions(0) = 0.001;
  configure_local_joint_caps(0.012, 0.012);
  auto request = predictive_goal();
  // Resolve the narrow velocity margin of the moving recovery candidate.
  request.prediction.dt = 0.0125;
  request.prediction.weights = {1, 1, 20, 0, 0, 0, 0, 0};
  request.prediction.strategies = {"nominal"};
  const auto captured = snapshot();
  const auto baseline = predict_local_segment(captured, request, options);
  ASSERT_EQ(baseline.code, "NO_LOCAL_CONTINUATION") << baseline.message;
  EXPECT_NE(baseline.message.find("Controller joint velocity bound"), std::string::npos);
  request.prediction.strategies.push_back("physical_progress");
  const auto result = predict_local_segment(captured, request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << ": " << result.message;
  EXPECT_EQ(result.selected_strategy, "physical_progress");
  EXPECT_NEAR(result.segment.progress.back(), 0.05, 1e-12);
  EXPECT_NEAR(result.base_pose.position.x, 0.0, 1e-12);
}

TEST_F(FacingPredictionTest, ReplaysTheSelectedRecoveryPrefixAtTheControllerStep)
{
  state.joint_positions(0) = 0.001;
  const auto captured = snapshot();
  const auto nominal = predict_local_segment(captured, predictive_goal(), options);
  ASSERT_EQ(nominal.outcome, nominal.SUCCESS) << nominal.message;

  configure_local_joint_caps(0.012, 0.012);
  auto request = predictive_goal();
  request.prediction.global_continuation = nominal.segment;
  request.prediction.strategies = {"nominal", "physical_progress"};
  request.prediction.weights = {1, 1, 20, 0, 0, 0, 0, 0};
  request.prediction.in_recovery = true;
  request.prediction.budget = 1e-9;
  request.prediction.recovery_budget = 5.0;
  options.dt = 0.01;
  PredictionVisualization visualize;
  const auto result = predict_local_segment(snapshot(), request, options, {}, &visualize);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << ": " << result.message;
  EXPECT_EQ(result.selected_strategy, "physical_progress");
  ASSERT_GT(result.trace.size(), 2u);
  EXPECT_DOUBLE_EQ(result.trace[1].elapsed, options.dt);
  EXPECT_NEAR(result.trace.back().elapsed, request.prediction.horizon, 1e-12);
}

TEST_F(FacingPredictionTest, CompletesTheFirstRecoveryRolloutAfterTheSearchBudgetExpires)
{
  const auto captured = snapshot();
  auto request = predictive_goal();
  request.prediction.budget = 1e-9;
  request.prediction.recovery_budget = 1e-9;
  PredictionVisualization visualize;
  const auto nominal = predict_local_segment(captured, request, options, {}, &visualize);
  ASSERT_EQ(nominal.code, "PREDICTION_TIMEOUT");

  request.prediction.in_recovery = true;
  const auto recovery = predict_local_segment(captured, request, options, {}, &visualize);
  ASSERT_EQ(recovery.outcome, recovery.SUCCESS) << recovery.code << ": " << recovery.message;
  EXPECT_TRUE(recovery.nominal_checked);
  EXPECT_EQ(recovery.candidates, 1u);
  EXPECT_GT(recovery.compute_seconds, request.prediction.recovery_budget);
  ASSERT_FALSE(recovery.trace.empty());
  EXPECT_NEAR(recovery.trace.back().elapsed, request.prediction.horizon, 1e-12);
}

TEST_F(FacingPredictionTest, TheFirstRecoveryRolloutStillHonorsTheHardCheckTimeout)
{
  auto request = predictive_goal();
  request.prediction.in_recovery = true;
  request.prediction.recovery_budget = 1e-9;
  options.wall_timeout = 1e-12;
  PredictionVisualization visualize;
  const auto result = predict_local_segment(snapshot(), request, options, {}, &visualize);
  EXPECT_EQ(result.outcome, result.UNAVAILABLE);
  EXPECT_EQ(result.code, "CHECK_TIMEOUT");
  EXPECT_FALSE(result.nominal_checked);
}

TEST_F(FacingPredictionTest, StopsInsideTheNominalRolloutWhenCanceled)
{
  const auto captured = snapshot();
  auto request = predictive_goal();
  const auto nominal = predict_local_segment(captured, request, options);
  ASSERT_EQ(nominal.outcome, nominal.SUCCESS) << nominal.message;

  request.prediction.global_continuation = nominal.segment;
  request.prediction.dt = 0.001;
  unsigned polls = 0;
  PredictionVisualization visualize;
  const auto result = predict_local_segment(
    captured, request, options, [&] {return ++polls >= 20;}, &visualize);
  EXPECT_EQ(result.outcome, result.CANCELED);
  EXPECT_LT(result.time_from_start, request.prediction.horizon);
  EXPECT_FALSE(visualize);
}

TEST_F(FacingPredictionTest, CancelingACheckGoalFreesTheControllerForTheNextPrediction)
{
  using namespace std::chrono_literals;
  auto context = std::make_shared<rclcpp::Context>();
  context->init(0, nullptr);
  auto node = std::make_shared<rclcpp::Node>("prediction_cancel_test", rclcpp::NodeOptions().context(context));
  rclcpp::ExecutorOptions executor_options;
  executor_options.context = context;
  rclcpp::executors::SingleThreadedExecutor executor(executor_options);
  executor.add_node(node);
  StpikCheckIO io;
  io.configure(node.get(), [this](const auto &, const auto &) {return snapshot();},
    [](const auto &, const auto &, const auto &, auto &) {return true;});
  auto client = rclcpp_action::create_client<StpikAction>(node, "task_priority/check_cartesian_trajectory");
  ASSERT_TRUE(client->wait_for_action_server(2s));

  auto request = predictive_goal();
  auto long_prediction = request;
  long_prediction.prediction.dt = 0.000025;
  auto sent = client->async_send_goal(long_prediction);
  ASSERT_EQ(executor.spin_until_future_complete(sent, 2s), rclcpp::FutureReturnCode::SUCCESS);
  auto handle = sent.get();
  ASSERT_TRUE(handle);
  auto canceled = client->async_cancel_goal(handle);
  ASSERT_EQ(executor.spin_until_future_complete(canceled, 2s), rclcpp::FutureReturnCode::SUCCESS);
  ASSERT_FALSE(canceled.get()->goals_canceling.empty());
  auto result = client->async_get_result(handle);
  ASSERT_EQ(executor.spin_until_future_complete(result, 2s), rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(result.get().code, rclcpp_action::ResultCode::CANCELED);

  sent = client->async_send_goal(request);
  ASSERT_EQ(executor.spin_until_future_complete(sent, 2s), rclcpp::FutureReturnCode::SUCCESS);
  handle = sent.get();
  ASSERT_TRUE(handle);
  result = client->async_get_result(handle);
  ASSERT_EQ(executor.spin_until_future_complete(result, 2s), rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_EQ(result.get().code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(SplitFacingStpikTest, ScoresDistanceAndAlignedRollBands)
{
  const auto cost = [&](const TaskBase & task) {
      return StpikTaskAccess::posture_safety_costs(task, state, 100.0);
    };
  const auto check_distance = [&](double position) {
      state.joint_positions(0) = position;
      backend->update(state);
      max_distance->update(state, *backend);
      return cost(*max_distance).facing_distance;
    };
  EXPECT_DOUBLE_EQ(check_distance(0.0), 0.0);
  const double proximity = check_distance(-0.033);
  EXPECT_GT(proximity, 0.0);
  EXPECT_LT(proximity, 1.0);
  EXPECT_GT(check_distance(-0.041), 100.0);
  ASSERT_EQ(StpikTaskAccess::preventive_margins(*max_distance, state).size(), 1u);

  namespace facing = sura_manipulation_actions::facing;
  auto request = split_goal();
  facing::PureAxis left, right;
  facing::Path path;
  std::string reason;
  ASSERT_TRUE(facing::fromMessage(request.facing_path, left, right, path, reason)) << reason;
  auto reference = facing::referenceMessage(left, right, path, 0.0, 0.0);
  ASSERT_TRUE(roll->set_facing_reference(reference, reason)) << reason;
  roll->update(state, *backend);
  EXPECT_TRUE(roll->aligned());
  EXPECT_NEAR(cost(*roll).facing_roll, 0.0, 1e-12);
  reference.roll_angle -= 0.35;
  ASSERT_TRUE(roll->set_facing_reference(reference, reason)) << reason;
  roll->update(state, *backend);
  EXPECT_GT(cost(*roll).facing_roll, 0.0);
  EXPECT_LT(cost(*roll).facing_roll, 1.0);
  reference.roll_angle -= 0.1;
  ASSERT_TRUE(roll->set_facing_reference(reference, reason)) << reason;
  roll->update(state, *backend);
  EXPECT_GT(cost(*roll).facing_roll, 100.0);
  reference.left_pointing_axis.x = 0.0;
  reference.left_pointing_axis.y = 1.0;
  ASSERT_TRUE(roll->set_facing_reference(reference, reason)) << reason;
  roll->update(state, *backend);
  EXPECT_FALSE(roll->aligned());
  EXPECT_DOUBLE_EQ(cost(*roll).facing_roll, 0.0);
  EXPECT_TRUE(StpikTaskAccess::preventive_margins(*roll, state).empty());
}

TEST_F(SplitFacingStpikTest, PostureSearchReducesGuardCostWithinMeasuredGeometryBands)
{
  namespace facing = sura_manipulation_actions::facing;
  add_joint_limits();
  // Start inside the guard's preventive band so robot_nominal can move inward
  // before the guard takes over the distance row.
  state.joint_positions << -0.033, 0.0;
  state.base_position << 0.2, 0.1, -0.1;
  backend->update(state);
  auto split = split_goal();
  auto & first = split.facing_path.points.front();
  first.distance = 0.163;
  // End below the guard's release distance without outrunning its settling.
  split.facing_path.points.back().distance = 0.156;
  split.facing_guard_tasks = {max_distance->id()};
  split.facing_motion_limits = {0.002, 0.2, 0.02, 0.2};
  split.transition_joint_tolerance = 0.001;
  split.path_tolerance = {0.01, 0.01, 0.01, 0.01, 0.15, 0.025};
  split.goal_time_tolerance = 4;
  auto & phase = split.facing_timing.emplace_back();
  phase.end_progress = 1.0;
  phase.duration = 3.6;
  phase.acceleration_time = 0.1;
  const auto request = posture_goal(split);
  options.dt = 0.025;
  PostureOptions posture;
  posture.budget = 8;
  posture.facing_distance_band = 0.01;
  posture.facing_margin_weight = 0.0;
  pointing->set_enabled(false);
  max_distance->set_enabled(false);
  const auto search = optimize_posture(snapshot(), request, options, posture,
    [] {return false;}, [](unsigned) {});
  ASSERT_TRUE(search.summary.baseline_feasible);
  EXPECT_LT(search.summary.cost, search.summary.baseline_cost);
  EXPECT_TRUE(search.move);
  EXPECT_TRUE(search.target.base_position.isApprox(state.base_position));
  EXPECT_TRUE(search.target.base_rpy.isApprox(state.base_rpy));
  EXPECT_FALSE(pointing->enabled());
  EXPECT_FALSE(max_distance->enabled());
  backend->update(search.target);
  const auto left = pointing->side_state(*backend, FacingTaskCommon::Side::Left);
  const auto right = pointing->side_state(*backend, FacingTaskCommon::Side::Right);
  facing::PureAxis left_goal, right_goal;
  facing::Path path;
  std::string error;
  ASSERT_TRUE(facing::fromMessage(request.facing_path, left_goal, right_goal, path, error)) << error;
  const auto rows = facing::evaluate(left.pose, right.pose, {}, {}, left_goal, right_goal,
    path.sample(0.0), pointing->min_distance());
  ASSERT_TRUE(rows.valid);
  for (int i = 0; i < 4; ++i) {
    EXPECT_LE(std::abs(rows.error(i)), request.path_tolerance[i] + options.numerical_tolerance);
  }
  EXPECT_LE(std::abs(rows.error(5)), posture.facing_distance_band + options.numerical_tolerance);
}

TEST_F(SplitFacingStpikTest, SimulatesTheJointTransitionAndThenTheGeometricFacingPath)
{
  auto request = split_goal();
  request.nominal_progress.clear();
  request.facing_guard_tasks = {max_distance->id()};
  request.nominal_joints.points.resize(1);
  request.nominal_joints.points.front().positions = {-0.01, 0.0};
  request.nominal_base.points.resize(1);
  request.transition_joint_tolerance = 0.001;
  auto & geometric = request.facing_timing.emplace_back();
  geometric.end_progress = 1.0;
  geometric.duration = 2.0;
  geometric.acceleration_time = 1.0;
  auto simulation = snapshot();
  const auto guard = simulation.tasks.at(1);
  const auto simulated_pointing = simulation.tasks.at(2);
  const auto simulated_roll = simulation.tasks.at(3);
  const auto simulated_distance = simulation.tasks.at(4);
  bool saw_transition = false, saw_tracking = false;
  const auto result = StpikCheck::run(std::move(simulation), request, options, {}, {},
    [&](const WholeBodyState & measured, double) {
      EXPECT_TRUE(guard->enabled());
      EXPECT_EQ(simulated_pointing->enabled(), simulated_roll->enabled());
      EXPECT_EQ(simulated_pointing->enabled(), simulated_distance->enabled());
      if (!simulated_pointing->enabled()) {
        EXPECT_FALSE(saw_tracking);
        saw_transition = true;
      } else if (!saw_tracking) {
        saw_tracking = true;
        EXPECT_NEAR(measured.joint_positions(0), -0.01, request.transition_joint_tolerance);
      }
    });
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << ": " << result.message;
  EXPECT_TRUE(saw_transition);
  EXPECT_TRUE(saw_tracking);
  EXPECT_NEAR(result.joint_positions.front(), -0.03, 0.002);
  EXPECT_NEAR(result.base_pose.position.x, 0.0, 1e-9);
  EXPECT_EQ(result.left_path.header.frame_id, "world");
  ASSERT_GT(result.left_path.poses.size(), 2U);
  ASSERT_EQ(result.left_path.poses.size(), result.right_path.poses.size());
  EXPECT_NEAR(result.right_path.poses.front().pose.position.x -
    result.left_path.poses.front().pose.position.x, 0.13, 1e-9);
  EXPECT_NEAR(result.right_path.poses.back().pose.position.x -
    result.left_path.poses.back().pose.position.x, 0.16, 0.002);

  request.transition_timeout = 0.1;
  EXPECT_EQ(run(request).code, "TRANSITION_TIMEOUT");
}

TEST_F(SplitFacingStpikTest, PostureCheckUsesTheSameTransitionAndFreeBaseAsFinalCheck)
{
  auto base = std::make_shared<FramePoseTask>();
  base->configure("base_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "base")},
    {"priority", rclcpp::Parameter("priority", 30.0)},
    {"activation", rclcpp::Parameter("activation", std::vector<int64_t>{0, 0, 0, 1, 0, 0})}},
    TaskContext{model, backend});
  Eigen::Isometry3d base_target = Eigen::Isometry3d::Identity();
  base_target.linear() = Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitX()).toRotationMatrix();
  base->capture_measured_target(base_target);
  tasks.push_back(base);

  auto final_check = split_goal();
  final_check.simulate_tasks_enabled = true;
  final_check.nominal_progress.clear();
  final_check.nominal_joints.points.resize(1);
  final_check.nominal_joints.points.front().positions = {-0.01, 0.0};
  final_check.nominal_base.points.resize(1);
  final_check.facing_guard_tasks = {max_distance->id()};
  final_check.transition_joint_tolerance = 0.001;
  final_check.transition_timeout = 4.0;
  final_check.facing_path.tolerance_ramp = 0.4;
  final_check.facing_path.ramp_start_progress = 0.25;
  auto & phase = final_check.facing_timing.emplace_back();
  phase.end_progress = 1.0;
  phase.duration = 2.0;
  phase.acceleration_time = 1.0;

  PosturePlan plan;
  plan.snapshot = snapshot();
  plan.request = posture_goal(final_check);
  auto target = state;
  target.joint_positions(0) = -0.01;
  const auto posture_check = facing_posture_check_goal(plan, target);
  EXPECT_EQ(posture_check.facing_path, final_check.facing_path);
  EXPECT_EQ(posture_check.facing_timing, final_check.facing_timing);
  EXPECT_EQ(posture_check.transition_joint_tolerance, final_check.transition_joint_tolerance);
  EXPECT_EQ(posture_check.transition_timeout, final_check.transition_timeout);
  EXPECT_EQ(posture_check.nominal_base.points, final_check.nominal_base.points);
  EXPECT_TRUE(facing_posture_check_goal(plan, state).nominal_joints.points.empty());

  // The final planner seeds its path at the proposed posture. STPIK replaces
  // that seed after the transition, using the same settled state for both goals.
  final_check.facing_path.points.front().distance = 0.14;
  final_check.facing_timing.front().duration = 2.5;

  bool saw_transition = false, saw_tracking = false, saw_relaxed_band = false;
  StpikCheck::Rollout rollout;
  unsigned tracking_samples = 0;
  rollout.observe_facing = [&](const auto &, const auto & bands) {
      if (tracking_samples++ == 0) {EXPECT_DOUBLE_EQ(bands(0), posture_check.path_tolerance[0]);}
      saw_relaxed_band |= bands(0) > posture_check.path_tolerance[0];
      EXPECT_DOUBLE_EQ(bands(5), posture_check.path_tolerance[5]);
    };
  auto simulation = snapshot();
  const auto simulated_pointing = simulation.tasks.at(2);
  const auto proposal = StpikCheck::run(std::move(simulation), posture_check, options, {}, {},
    [&](const WholeBodyState & measured, double time) {
      if (!simulated_pointing->enabled()) {
        EXPECT_NEAR(measured.base_rpy.x(), 0.0, 1e-12);
        if (!saw_transition) {
          EXPECT_DOUBLE_EQ(time, 0.0);
          EXPECT_DOUBLE_EQ(measured.joint_positions(0), state.joint_positions(0));
          saw_transition = true;
        }
      } else if (measured.base_rpy.x() > 0.01) {
        saw_tracking = true;
      }
    }, {}, {}, &rollout);
  const auto final = run(final_check);
  ASSERT_EQ(proposal.outcome, proposal.SUCCESS) << proposal.message;
  ASSERT_EQ(final.outcome, final.SUCCESS) << final.message;
  EXPECT_TRUE(saw_transition);
  EXPECT_TRUE(saw_tracking);
  EXPECT_TRUE(saw_relaxed_band);
  EXPECT_EQ(proposal.left_path, final.left_path);
  EXPECT_EQ(proposal.right_path, final.right_path);
  EXPECT_EQ(proposal.joint_positions, final.joint_positions);

  add_joint_limits();
  const auto search = optimize_posture(snapshot(), plan.request, options, PostureOptions{},
    [] {return false;}, [](unsigned) {});
  ASSERT_TRUE(search.summary.baseline_feasible);
  EXPECT_GT(search.summary.peak_tilt, 0.01);

  plan.request.transition_timeout = 0.1;
  EXPECT_EQ(run(facing_posture_check_goal(plan, target)).code, "TRANSITION_TIMEOUT");
}

TEST_F(SplitFacingStpikTest, PostureCostRisesNearTheFacingPathBand)
{
  add_joint_limits();
  auto check = split_goal();
  check.facing_path.points.front().distance = 0.136;
  check.facing_path.points.back().distance = 0.136;
  check.goal_tolerance[5] = 0.01;
  check.path_tolerance[5] = 0.01;
  auto & phase = check.facing_timing.emplace_back();
  phase.end_progress = 1.0;
  phase.duration = 0.0;
  const auto baseline_cost = [&](double left_position) {
      state.joint_positions(0) = left_position;
      backend->update(state);
      const auto search = optimize_posture(snapshot(), posture_goal(check), options, PostureOptions{},
        [] {return false;}, [](unsigned) {});
      EXPECT_TRUE(search.summary.baseline_feasible);
      return search.summary.baseline_cost;
    };
  const double roomy = baseline_cost(0.0);
  EXPECT_NEAR(baseline_cost(0.002) - roomy, 0.01, 1e-10);
}

TEST_F(SplitFacingStpikTest, SimulatesTheSplitHierarchyUsingShiftedTrackingAndPhysicalMaximum)
{
  auto request = split_goal();
  const auto result = run(request);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.code << " " << result.message;
  ASSERT_EQ(result.joint_positions.size(), 2u);
  EXPECT_NEAR(result.joint_positions[0], -0.03, 0.002);
  EXPECT_NEAR(result.base_pose.position.x, 0.0, 1e-9);

  for (const auto & task : tasks) {task->set_enabled(false);}
  EXPECT_EQ(run(request).code, "FACING_TASK_UNAVAILABLE");
  request.simulate_tasks_enabled = true;
  const auto proposed = run(request);
  EXPECT_EQ(proposed.outcome, proposed.SUCCESS) << proposed.code << " " << proposed.message;
  for (const auto & task : tasks) {EXPECT_FALSE(task->enabled());}
}

TEST_F(SplitFacingStpikTest, FreezesOffsetFreshnessAtRequestTimeDespiteDelayedCapture)
{
  using namespace std::chrono_literals;
  using Side = FacingTaskCommon::Side;
  const auto start = ControlledOffset::Clock::now();
  auto now = start;
  auto & left = pointing->offset(Side::Left);
  auto & right = pointing->offset(Side::Right);
  const auto right_offset = right.active();
  ASSERT_TRUE(right_offset);
  left.configure("left", true, true, 0.5, [&now]() {return now;});
  right.configure("right", true, true, 0.5, [&now]() {return now;});
  ASSERT_TRUE(left.set(Eigen::Isometry3d::Identity()));
  now += 200ms;
  ASSERT_TRUE(right.set(*right_offset));
  const auto request_time = start + 300ms;
  now = start + 1s;
  ASSERT_FALSE(left.ready());
  ASSERT_FALSE(right.ready());

  const auto check = [&](ControlledOffset::Clock::time_point received) {
    const auto captured = StpikTaskAccess::capture(state, model, backend, solver, tasks, {}, received);
    // Posture rollouts clone the already frozen tasks.
    auto rollout = StpikTaskAccess::capture(
      captured.initial_state, captured.model, captured.backend, captured.solver, captured.tasks);
    return StpikCheck::run(std::move(rollout), split_goal(), options);
  };
  const auto checked = check(request_time);
  EXPECT_EQ(checked.outcome, checked.SUCCESS) << checked.code << " " << checked.message;

  const auto stale = check(start + 600ms);
  EXPECT_EQ(stale.code, "FACING_TASK_INACTIVE");
  EXPECT_EQ(stale.task_id, pointing->id());
  EXPECT_DOUBLE_EQ(stale.time_from_start, 0.0);
  EXPECT_NE(stale.message.find("left: offset stale"), std::string::npos) << stale.message;
}

TEST_F(SplitFacingStpikTest, SimulatesGeometricTimingWithRobotNominalDisabled)
{
  auto request = split_goal();
  request.nominal_joints = trajectory_msgs::msg::JointTrajectory();
  request.nominal_base = trajectory_msgs::msg::MultiDOFJointTrajectory();
  request.nominal_progress.clear();
  request.nominal_activation.clear();
  auto & phase = request.facing_timing.emplace_back();
  phase.end_progress = 1.0;
  phase.duration = 2.0;
  phase.acceleration_time = 0.5;
  nominal->set_enabled(false);
  max_distance->set_enabled(false);
  request.simulate_tasks_enabled = true;
  // The maximum-distance guard is detected by its plugin and mode. The roll
  // task here exercises an explicitly named guard.
  request.facing_guard_tasks = {roll->id()};
  roll->update(state, *backend);  // Resolve its pending offset capture before taking the snapshot.
  auto simulation = snapshot();
  const auto simulated_guard = simulation.tasks.at(1);
  const auto simulated_roll = simulation.tasks.at(3);
  const auto guard_target = simulated_guard->current_target();
  const auto roll_target = simulated_roll->current_target();
  const auto checked = StpikCheck::run(std::move(simulation), request, options);
  ASSERT_EQ(checked.outcome, checked.SUCCESS) << checked.code << " " << checked.message;
  EXPECT_TRUE(simulated_guard->enabled());
  EXPECT_EQ(simulated_guard->current_target(), guard_target);
  EXPECT_EQ(simulated_roll->current_target(), roll_target);
  EXPECT_FALSE(max_distance->enabled());
  EXPECT_GE(checked.time_from_start, phase.duration);
  ASSERT_EQ(checked.joint_positions.size(), 2U);
  EXPECT_NEAR(checked.joint_positions[0], -0.03, 0.002);
  EXPECT_FALSE(nominal->has_live_reference());

  sura_manipulation_actions::srv::CheckFacingExecution::Request ready;
  ready.facing_task = pointing->id();
  ready.left_frame = "left";
  ready.right_frame = "right";
  ready.use_right_offset = true;
  ready.min_distance = 0.02;
  std::string message;
  EXPECT_TRUE(StpikCheckIO::facing_ready(tasks, ready, message)) << message;

  state.joint_positions(0) = -0.06;
  const auto limited = run(request);
  EXPECT_EQ(limited.code, "FACING_DISTANCE_LIMIT");
  EXPECT_EQ(limited.task_id, max_distance->id());
}

TEST_F(SplitFacingStpikTest, AllowsRollOutsideTheBandUntilTheWindowCloses)
{
  auto request = split_goal();
  request.task_id = roll->id();
  for (auto & sample : request.facing_path.points) {sample.roll_angle -= 0.2;}
  const auto inside = run(request);
  EXPECT_EQ(inside.outcome, inside.SUCCESS) << inside.code << " " << inside.message;

  for (auto & sample : request.facing_path.points) {sample.roll_angle -= 0.35;}
  request.roll_window_time = 0.5;
  // Check the band itself; the default margin above it would accept this roll.
  request.roll_band_margin = 0.0;
  const auto outside = run(request);
  EXPECT_EQ(outside.code, "PATH_TRACKING") << outside.message;
  EXPECT_EQ(outside.constraint, "roll window");
  EXPECT_NE(outside.message.find("row 4"), std::string::npos);
  EXPECT_GT(outside.time_from_start, 0.0);
  EXPECT_LE(outside.time_from_start, request.roll_window_time);

  for (auto & sample : request.facing_path.points) {
    sample.right_pointing_axis.x = -std::cos(0.5);
    sample.right_pointing_axis.z = std::sin(0.5);
  }
  request.path_tolerance[2] = request.path_tolerance[3] = 0.6;
  request.goal_tolerance[2] = request.goal_tolerance[3] = 0.6;
  const auto gated = run(request);
  EXPECT_EQ(gated.code, "GOAL_TOLERANCE") << gated.message;
  EXPECT_NE(gated.message.find("row 4"), std::string::npos);
  EXPECT_DOUBLE_EQ(gated.time_from_start, 2.0 + request.goal_time_tolerance);
}

TEST_F(SplitFacingStpikTest, EnforcesThePhysicalMaximumAndRequiresPriorityBelowEqualityTasks)
{
  auto request = split_goal();
  state.joint_positions(0) = -0.06;
  const auto limited = run(request);
  EXPECT_EQ(limited.code, "FACING_DISTANCE_LIMIT") << limited.message;
  EXPECT_EQ(limited.task_id, max_distance->id());

  sura_manipulation_actions::srv::CheckFacingExecution::Request ready;
  ready.nominal_task = nominal->id();
  ready.left_frame = "left";
  ready.right_frame = "right";
  ready.min_distance = 0.02;
  std::string message;
  for (const auto & id : request.facing_tasks) {
    ready.facing_task = id;
    ready.use_right_offset = id != max_distance->id();
    EXPECT_TRUE(StpikCheckIO::facing_ready(tasks, ready, message)) << message;
  }
  nominal->set_priority(2.0);
  EXPECT_TRUE(StpikCheckIO::facing_ready(tasks, ready, message)) << message;
  ready.facing_task = distance->id();
  ready.use_right_offset = true;
  EXPECT_FALSE(StpikCheckIO::facing_ready(tasks, ready, message));
  EXPECT_EQ(run(request).code, "NOMINAL_TASK_UNAVAILABLE");
}

TEST_F(FacingStpikTest, ValidatesTheDistanceBetweenTheControlledPoints)
{
  using Side = EndEffectorsFacingTask::Side;
  auto raw = facing_goal();
  raw.distance_settle_time = 0.0;
  auto shifted = raw;
  for (auto & sample : shifted.facing_path.points) {sample.distance -= 0.02;}
  Eigen::Isometry3d tip = Eigen::Isometry3d::Identity();
  tip.translation().x() = 0.02;
  std::string reason;
  ASSERT_TRUE(facing->offset(Side::Left).set_timeout(0.0));
  ASSERT_TRUE(facing->offset(Side::Left).set(tip));
  ASSERT_TRUE(facing->offset(Side::Left).set_use(true, reason));
  const auto unshifted = run(raw);
  ASSERT_EQ(unshifted.code, "PATH_TRACKING") << unshifted.message;
  EXPECT_EQ(unshifted.constraint, "distance settle");
  EXPECT_DOUBLE_EQ(unshifted.time_from_start, 0.0);

  raw.distance_settle_time = 2.5;
  const auto recovered = run(raw);
  EXPECT_EQ(recovered.outcome, recovered.SUCCESS) << recovered.code << " " << recovered.message;
  const auto result = run(shifted);
  EXPECT_EQ(result.outcome, result.SUCCESS) << result.code << " " << result.message;
}

TEST_F(FacingStpikTest, CanEnableFacingAndNominalInTheSimulation)
{
  facing->set_enabled(false);
  nominal->set_enabled(false);
  auto request = facing_goal();
  EXPECT_EQ(run(request).code, "FACING_TASK_UNAVAILABLE");
  request.simulate_tasks_enabled = true;
  const auto result = run(request);
  EXPECT_EQ(result.outcome, result.SUCCESS) << result.code << " " << result.message;
  EXPECT_FALSE(facing->enabled());
  EXPECT_FALSE(nominal->enabled());
}

TEST_F(FacingStpikTest, KeepsTheCapturedOffsetAfterItsLiveTimeout)
{
  using Side = EndEffectorsFacingTask::Side;
  auto elapsed = std::make_shared<double>(0.0);
  const auto start = ControlledOffset::Clock::now();
  auto & offset = facing->offset(Side::Left);
  offset.configure("left", true, true, 0.5, [start, elapsed]() {
    return start + std::chrono::duration_cast<ControlledOffset::Clock::duration>(
      std::chrono::duration<double>(*elapsed));
  });
  Eigen::Isometry3d tip = Eigen::Isometry3d::Identity();
  tip.translation().x() = 0.02;
  ASSERT_TRUE(offset.set(tip));
  auto request = facing_goal(120);
  for (auto & sample : request.facing_path.points) {sample.distance -= 0.02;}
  options.dt = 0.1;
  const auto result = StpikCheck::run(snapshot(), request, options, {},
    [elapsed](double time, double) {*elapsed = time;});
  EXPECT_EQ(result.outcome, result.SUCCESS) << result.code << " " << result.message;
  EXPECT_GE(result.time_from_start, 120.0);
  EXPECT_FALSE(offset.ready());
}

TEST_F(FacingStpikTest, SnapshotChecksEachUsedOffsetAgainstTranslationRotationAndAge)
{
  using Side = EndEffectorsFacingTask::Side;
  std::string reason;
  options.snapshot_position_tolerance = 0.005;
  options.snapshot_orientation_tolerance = 0.01;
  ASSERT_TRUE(facing->set_offset_option("offset_timeout", rclcpp::Parameter("offset_timeout", 0.0), reason));
  for (Side side : {Side::Left, Side::Right}) {
    auto & offset = facing->offset(side);
    Eigen::Isometry3d point = Eigen::Isometry3d::Identity();
    ASSERT_TRUE(offset.set(point));
    ASSERT_TRUE(offset.set_use(true, reason));
    const auto saved = snapshot();
    const auto compatible = [&]() {
        return StpikTaskAccess::compatible(saved, state, *model, backend.get(), solver, tasks, options, reason);
      };
    ASSERT_TRUE(compatible()) << reason;
    point.translation().x() = 0.004;
    ASSERT_TRUE(offset.set(point));
    EXPECT_TRUE(compatible()) << reason;
    point.translation().x() = 0.006;
    ASSERT_TRUE(offset.set(point));
    EXPECT_FALSE(compatible());
    point.translation().setZero();
    point.linear() = Eigen::AngleAxisd(0.011, Eigen::Vector3d::UnitX()).toRotationMatrix();
    ASSERT_TRUE(offset.set(point));
    EXPECT_FALSE(compatible());
    ASSERT_TRUE(offset.set(Eigen::Isometry3d::Identity()));
    ASSERT_TRUE(offset.set_timeout(1e-12));
    EXPECT_FALSE(compatible());
    ASSERT_TRUE(offset.set_timeout(0.0));
    ASSERT_TRUE(offset.set_use(false, reason));
    EXPECT_FALSE(compatible());
  }
}

TEST_F(FacingStpikTest, RejectsUnreachableOrIncompleteHierarchies)
{
  auto request = facing_goal();
  request.facing_path.points.back().roll_angle = std::acos(-1.0) - 0.5;
  auto result = run(request);
  EXPECT_EQ(result.outcome, StpikAction::Result::FAIL);
  // The roll rows are unactuated here, so the report may name the singularity.
  EXPECT_NE(result.code.find("TRACKING"), std::string::npos) << result.message;
  request = facing_goal();
  request.nominal_progress = {0.0};
  EXPECT_EQ(run(request).code, "INVALID_TRAJECTORY");
  nominal->set_enabled(false);
  EXPECT_EQ(run(facing_goal()).code, "NOMINAL_TASK_UNAVAILABLE");
}

TEST_F(FacingStpikTest, ReadinessChecksEnabledTasksFramesAndPriorities)
{
  sura_manipulation_actions::srv::CheckFacingExecution::Request request;
  request.facing_task = "facing"; request.nominal_task = "robot_nominal";
  request.left_frame = "left"; request.right_frame = "right";
  request.min_distance = 0.02;
  request.disabled_tasks = {"left_pose"};
  std::string message;
  EXPECT_TRUE(StpikCheckIO::facing_ready(tasks, request, message)) << message;
  auto with_pose = tasks;
  with_pose.push_back(pose);
  EXPECT_FALSE(StpikCheckIO::facing_ready(with_pose, request, message));
  EXPECT_NE(message.find("left_pose"), std::string::npos);
  nominal->set_priority(1);
  EXPECT_FALSE(StpikCheckIO::facing_ready(tasks, request, message));
  nominal->set_priority(2);
  request.left_frame = "left_end";
  EXPECT_FALSE(StpikCheckIO::facing_ready(tasks, request, message));
}

TEST_F(FacingStpikTest, ReadinessChecksBothOffsetFlags)
{
  using Side = EndEffectorsFacingTask::Side;
  sura_manipulation_actions::srv::CheckFacingExecution::Request request;
  request.facing_task = "facing"; request.nominal_task = "robot_nominal";
  request.left_frame = "left"; request.right_frame = "right";
  request.min_distance = 0.02;
  std::string message;
  ASSERT_TRUE(facing->offset(Side::Left).set(Eigen::Isometry3d::Identity()));
  ASSERT_TRUE(facing->offset(Side::Left).set_use(true, message)) << message;
  EXPECT_FALSE(StpikCheckIO::facing_ready(tasks, request, message));
  EXPECT_NE(message.find("use_left_offset"), std::string::npos);
  request.use_left_offset = true;
  request.use_right_offset = true;
  EXPECT_FALSE(StpikCheckIO::facing_ready(tasks, request, message));
  EXPECT_NE(message.find("use_right_offset"), std::string::npos);
  ASSERT_TRUE(facing->offset(Side::Right).set(Eigen::Isometry3d::Identity()));
  ASSERT_TRUE(facing->offset(Side::Right).set_use(true, message)) << message;
  EXPECT_TRUE(StpikCheckIO::facing_ready(tasks, request, message)) << message;
}

TEST_F(StpikTest, LocalFrozenNominalIsRetained)
{
  auto request = local_goal(false);
  auto [nominal,local] = compare(request);
  ASSERT_EQ(local.outcome,local.SUCCESS) << local.message;
  ASSERT_EQ(nominal.outcome,nominal.SUCCESS) << nominal.message;
  EXPECT_EQ(local.candidates,1u);
  EXPECT_TRUE(local.explored_paths.empty());
  EXPECT_EQ(local.segment,nominal.segment);
  for (const auto & point : local.trace) {EXPECT_DOUBLE_EQ(point.progress,0.4);}
}

TEST_F(StpikTest, LocalFrozenRecoveryWithIdenticalPerturbation)
{
  state.joint_positions(1) = 0.06;
  auto request = local_goal(false);
  request.prediction.weights = {1,1,8,0,0,0.001};
  auto [nominal,local] = compare(request);
  ASSERT_EQ(local.outcome,local.SUCCESS) << local.message;
  ASSERT_EQ(nominal.outcome,nominal.SUCCESS) << nominal.message;
  ASSERT_FALSE(nominal.trace.empty());
  EXPECT_NEAR(nominal.configuration_error,nominal.trace.front().configuration_error,1e-6);
  EXPECT_LT(local.configuration_error,nominal.configuration_error);
  EXPECT_LT(local.segment_cost,local.continuation_cost);
  EXPECT_GT(local.candidates,1u);
  ASSERT_EQ(local.explored_paths.size(), local.candidates);
  for (const auto & candidate : local.explored_paths) {
    if (!candidate.poses.empty()) {
      EXPECT_EQ(candidate.poses.front(), local.trace.front().tip_pose);
    }
  }
  for (const auto & point : local.trace) {EXPECT_DOUBLE_EQ(point.progress,0.4);}
  EXPECT_DOUBLE_EQ(state.joint_positions(1),0.06);
}

TEST_F(StpikTest, LocalFrozenReconnectsAndMaintainsTolerance)
{
  state.joint_positions(1) = 0.06;
  auto request = local_goal(false);
  request.prediction.weights = {1,1,8,0,0,0.001};
  const auto disturbed = state;
  for (bool explore : {false,true}) {
    state = disturbed;
    request.prediction.explore = explore;
    size_t consecutive = 0;
    for (int i = 0; i < 14; ++i) {
      auto result = predict_local_segment(snapshot(),request,options);
      ASSERT_EQ(result.outcome,result.SUCCESS) << result.message;
      ASSERT_EQ(result.joint_positions.size(),2u);
      state.joint_positions = Eigen::Map<const Eigen::Vector2d>(result.joint_positions.data());
      const auto & base = result.base_pose;
      state.base_position << base.position.x,base.position.y,base.position.z;
      const auto & q = base.orientation;
      state.base_rpy = Eigen::Quaterniond(q.w,q.x,q.y,q.z).toRotationMatrix().eulerAngles(2,1,0).reverse();
      consecutive = result.configuration_error <= request.prediction.recovery_threshold ? consecutive+1 : 0;
    }
    if (explore) {EXPECT_GE(consecutive,2u);} else {EXPECT_EQ(consecutive,0u);}
  }
}

TEST_F(StpikTest, LocalMovingPathChecksBothArms)
{
  auto request = local_goal(true);
  auto [nominal,local] = compare(request);
  ASSERT_EQ(local.outcome,local.SUCCESS) << local.message;
  EXPECT_EQ(nominal.outcome,nominal.SUCCESS);
  EXPECT_GT(local.segment.progress.back(),local.segment.progress.front());
  ASSERT_GT(local.trace.size(), 1u);
  const auto & start = request.trajectory.start_pose.position;
  const auto & first = local.trace.front().tip_pose.position;
  EXPECT_NEAR(first.x, start.x, 1e-9);
  EXPECT_NEAR(first.y, start.y, 1e-9);
  EXPECT_NEAR(first.z, start.z, 1e-9);
  EXPECT_GT(local.trace.back().tip_pose.position.z, first.z);
  EXPECT_EQ(local.segment.joints.joint_names,model->all_joint_names());
}

TEST_F(StpikTest, LocalHoldAppliesOnlyInRecoveryAndCoversEveryStrategy)
{
  auto request = local_goal(true);
  auto & prediction = request.prediction;
  prediction.progress_policy = "hold";
  const auto start = snapshot();
  const auto healthy = predict_local_segment(start, request, options);
  ASSERT_EQ(healthy.outcome, healthy.SUCCESS) << healthy.message;
  EXPECT_GT(healthy.segment.progress.back(), healthy.segment.progress.front());

  prediction.in_recovery = true;
  prediction.recovery_budget = 10.0;
  prediction.strategies = {"nominal", "physical_progress", "axis", "forward_posture",
    "backward_posture", "free_random", "free_combination", "svd", "cost_gradient"};
  const auto held = predict_local_segment(start, request, options);
  ASSERT_EQ(held.outcome, held.SUCCESS) << held.message;
  ASSERT_GT(held.candidates, 1u);
  for (const auto & step : held.trace) {EXPECT_DOUBLE_EQ(step.progress, prediction.start_progress);}
  for (const auto & path : held.explored_paths) {
    EXPECT_DOUBLE_EQ(path.mean_progress_rate_sign, 0.0) << path.strategy;
  }

  prediction.explore = false;
  const auto nominal = predict_local_segment(start, request, options);
  ASSERT_EQ(nominal.outcome, nominal.SUCCESS) << nominal.message;
  EXPECT_EQ(nominal.selected_strategy, "nominal");
  EXPECT_EQ(nominal.candidates, 1u);
  EXPECT_DOUBLE_EQ(nominal.segment.progress.back(), prediction.start_progress);

  // The moving forecast has a positive outgoing tangent. The supervised
  // recovery prefix still starts and remains at the held progress.
  prediction.explore = true;
  prediction.global_continuation = healthy.segment;
  prediction.streamed_prefix = healthy.segment;
  prediction.streamed_stamp = rclcpp::Time(start.initial_state.ros_time_ns);
  const auto supervised = predict_local_segment(start, request, options);
  ASSERT_EQ(supervised.outcome, supervised.SUCCESS) << supervised.message;
  for (const auto & step : supervised.trace) {
    EXPECT_DOUBLE_EQ(step.progress, prediction.start_progress);
  }
  for (const auto & point : supervised.segment.joints.points) {
    const auto phase = sura_manipulation_actions::segmentPhase(
      supervised.segment, sura_manipulation_actions::baseTrajectorySeconds(point.time_from_start));
    EXPECT_DOUBLE_EQ(phase.s, prediction.start_progress);
    EXPECT_DOUBLE_EQ(phase.rate, 0.0);
  }
}

TEST_F(StpikTest, LocalMonotoneRemovesRetreatFromRecoverySearch)
{
  auto request = local_goal(true);
  request.trajectory.start_pose.position.z -= 0.05 * (0.4 / 0.6);
  auto & prediction = request.prediction;
  prediction.start_progress = prediction.maximum_progress = 0.4;
  prediction.in_recovery = true;
  prediction.recovery_budget = 10.0;
  prediction.strategies = {"nominal", "physical_progress"};
  const auto start = snapshot();
  const auto full = predict_local_segment(start, request, options);
  ASSERT_FALSE(full.explored_paths.empty());
  EXPECT_TRUE(std::any_of(full.explored_paths.begin(), full.explored_paths.end(),
    [](const auto & path) {return path.mean_progress_rate_sign < 0.0;}));
  prediction.progress_policy = "monotone";
  const auto monotone = predict_local_segment(start, request, options);
  ASSERT_FALSE(monotone.explored_paths.empty());
  for (const auto & path : monotone.explored_paths) {
    EXPECT_GE(path.mean_progress_rate_sign, 0.0) << path.strategy;
  }
  EXPECT_LT(monotone.candidates, full.candidates);
}

TEST_F(StpikTest, LocalNominalPredictorChecksHeldSlowedAndCruisingReferencesWithoutSearch)
{
  namespace sm = sura_manipulation_actions;
  auto request = local_goal(true);
  auto & prediction = request.prediction;
  prediction.explore = false;
  const auto start = snapshot();
  const double cruising_rate = 0.5;
  for (const double scale : {0.0, 0.5, 1.0}) {
    SCOPED_TRACE(scale);
    auto & continuation = prediction.global_continuation;
    const double end = scale * cruising_rate * prediction.horizon;
    continuation.progress = {0.0, end};
    std::vector<sm::BaseCoordinates> base(2, sm::BaseCoordinates::Zero());
    base.back()(2) = 0.05 * end;
    std::string error;
    ASSERT_TRUE(sm::buildWholeBodyNominal({0.0, prediction.horizon}, base,
      {Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()}, model->all_joint_names(), "world",
      continuation.joints, continuation.base, error)) << error;
    const auto report = predict_local_segment(start, request, options);
    ASSERT_EQ(report.outcome, report.SUCCESS) << report.message;
    EXPECT_EQ(report.selected_strategy, "nominal");
    EXPECT_EQ(report.candidates, 1u);
    EXPECT_EQ(report.segment.progress, continuation.progress);
    EXPECT_DOUBLE_EQ(report.trace.back().progress, end);
    EXPECT_TRUE(std::isfinite(report.decision_diagnostics.e_g_norm));
    EXPECT_TRUE(std::isfinite(report.decision_diagnostics.e_h_norm));
  }
}

TEST_F(StpikTest, RecoveryVisualizationExtendsPastAcceptedSegment)
{
  auto request = local_goal(false);
  request.prediction.explore = false;
  request.prediction.in_recovery = true;
  state.base_position.z() = 0.015;
  options.snapshot_position_tolerance = 0.05;
  options.rejoin_position_tolerance = 0.004;
  const auto result = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.message;
  ASSERT_FALSE(result.trace.empty());
  ASSERT_EQ(result.explored_paths.size(), 1u);
  const auto & explored = result.explored_paths.front();
  ASSERT_TRUE(explored.rejoined);
  ASSERT_GT(explored.poses.size(), result.trace.size());
  EXPECT_EQ(explored.poses.front(), result.trace.front().tip_pose);
  EXPECT_DOUBLE_EQ(result.trace.back().elapsed, request.prediction.horizon);
  const double target_z = request.trajectory.start_pose.position.z;
  EXPECT_GT(std::abs(result.trace.back().tip_pose.position.z - target_z),
    options.rejoin_position_tolerance);
  EXPECT_NEAR(explored.poses.back().position.z, target_z, options.rejoin_position_tolerance);
}

TEST_F(StpikTest, LocalActivatedRestrictionAndNoLocalSolution)
{
  collision(0.01);
  auto request = local_goal(false);
  request.prediction.in_recovery = true;
  state.joint_positions(0) = 0.02;
  auto [baseline,limited] = compare(request);
  ASSERT_EQ(limited.outcome,limited.SUCCESS) << limited.message;
  EXPECT_GT(limited.candidates, 1u);
  EXPECT_GE(limited.minimum_clearance, 0.02 - options.numerical_tolerance);
  ASSERT_FALSE(limited.trace.empty());
  EXPECT_NEAR(limited.trace.front().clearance, 0.05, 1e-6);
  EXPECT_NE(std::find(limited.active_constraints.begin(),limited.active_constraints.end(),"collision"),
    limited.active_constraints.end());
  state.joint_positions(0) = 0.06;
  auto [nominal,local] = compare(request);
  EXPECT_EQ(nominal.code,"NO_LOCAL_CONTINUATION");
  EXPECT_EQ(local.code,"NO_LOCAL_CONTINUATION") << local.message;
  EXPECT_NE(local.message.find("COLLISION_CLEARANCE"), std::string::npos);
  EXPECT_TRUE(local.segment.progress.empty());
}

TEST_F(StpikTest, LocalRecoveryRejectsTheControllerModelJointPositionBound)
{
  auto request = local_goal(false);
  request.prediction.in_recovery = true;
  state.joint_positions(1) = 2.01;
  const auto result = predict_local_segment(snapshot(), request, options);
  EXPECT_EQ(result.code, "NO_LOCAL_CONTINUATION");
  EXPECT_NE(result.message.find("Controller joint position bound exceeded: r"), std::string::npos);
  EXPECT_TRUE(result.segment.progress.empty());
}

TEST_F(StpikTest, LocalForwardPostureRecoversWithoutSlowingCartesianProgress)
{
  auto request = local_goal(true);
  auto & prediction = request.prediction;
  prediction.start_progress = prediction.maximum_progress = 0.4;
  prediction.posture_offsets = {0.7};
  request.nominal_joints.points.back().positions[1] = 1.0;
  state.base_position.z() = 0.02;
  state.joint_positions(1) = 1.0;
  configure_local_joint_caps(1.0, 0.1);

  prediction.strategies = {"nominal"};
  const auto captured = snapshot();
  const auto nominal = predict_local_segment(captured, request, options);
  ASSERT_EQ(nominal.code, "NO_LOCAL_CONTINUATION") << nominal.message;
  EXPECT_NE(nominal.message.find("Controller joint velocity bound"), std::string::npos);
  prediction.strategies.push_back("forward_posture");
  const auto result = predict_local_segment(captured, request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.message;
  EXPECT_EQ(result.selected_strategy, "forward_posture");
  EXPECT_NEAR(result.segment.progress.front(), 0.4, 1e-12);
  EXPECT_NEAR(result.segment.progress.back(), 0.5, 1e-12);
  EXPECT_EQ(result.strategy_successes, (std::vector<uint32_t>{0, 1}));
  EXPECT_EQ(result.rho_progress, (std::vector<double>{0.4, 1.0, 0.0}));
  ASSERT_EQ(result.rho.size(), 3u);
  EXPECT_NEAR(result.rho[1], 0.0, 1e-12);
  EXPECT_EQ(result.prefix_rank + result.null_space_dimension, model->total_dofs());
  EXPECT_EQ(result.blocking_task, "left_pose");
  EXPECT_EQ(result.blocking_reason, "largest_normalized_prefix_error");
  EXPECT_NEAR(result.decision_diagnostics.progress_predictor, -60.0, 1e-8);
}

TEST_F(StpikTest, LocalCostGradientTracksSuccessByName)
{
  state.joint_positions(1) = 0.06;
  auto request = local_goal(false);
  auto & prediction = request.prediction;
  prediction.strategies = {"nominal", "cost_gradient"};
  prediction.strategy_names = {"cost_gradient", "nominal"};
  prediction.strategy_successes = {2, 4};
  prediction.weights = {1, 0, 8, 0, 0, 0};
  const auto result = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(result.outcome, result.SUCCESS) << result.message;
  EXPECT_EQ(result.selected_strategy, "cost_gradient");
  EXPECT_LT(result.segment_cost, result.continuation_cost);
  EXPECT_EQ(result.strategy_names, prediction.strategies);
  EXPECT_EQ(result.strategy_successes, (std::vector<uint32_t>{4, 3}));
  ASSERT_EQ(result.explored_paths.size(), 3u);
  EXPECT_EQ(result.explored_paths.back().strategy, result.selected_strategy);
  EXPECT_DOUBLE_EQ(result.explored_paths.back().cost, result.segment_cost);
  EXPECT_DOUBLE_EQ(result.explored_paths.back().rho, result.rho.front());
  const auto & diagnostics = result.decision_diagnostics;
  EXPECT_DOUBLE_EQ(diagnostics.d_rec, result.null_space_dimension);
  EXPECT_NEAR(diagnostics.e_g_norm, 0.6, 1e-12);
  EXPECT_NEAR(diagnostics.e_t_norm, diagnostics.e_g_norm, 1e-12);
  EXPECT_NEAR(diagnostics.e_n_norm, 0.0, 1e-12);
  EXPECT_NEAR(diagnostics.rho, 1.0, 1e-12);
  EXPECT_TRUE(std::isfinite(diagnostics.e_h_norm));
  EXPECT_TRUE(std::isfinite(diagnostics.operational_coupling));
  EXPECT_DOUBLE_EQ(diagnostics.progress_predictor, 0.0);
  EXPECT_TRUE(std::isnan(diagnostics.r_g));
  ASSERT_FALSE(result.trace.empty());
  const auto & candidate = result.explored_paths.back();
  EXPECT_DOUBLE_EQ(candidate.mean_progress_rate_sign, 0.0);
  EXPECT_DOUBLE_EQ(candidate.first_diagnostics.e_g_norm, result.trace.front().e_g_norm);
  EXPECT_DOUBLE_EQ(candidate.last_diagnostics.e_g_norm, result.trace.back().e_g_norm);
  EXPECT_TRUE(std::isfinite(candidate.last_diagnostics.sigma_min));
}

TEST_F(StpikTest, LocalAdaptiveSearchReordersOnlyEnabledStrategies)
{
  auto request = local_goal(false);
  auto & prediction = request.prediction;
  prediction.strategies = {"backward_posture", "forward_posture"};
  prediction.posture_offsets = {0.1};
  prediction.strategy_names = {"forward_posture"};
  prediction.strategy_successes = {2};
  const auto captured = snapshot();
  const auto ordered = predict_local_segment(captured, request, options);
  ASSERT_EQ(ordered.outcome, ordered.SUCCESS) << ordered.message;
  ASSERT_EQ(ordered.explored_paths.size(), 4u);
  EXPECT_EQ(ordered.explored_paths.front().strategy, "backward_posture");
  EXPECT_EQ(ordered.explored_paths.back().strategy, "forward_posture");

  prediction.adaptive = true;
  const auto adaptive = predict_local_segment(captured, request, options);
  ASSERT_EQ(adaptive.outcome, adaptive.SUCCESS) << adaptive.message;
  ASSERT_EQ(adaptive.explored_paths.size(), 4u);
  EXPECT_EQ(adaptive.explored_paths.front().strategy, "forward_posture");
  EXPECT_EQ(adaptive.explored_paths.back().strategy, "backward_posture");
  EXPECT_EQ(adaptive.selected_strategy, "forward_posture");
  EXPECT_EQ(adaptive.strategy_successes, (std::vector<uint32_t>{0, 3}));
}

TEST_F(StpikTest, LocalRejoinRequiresConsecutiveFeasibleNominalChecks)
{
  auto request = local_goal(false);
  auto & prediction = request.prediction;
  prediction.strategies = {"nominal", "backward_posture"};
  prediction.posture_offsets = {0.1};
  prediction.incumbent_strategy = "backward_posture";
  prediction.rejoin_periods = 2;
  const auto captured = snapshot();
  const auto first = predict_local_segment(captured, request, options);
  ASSERT_EQ(first.outcome, first.SUCCESS) << first.message;
  EXPECT_EQ(first.rejoin_streak, 1u);
  EXPECT_EQ(first.selected_strategy, "backward_posture");
  prediction.rejoin_streak = first.rejoin_streak;
  const auto second = predict_local_segment(captured, request, options);
  ASSERT_EQ(second.outcome, second.SUCCESS) << second.message;
  EXPECT_EQ(second.rejoin_streak, 2u);
  EXPECT_EQ(second.selected_strategy, "nominal");
  EXPECT_EQ(second.candidates, 1u);
}

TEST_F(StpikTest, LocalCostWeightsAddManipulabilityAndTerminalContinuability)
{
  auto request = local_goal(true);
  request.prediction.explore = false;
  const auto captured = snapshot();
  const auto legacy = predict_local_segment(captured, request, options);
  ASSERT_EQ(legacy.outcome, legacy.SUCCESS) << legacy.message;
  request.prediction.weights.resize(8, 0.0);
  const auto padded = predict_local_segment(captured, request, options);
  ASSERT_EQ(padded.outcome, padded.SUCCESS) << padded.message;
  EXPECT_DOUBLE_EQ(legacy.segment_cost, padded.segment_cost);
  EXPECT_EQ(legacy.segment, padded.segment);
  request.prediction.weights[6] = 2.0;
  request.prediction.weights[7] = 3.0;
  const auto weighted = predict_local_segment(captured, request, options);
  ASSERT_EQ(weighted.outcome, weighted.SUCCESS) << weighted.message;
  EXPECT_EQ(weighted.segment, padded.segment);
  EXPECT_NEAR(weighted.segment_cost - padded.segment_cost, -2.0 * std::log(1e-6) + 3.0, 1e-8);
}

TEST_F(StpikTest, LocalBlockingDiagnosticsSurviveRejectionAtTheCapturedState)
{
  collision(0.01);
  auto request = local_goal(false);
  request.prediction.strategies = {"nominal"};
  state.joint_positions(0) = 0.06;
  const auto result = predict_local_segment(snapshot(), request, options);
  ASSERT_EQ(result.code, "NO_LOCAL_CONTINUATION");
  EXPECT_EQ(result.blocking_task, "collision");
  EXPECT_EQ(result.blocking_reason, "smallest_active_constraint_margin");
  EXPECT_EQ(result.prefix_rank + result.null_space_dimension, model->total_dofs());
  EXPECT_FALSE(result.projected_singular_values.empty());
  EXPECT_EQ(result.rho.size(), 7u);
  EXPECT_TRUE(std::isfinite(result.decision_diagnostics.sigma_min));
  EXPECT_LT(result.decision_diagnostics.r_g, 0.0);
}

TEST_F(StpikTest, LocalBlockingUsesTheSmallestActiveMarginAcrossPriorities)
{
  collision(0.01, "closest");
  collision(0.007, "higher_priority");
  auto request = local_goal(false);
  request.prediction.strategies = {"nominal"};
  state.joint_positions(0) = 0.02;
  const auto result = predict_local_segment(snapshot(), request, options);
  EXPECT_EQ(result.blocking_task, "closest");
  EXPECT_EQ(result.blocking_reason, "smallest_active_constraint_margin");
}

TEST(PostureCostTest, ProximityActivationAndZeroActivationDistance)
{
  EXPECT_DOUBLE_EQ(posture_limit_cost(0.3, 0.1, 0.2, false, 100), 0);
  EXPECT_NEAR(posture_limit_cost(0.15, 0.1, 0.2, false, 100), 0.25, 1e-12);
  EXPECT_DOUBLE_EQ(posture_limit_cost(0.1, 0.1, 0.2, false, 100), 1);
  EXPECT_DOUBLE_EQ(posture_limit_cost(0.1, 0.1, 0.2, true, 100), 100);
  EXPECT_DOUBLE_EQ(posture_limit_cost(0.05, 0.1, 0.2, true, 100), 125);
  EXPECT_DOUBLE_EQ(posture_limit_cost(0.15, 0.1, 0.2, true, 100), 100);
  EXPECT_DOUBLE_EQ(posture_limit_cost(0, 0.1, 0.2, true, 100), 200);
  EXPECT_DOUBLE_EQ(posture_limit_cost(0, 0, 0.2, true, 100), 100);
  EXPECT_DOUBLE_EQ(posture_limit_cost(std::numeric_limits<double>::infinity(), 0.1, 0.2, false, 100), 0);
}

TEST_F(StpikTest, JointPostureCostUsesBothBoundariesAndTheActualHysteresis)
{
  JointLimitsTask limits;
  limits.configure("joint_limits", "JointLimitsTask", {
    {"alpha", rclcpp::Parameter("alpha", 0.1)},
    {"delta", rclcpp::Parameter("delta", 0.2)},
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1,-1})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1,1})}},
    TaskContext{model, backend});
  const auto at = [&](double q) {
      state.joint_positions(1) = q;
      backend->update(state);
      limits.update(state, *backend);
      return StpikTaskAccess::posture_safety_costs(limits, state, 100).joints;
    };
  EXPECT_DOUBLE_EQ(at(0), 0);
  EXPECT_NEAR(at(0.85), 0.25, 1e-12);
  EXPECT_GE(at(0.95), 100);
  EXPECT_DOUBLE_EQ(at(0.85), 100);  // Latched until the release boundary.
  EXPECT_DOUBLE_EQ(at(0.79), 0);
  EXPECT_GE(at(-0.95), 100);
  StpikAction::Result safety;
  EXPECT_TRUE(StpikTaskAccess::safety(limits, state, 1e-6, safety));
  at(-1.01);
  EXPECT_FALSE(StpikTaskAccess::safety(limits, state, 1e-6, safety));
  limits.set_enabled(false);
  EXPECT_DOUBLE_EQ(StpikTaskAccess::posture_safety_costs(limits, state, 100).joints, 0);
}

TEST_F(StpikTest, StabilizePostureCostUsesItsOwnActivationAndReleaseMargins)
{
  StabilizeLimitsTask limits;
  limits.configure("stabilize_limits", "StabilizeLimitsTask", {
    {"alpha", rclcpp::Parameter("alpha", 0.05)},
    {"delta", rclcpp::Parameter("delta", 0.1)},
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-0.5,-0.5})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{0.5,0.5})}},
    TaskContext{model, backend});
  const auto at = [&](double roll, double pitch) {
      state.base_rpy << roll, pitch, 0;
      limits.update(state, *backend);
      return StpikTaskAccess::posture_safety_costs(limits, state, 100).stabilize;
    };
  EXPECT_DOUBLE_EQ(at(0, 0), 0);
  EXPECT_NEAR(at(0.425, 0), 0.25, 1e-12);
  EXPECT_GE(at(0.475, 0), 100);
  EXPECT_DOUBLE_EQ(at(0.425, 0), 100);
  EXPECT_DOUBLE_EQ(at(0.39, 0), 0);
  EXPECT_GE(at(0, -0.475), 100);
  StpikAction::Result safety;
  EXPECT_TRUE(StpikTaskAccess::safety(limits, state, 1e-6, safety));
  at(0, -0.51);
  EXPECT_FALSE(StpikTaskAccess::safety(limits, state, 1e-6, safety));
}

TEST_F(StpikTest, CollisionPostureCostDistinguishesProximityActivationAndUnsafeClearance)
{
  collision(0.01);
  const auto task = tasks.front();
  const auto costs_at = [&](double q) {
      state.joint_positions(0) = q;
      backend->update(state);
      task->update(state, *backend);
      return StpikTaskAccess::posture_safety_costs(*task, state, 100);
    };
  const auto at = [&](double q) {return costs_at(q).self_collision;};
  EXPECT_DOUBLE_EQ(costs_at(-0.02).collision_margin, 0.0);
  const double near_release = costs_at(-0.005).collision_margin;
  EXPECT_GT(near_release, 0.0);
  EXPECT_GT(costs_at(0.0).collision_margin, near_release);
  EXPECT_NEAR(at(0), 0.25, 1e-12);
  EXPECT_GE(at(0.02), 100);
  EXPECT_DOUBLE_EQ(at(0), 100);
  EXPECT_DOUBLE_EQ(at(-0.02), 0);
  StpikAction::Result safety;
  EXPECT_TRUE(StpikTaskAccess::safety(*task, state, 1e-6, safety));
  at(0.06);
  EXPECT_FALSE(StpikTaskAccess::safety(*task, state, 1e-6, safety));
  task->set_enabled(false);
  EXPECT_DOUBLE_EQ(StpikTaskAccess::posture_safety_costs(*task, state, 100).self_collision, 0);
}

TEST_F(StpikTest, TranslationAndOrientationUseEachRuntimeSolverWithoutChangingLiveObjects)
{
  for (auto method : {SolverMethod::kDls, SolverMethod::kPinv, SolverMethod::kSvd}) {
    solver.set_method(method);
    const auto before = snapshot();
    const auto target = pose->current_target();
    const auto result = run(goal());
    EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.code << ": " << result.message;
    EXPECT_EQ(pose->current_target(), target);
    EXPECT_TRUE(state.joint_positions.isZero());
    EXPECT_TRUE(backend->get_frame_state("left").pose.isApprox(Eigen::Isometry3d::Identity()));
    std::string reason;
    EXPECT_TRUE(StpikTaskAccess::compatible(before, state, *model, backend.get(), solver, tasks, options, reason)) << reason;
  }
}

TEST_F(StpikTest, MaskedAxesAreIgnoredForPathGoalAndRotatedToleranceFrame)
{
  pose->configure("left_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "left")},
    {"activation", rclcpp::Parameter("activation", std::vector<int64_t>{1,1,0,0,0,0})}},
    TaskContext{model, backend});
  pose->update(state, *backend);
  auto input = goal(0.08, 0.6, 3.0);
  const Eigen::Quaterniond axes(Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitY()));
  input.tolerance_orientation.x = axes.x(); input.tolerance_orientation.y = axes.y();
  input.tolerance_orientation.z = axes.z(); input.tolerance_orientation.w = axes.w();
  const auto result = run(input);
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.code << ": " << result.message;
  // Raw diagnostics still show the intentionally uncontrolled deviation.
  EXPECT_GT(std::abs(result.tracking_error[0]), 0.04);
  EXPECT_GT(std::abs(result.tracking_error[2]), 0.04);
  EXPECT_GT(std::abs(result.tracking_error[4]), 0.1);

  state.base_position.x() = 0.1;
  backend->update(state);
  EXPECT_EQ(run(input).code, "INITIAL_STATE_MISMATCH");  // Active X must still be checked.
}

TEST_F(StpikTest, ZeroActivationMaskDoesNotApproveAnInactiveTask)
{
  pose->configure("left_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "left")},
    {"activation", rclcpp::Parameter("activation", std::vector<int64_t>(6, 0))}},
    TaskContext{model, backend});
  EXPECT_EQ(run(goal()).code, "POSE_TASK_INACTIVE");
}

TEST_F(StpikTest, PostureSearchImprovesTheIdleArmMarginWithTheToolHeld)
{
  state.joint_positions(1) = 0.94;
  backend->update(state);
  const TaskContext context{model, backend};
  auto limits = std::make_shared<JointLimitsTask>();
  limits->configure("joint_limits", "JointLimitsTask", {
    {"alpha", rclcpp::Parameter("alpha", 0.02)},
    {"delta", rclcpp::Parameter("delta", 0.12)},
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1,-1})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1,1})}}, context);
  tasks.insert(tasks.begin(), limits);
  collision(0.01, "self_collision_avoidance");
  auto tilt_limits = std::make_shared<StabilizeLimitsTask>();
  tilt_limits->configure("stabilize_limits", "StabilizeLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-0.5,-0.5})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{0.5,0.5})}}, context);
  tasks.insert(tasks.begin(), tilt_limits);
  for (const std::string id : {"stabilize", "base_pose"}) {
    auto task = std::make_shared<FramePoseTask>();
    const bool level = id == "stabilize";
    task->configure(id, "FramePoseTask", {
      {"frame_id", rclcpp::Parameter("frame_id", "base")},
      {"roll_pitch_control", rclcpp::Parameter("roll_pitch_control", level)},
      {"activation", rclcpp::Parameter("activation", level ?
        std::vector<int64_t>{0,0,0,1,1,0} : std::vector<int64_t>{1,1,1,0,0,1})}}, context);
    tasks.push_back(task);
  }
  for (const std::string joint : {"l", "r"}) {
    auto task = std::make_shared<JointNominalTask>();
    task->configure(joint == "l" ? "left_arm_nominal" : "right_arm_nominal", "JointNominalTask", {
      {"joint_names", rclcpp::Parameter("joint_names", std::vector<std::string>{joint})},
      {"gain", rclcpp::Parameter("gain", std::vector<double>{4})}}, context);
    task->set_enabled(false);
    tasks.push_back(task);
  }
  const auto path = goal(0,0,0.3);
  Preparation::Goal request;
  request.task_id = path.task_id;
  request.tip_frame = path.tip_frame;
  request.trajectory = path.trajectory;
  request.path_tolerance = path.path_tolerance;
  request.goal_tolerance = path.goal_tolerance;
  request.tolerance_orientation = path.tolerance_orientation;
  request.robot_description = robot;
  request.robot_description_semantic = R"(<robot name="stpik_fixture">
    <virtual_joint name="root" type="floating" parent_frame="world" child_link="base"/></robot>)";
  request.scene.robot_model_name = "stpik_fixture";
  request.scene.robot_state.joint_state.name = {"l", "r"};
  request.scene.robot_state.joint_state.position = {state.joint_positions(0), state.joint_positions(1)};
  PostureOptions search;
  search.duration = 0.6;
  search.settle = 1.5;
  search.budget = 8;
  options.dt = 0.05;
  unsigned evaluations = 0;
  const auto result = optimize_posture(snapshot(), request, options, search,
    []{return false;}, [&](unsigned n){evaluations = n;});
  EXPECT_GT(evaluations, 1u);
  EXPECT_TRUE(result.summary.baseline_feasible);
  EXPECT_LT(result.summary.cost, result.summary.baseline_cost);
  EXPECT_LT(result.target.joint_positions(1), 0.94);
  EXPECT_DOUBLE_EQ(state.joint_positions(1), 0.94);
  EXPECT_FALSE(tasks.back()->enabled());

  // Disabling the joint cost removes the incentive to reconfigure this safe,
  // stationary fixture. The old fixed joint-buffer penalty must not remain.
  auto movement_only = search;
  movement_only.joints = movement_only.tilt = movement_only.stabilize = 0;
  movement_only.self_collision = movement_only.clearance = 0;
  const auto unchanged = optimize_posture(snapshot(), request, options, movement_only,
    []{return false;}, [](unsigned){});
  EXPECT_NEAR(unchanged.summary.cost, 0.0, 1e-12);
  EXPECT_FALSE(unchanged.move);

  auto norm = std::make_shared<FramePositionNormLimitsTask>();
  norm->configure("right_position_norm", "FramePositionNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "right")},
    {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.06})},
    {"gain", rclcpp::Parameter("gain", std::vector<double>{4.0})}}, context);
  norm->update(state, *backend);
  tasks.insert(std::find(tasks.begin(), tasks.end(), pose), norm);
  const auto norm_target = norm->current_target();
  const auto bounded = optimize_posture(snapshot(), request, options, search,
    []{return false;}, [](unsigned){});
  EXPECT_LT(bounded.summary.cost, bounded.summary.baseline_cost);
  const auto start_right = backend->compute_frame_state(state, "right").pose;
  const auto bounded_right = backend->compute_frame_state(bounded.target, "right").pose;
  const double movement = (bounded_right.translation() - start_right.translation()).norm();
  EXPECT_GT(movement, 1e-3);
  EXPECT_LE(movement, 0.06 + 1e-6);
  EXPECT_EQ(norm->current_target(), norm_target);

  auto right_pose = std::make_shared<FramePoseTask>();
  right_pose->configure("right_pose", "FramePoseTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "right")}}, context);
  right_pose->update(state, *backend);
  *std::find(tasks.begin(), tasks.end(), norm) = right_pose;
  const auto right_target = right_pose->current_target();
  const auto held = optimize_posture(snapshot(), request, options, search,
    []{return false;}, [](unsigned){});
  EXPECT_TRUE(held.summary.baseline_feasible);
  EXPECT_TRUE(backend->compute_frame_state(held.target, "right").pose.isApprox(start_right, 1e-3));
  EXPECT_EQ(right_pose->current_target(), right_target);

  // Selecting the right arm changes which task's reference may be written.
  auto isolated = snapshot();
  auto right_request = request;
  right_request.task_id = "right_pose";
  right_request.tip_frame = "right";
  right_request.trajectory.start_pose.position.x = start_right.translation().x();
  right_request.trajectory.start_pose.position.y = start_right.translation().y();
  right_request.trajectory.target_pose = right_request.trajectory.start_pose;
  auto & isolated_tasks = isolated.tasks;
  const auto isolated_right = std::find_if(isolated_tasks.begin(), isolated_tasks.end(),
    [](const auto & task) {return task->id() == "right_pose";});
  ASSERT_NE(isolated_right, isolated_tasks.end());
  const auto isolated_left = std::next(isolated_right);
  ASSERT_EQ((*isolated_left)->id(), "left_pose");
  std::iter_swap(isolated_right, isolated_left);
  const auto left_target = (*isolated_right)->current_target();
  const auto from_right = optimize_posture(
    StpikTaskAccess::capture(state, model, backend, solver, isolated_tasks),
    right_request, options, search, []{return false;}, [](unsigned){});
  EXPECT_TRUE(from_right.summary.baseline_feasible);
  const auto right_commands = prepare_tasks(isolated_tasks, *isolated.model, right_request);
  EXPECT_FALSE(right_commands.empty());
  EXPECT_EQ((*isolated_right)->current_target(), left_target);
  EXPECT_TRUE((*isolated_right)->enabled());
  std::string stale_reason;
  auto reordered = tasks;
  const auto left_in_order = std::find(reordered.begin(), reordered.end(), pose);
  std::iter_swap(left_in_order, std::prev(left_in_order));
  EXPECT_FALSE(StpikTaskAccess::compatible(isolated, state, *model, backend.get(),
    solver, reordered, options, stale_reason));
  EXPECT_NE(stale_reason.find("hierarchy"), std::string::npos);

  // An exhausted wall budget is separate from an operator cancel request.
  search.budget = 1e-12;
  try {
    optimize_posture(snapshot(), request, options, search,
      []{return false;}, [](unsigned){});
    FAIL() << "Expected the search deadline to interrupt validation";
  } catch (const std::runtime_error & error) {
    const std::string detail = error.what();
    EXPECT_NE(detail.find("time budget exhausted"), std::string::npos) << detail;
    EXPECT_NE(detail.find("evaluations_completed=0"), std::string::npos) << detail;
    EXPECT_NE(detail.find("initial_posture={evaluation interrupted"), std::string::npos) << detail;
    EXPECT_EQ(detail.find("STPIK canceled"), std::string::npos) << detail;
  }
  EXPECT_THROW(optimize_posture(snapshot(), request, options, search,
    []{return true;}, [](unsigned){}), std::runtime_error);

}

TEST_F(StpikTest, PostureHierarchyReportsNormViolationAtTheSimulationStep)
{
  auto norm = std::make_shared<FramePositionNormLimitsTask>();
  norm->configure("position_region", "FramePositionNormLimitsTask", {
    {"frame_id", rclcpp::Parameter("frame_id", "left")},
    {"threshold", rclcpp::Parameter("threshold", std::vector<double>{0.03})},
    {"axes", rclcpp::Parameter("axes", std::vector<bool>{true, false, false})}},
    TaskContext{model, backend});
  tasks.insert(tasks.begin(), norm);
  auto sim = snapshot();
  auto check = goal(0.0, 0.0, 1.0);
  // Let a coarse simulation step cross the region before its repulsive row can
  // activate. The selected tool still tracks within its own path tolerance.
  options.dt = 0.25;
  check.trajectory.target_pose.position.x = 0.14;
  check.path_tolerance.fill(0.2);
  check.goal_tolerance.fill(0.2);
  const auto validate = validate_posture_hierarchy(sim.tasks, check.task_id, options.numerical_tolerance);
  const auto result = StpikCheck::run(std::move(sim), check, options, {}, {}, {}, {}, validate);
  EXPECT_EQ(result.outcome, StpikAction::Result::FAIL);
  EXPECT_GT(result.time_from_start, 0.0);
  EXPECT_LT(result.time_from_start, check.trajectory.duration);
  EXPECT_NE(result.message.find("position_region exceeded norm limit"), std::string::npos)
    << result.code << ": " << result.message;
}

TEST_F(StpikTest, PostureRecheckDetectsObstacleInsidePathWithClearEndpoints)
{
  auto limits = std::make_shared<JointLimitsTask>();
  limits->configure("joint_limits", "JointLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1,-1})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1,1})}}, TaskContext{model, backend});
  tasks.insert(tasks.begin(), limits);
  PosturePlan plan;
  plan.snapshot = snapshot();
  plan.target = state;
  plan.simulation = options;
  auto & request = plan.request;
  const auto path = goal(0.08, 0, 2);
  request.task_id = path.task_id;
  request.tip_frame = path.tip_frame;
  request.trajectory = path.trajectory;
  request.path_tolerance = path.path_tolerance;
  request.goal_tolerance = path.goal_tolerance;
  request.goal_time_tolerance = path.goal_time_tolerance;
  request.tolerance_orientation = path.tolerance_orientation;
  request.robot_description = robot;
  const std::string left_link = "<link name=\"left\"/>";
  request.robot_description.replace(request.robot_description.find(left_link), left_link.size(),
    R"(<link name="left"><collision><geometry><sphere radius="0.004"/></geometry></collision></link>)");
  request.robot_description_semantic = R"(<robot name="stpik_fixture">
    <virtual_joint name="root" type="floating" parent_frame="world" child_link="base"/></robot>)";
  request.scene.robot_model_name = "stpik_fixture";
  request.scene.robot_state.joint_state.name = {"l", "r"};
  request.scene.robot_state.joint_state.position = {state.joint_positions(0), state.joint_positions(1)};
  ASSERT_NO_THROW(recheck_posture(plan, request, []{return false;}));
  moveit_msgs::msg::CollisionObject obstacle;
  obstacle.id = "middle_of_path";
  obstacle.header.frame_id = "world";
  obstacle.pose.orientation.w = 1.0;
  shape_msgs::msg::SolidPrimitive sphere;
  sphere.type = sphere.SPHERE;
  sphere.dimensions = {0.008};
  geometry_msgs::msg::Pose location;
  location.position.z = 0.04;
  location.orientation.w = 1.0;
  obstacle.primitives = {sphere};
  obstacle.primitive_poses = {location};
  request.scene.world.collision_objects.push_back(obstacle);
  try {
    recheck_posture(plan, request, []{return false;});
    FAIL() << "Accepted a path crossing the obstacle";
  } catch (const std::runtime_error & error) {
    const std::string diagnostic = error.what();
    EXPECT_NE(diagnostic.find("source=MoveIt"), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("type=robot_world"), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("middle_of_path"), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("left"), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("penetration="), std::string::npos) << diagnostic;
  }
  EXPECT_TRUE(state.joint_positions.isZero());

  request.scene.world.collision_objects.clear();
  const std::string right_link = "<link name=\"right\"/>";
  request.robot_description.replace(request.robot_description.find(right_link), right_link.size(),
    R"(<link name="right"><collision><geometry><sphere radius="0.1"/></geometry></collision></link>)");
  try {
    recheck_posture(plan, request, []{return false;});
    FAIL() << "Accepted colliding robot links";
  } catch (const std::runtime_error & error) {
    const std::string diagnostic = error.what();
    EXPECT_NE(diagnostic.find("source=MoveIt"), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("type=self_collision"), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("left <-> right"), std::string::npos) << diagnostic;
    EXPECT_EQ(diagnostic.find("source=task"), std::string::npos) << diagnostic;
  }
}

TEST_F(StpikTest, UsesRuntimeVelocityCapsAndAllowsOrdinarySaturation)
{
  auto nominal = std::make_shared<JointNominalTask>();
  nominal->configure("right_nominal", "JointNominalTask", {
    {"joint_names", rclcpp::Parameter("joint_names", std::vector<std::string>{"r"})},
    {"target", rclcpp::Parameter("target", std::vector<double>{1.0})}}, TaskContext{model, backend});
  tasks.push_back(nominal);
  Eigen::VectorXd limits = Eigen::VectorXd::Ones(8); limits(7) = 0.01;
  solver.set_velocity_limits(limits);
  const auto result = run(goal());
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.message;
  EXPECT_NEAR(result.maximum_velocity_ratio, 1.0, 1e-12);
  // URDF caps are 0.001; the runtime right-joint cap is authoritative.
  EXPECT_GT(result.joint_positions.at(1), 0.001);
}

TEST_F(StpikTest, OptionalStricterVelocityLimitsRejectTheUnmodifiedRuntimeCommand)
{
  options.velocity_limits.assign(8, 1e-5);
  const auto result = run(goal());
  EXPECT_EQ(result.code, "VELOCITY_LIMIT");
  EXPECT_GT(result.maximum_velocity_ratio, 1.0);
}

TEST_F(StpikTest, RejectsInitialJointLimitViolationAndPreservesDiagnosticConfiguration)
{
  auto limits = std::make_shared<JointLimitsTask>();
  limits->configure("joint_limits", "JointLimitsTask", {
    {"lower_limits", rclcpp::Parameter("lower_limits", std::vector<double>{-1,-1})},
    {"upper_limits", rclcpp::Parameter("upper_limits", std::vector<double>{1,1})}}, TaskContext{model, backend});
  tasks.insert(tasks.begin(), limits);
  state.joint_positions(1) = 1.2; backend->update(state);
  const auto result = run(goal());
  EXPECT_EQ(result.code, "JOINT_LIMIT"); EXPECT_EQ(result.constraint, "r");
  EXPECT_EQ(result.time_from_start, 0.0); EXPECT_EQ(result.joint_positions.at(1), 1.2);
}

TEST_F(StpikTest, CollisionActivationIsAllowedButUnsafeClearanceIsRejected)
{
  collision(0.02);
  auto result = run(goal(0.01,0,2));
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.message;
  EXPECT_NEAR(result.minimum_clearance, 0.05, 1e-6);
  tasks.erase(tasks.begin()); collision(0.05);
  result = run(goal(0.01,0,2));
  EXPECT_EQ(result.code, "COLLISION_CLEARANCE");
  EXPECT_LT(result.minimum_clearance, 0.02);
  EXPECT_FALSE(result.constraint.empty());
  EXPECT_NE(result.message.find("source=task"), std::string::npos) << result.message;
  EXPECT_NE(result.message.find("task=collision"), std::string::npos) << result.message;
  EXPECT_NE(result.message.find("pair=a,b"), std::string::npos) << result.message;
  EXPECT_NE(result.message.find("safe_distance=0.02"), std::string::npos) << result.message;
  EXPECT_EQ(result.message.find("source=MoveIt"), std::string::npos) << result.message;

  tasks.erase(tasks.begin()); collision(0.02);
  state.joint_positions(0) = 0.09;  // Coincident capsule axes: invalid collision geometry.
  backend->update(state);
  result = run(goal(0,0,0));
  EXPECT_EQ(result.code, "COLLISION_GEOMETRY");
  EXPECT_NE(result.message.find("source=task"), std::string::npos) << result.message;
  EXPECT_NE(result.message.find("pair=a,b"), std::string::npos) << result.message;
  EXPECT_NE(result.message.find("degenerate_pairs=1"), std::string::npos) << result.message;
}

TEST_F(StpikTest, RankLossWithoutRequestedMovementIsAllowed)
{
  block_motion();
  auto input = goal(0,0,0);
  const auto result = run(input);
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.message;
  EXPECT_LT(result.minimum_singular_value, options.singular_value_tolerance);
}

TEST_F(StpikTest, BlockedProgressAndUnreachedGoalHaveDifferentReasons)
{
  block_motion();
  auto input = goal(0.01,0,5);
  auto result = run(input);
  EXPECT_EQ(result.code, "STALLED_SINGULARITY");
  EXPECT_EQ(result.constraint, "position");
  EXPECT_NE(result.message.find("position_stalled=true"), std::string::npos);
  EXPECT_NE(result.message.find("orientation_stalled=false"), std::string::npos);
  EXPECT_NE(result.message.find("orientation{requested=false"), std::string::npos);
  EXPECT_NE(result.message.find("measured_delta_m="), std::string::npos);
  input = goal(0.001,0,0.05); input.goal_time_tolerance = 0.05;
  input.goal_tolerance.fill(1e-12);
  result = run(input);
  EXPECT_EQ(result.code, "GOAL_SINGULARITY");
  EXPECT_NEAR(result.time_from_start, 0.1, 1e-9);
}

TEST_F(StpikTest, SlowConvergenceNearGoalUsesAdaptivePositionAndOrientationProgress)
{
  std::string message;
  ASSERT_TRUE(pose->set_gain(std::vector<double>(6, 0.002), message));
  auto input = goal(0, 0, 8);
  input.trajectory.start_pose.position.z = input.trajectory.target_pose.position.z = 0.003;
  input.trajectory.start_pose.orientation.x = input.trajectory.target_pose.orientation.x = std::sin(0.0015);
  input.trajectory.start_pose.orientation.w = input.trajectory.target_pose.orientation.w = std::cos(0.0015);
  input.goal_tolerance.fill(0.00299);
  input.goal_tolerance[2] = 0.00297;
  const auto result = run(input);
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.code << ": " << result.message;
  EXPECT_LT(std::abs(result.tracking_error[2]), input.goal_tolerance[2]);
  EXPECT_LT(std::abs(result.tracking_error[3]), input.goal_tolerance[3]);
}

TEST_F(StpikTest, ReferenceMotionInsideGoalToleranceDoesNotRequireProgress)
{
  block_motion();
  const auto result = run(goal(0.001, 0.005, 8));
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.code << ": " << result.message;
}

TEST_F(StpikTest, BlockedErrorOutsideToleranceStillRequiresSustainedProgress)
{
  block_motion();
  auto input = goal(0, 0, 8);
  input.trajectory.start_pose.position.z = input.trajectory.target_pose.position.z = 0.003;
  input.goal_tolerance.fill(0.00299);
  const auto result = run(input);
  EXPECT_EQ(result.code, "STALLED_SINGULARITY") << result.message;
  EXPECT_GE(result.time_from_start, 2 * options.stall_window);
  EXPECT_LT(result.time_from_start, 3 * options.stall_window);
  EXPECT_NE(result.message.find("error_outside_tolerance_m="), std::string::npos);
}

TEST_F(StpikTest, UsesGoalTrackingTolerancesWithoutAdditionalPositionOrOrientationCaps)
{
  block_motion(); options.stall_window = 10;
  auto input = goal(0.03, 1.0, 2.0);
  input.path_tolerance = {0.02, 0.02, 0.21, 1.1, 1.1, 1.1};
  input.goal_tolerance = input.path_tolerance;
  const auto result = run(input);
  EXPECT_EQ(result.outcome, StpikAction::Result::SUCCESS) << result.code << ": " << result.message;
  EXPECT_NEAR(result.tracking_error[2], 0.03, 1e-9);
  EXPECT_GT(std::abs(result.tracking_error[5]), 0.3);
}

TEST_F(StpikTest, StillEnforcesStrictGoalPathTolerance)
{
  block_motion(); options.stall_window = 10;
  auto input = goal(0.005, 0, 2);
  input.path_tolerance[2] = 0.001;
  const auto result = run(input);
  EXPECT_EQ(result.code, "TRACKING_SINGULARITY");
  EXPECT_GT(result.tracking_error[2], 0.001);
}

TEST_F(StpikTest, StallDiagnosticDistinguishesOrientationAndCombinedStalls)
{
  block_motion();
  auto result = run(goal(0, 0.2, 8));
  EXPECT_EQ(result.code, "STALLED_SINGULARITY");
  EXPECT_EQ(result.constraint, "orientation");
  EXPECT_NE(result.message.find("position_stalled=false"), std::string::npos);
  EXPECT_NE(result.message.find("orientation_stalled=true"), std::string::npos);
  EXPECT_NE(result.message.find("position{requested=false"), std::string::npos);
  EXPECT_NE(result.message.find("reference_delta_rad="), std::string::npos);
  result = run(goal(0.01, 0.2, 8));
  EXPECT_EQ(result.constraint, "position_and_orientation");
  EXPECT_NE(result.message.find("position_stalled=true"), std::string::npos);
  EXPECT_NE(result.message.find("orientation_stalled=true"), std::string::npos);
}

TEST_F(StpikTest, OrientationTrackingIsCheckedInTheFrozenToleranceAxes)
{
  block_motion(); options.stall_window = 10;
  auto input = goal(0,0.8,2);
  input.path_tolerance = {0.02,0.02,0.02,0.01,0.01,0.01};
  input.tolerance_orientation.w = std::cos(0.35);
  input.tolerance_orientation.z = std::sin(0.35);
  const auto result = run(input);
  EXPECT_EQ(result.code, "TRACKING_SINGULARITY");
  EXPECT_GT(Eigen::Map<const Eigen::Vector3d>(result.tracking_error.data()+3).norm(), 0.01);
}

TEST_F(StpikTest, CancelsAndTimesOutWithoutDeclaringThePathInfeasible)
{
  const auto input = goal();
  auto result = StpikCheck::run(snapshot(), input, options, []() {return true;});
  EXPECT_EQ(result.outcome, StpikAction::Result::CANCELED);
  options.wall_timeout = 1e-12;
  result = run(input); EXPECT_EQ(result.outcome, StpikAction::Result::UNAVAILABLE);
  EXPECT_EQ(result.code, "CHECK_TIMEOUT");
}

TEST_F(StpikTest, DetectsEffectiveGainAndStateChangesEvenWhenParametersDidNotChange)
{
  auto captured = snapshot(); std::string reason;
  ASSERT_TRUE(pose->set_gain(std::vector<double>(6, 0.5), reason));
  EXPECT_FALSE(StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason));
  captured = snapshot(); state.joint_positions(1) += 0.021;
  EXPECT_FALSE(StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason));
}

TEST_F(StpikTest, PoseSnapshotStillChecksBasePositionAndOrientation)
{
  const auto captured = StpikTaskAccess::capture(state, model, backend, solver, tasks, pose->id());
  std::string reason;
  const auto compatible = [&] {
      return StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason);
    };
  state.joint_positions(0) += 0.019;
  EXPECT_TRUE(compatible()) << reason;
  state.base_position.x() += 0.006;
  EXPECT_FALSE(compatible());
  state.base_position = captured.initial_state.base_position;
  state.base_rpy.z() += 0.011;
  EXPECT_FALSE(compatible());
}

TEST_F(StpikTest, SnapshotFeedforwardExpiryUsesSimulatedTime)
{
  auto clock = std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
  auto task = std::make_shared<FramePoseTask>();
  task->configure("other_pose", "FramePoseTask", {
    {"feedforward_timeout", rclcpp::Parameter("feedforward_timeout", 0.1)}},
    TaskContext{model, backend, {}, [clock]() {return *clock;}});
  PoseVelocity velocity = PoseVelocity::Zero(); velocity(0) = 0.1;
  ASSERT_TRUE(task->set_feedforward(velocity, task->feedforward_epoch()));
  tasks.push_back(task);
  auto captured = snapshot();
  auto isolated = std::dynamic_pointer_cast<PoseTaskCommon>(captured.tasks.back());
  auto simulated = std::make_shared<std::chrono::steady_clock::time_point>(*clock);
  StpikTaskAccess::bind(*isolated, TaskContext{captured.model, captured.backend, {}, [simulated]() {return *simulated;}});
  EXPECT_NEAR(isolated->update(state, *captured.backend).feedforward(0), 0.1, 1e-12);
  *simulated += std::chrono::seconds(1);
  EXPECT_TRUE(isolated->update(state, *captured.backend).feedforward.isZero());
  EXPECT_NEAR(task->update(state, *backend).feedforward(0), 0.1, 1e-12);
}

TEST_F(StpikTest, RequiresFreshCaptureWhenAnotherTimedInputCanExpireDuringValidation)
{
  auto other = std::make_shared<FramePoseTask>();
  other->configure("other_pose", "FramePoseTask", {
    {"feedforward_timeout", rclcpp::Parameter("feedforward_timeout", 10.0)}}, TaskContext{model, backend});
  PoseVelocity velocity = PoseVelocity::Zero(); velocity(0) = 0.1;
  ASSERT_TRUE(other->set_feedforward(velocity, other->feedforward_epoch())); tasks.push_back(other);
  auto captured = snapshot(); std::string reason;
  EXPECT_FALSE(StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason));
  EXPECT_NE(reason.find("timed pose feedforward"), std::string::npos);
  other->clear_feedforward(); captured = snapshot();
  EXPECT_TRUE(StpikTaskAccess::compatible(captured, state, *model, backend.get(), solver, tasks, options, reason)) << reason;
}

class UnknownTask : public TaskBaseCommon
{
public:
  void configure(const std::string & id, const std::string & plugin, const Params & params,
    const TaskContext & context) override {configure_common(id, plugin, params, context);}
  TaskComputation update(const WholeBodyState &, const KinematicsBackend &) override
  {
    TaskComputation computation;
    return computation;
  }
};
TEST_F(StpikTest, NeverSilentlyOmitsAnUnknownEnabledTask)
{
  auto unknown = std::make_shared<UnknownTask>();
  unknown->configure("external", "external/plugin", {}, TaskContext{model, backend});
  tasks.push_back(unknown);
  EXPECT_EQ(run(goal()).code, "UNSUPPORTED_ACTIVE_TASK");
  unknown->set_enabled(false);
  EXPECT_EQ(run(goal()).outcome, StpikAction::Result::SUCCESS);
}

TEST_F(StpikTest, RejectsBadInputsAndAnIncompatibleStartingPose)
{
  auto input = goal(); input.trajectory.start_pose.position.x = 0.2;
  EXPECT_EQ(run(input).code, "INITIAL_STATE_MISMATCH");
  input = goal(); input.trajectory.duration = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(run(input).code, "INVALID_TRAJECTORY");
  options.dt = 0;
  EXPECT_EQ(run(goal()).code, "INVALID_OPTIONS");
}
}  // namespace
}  // namespace task_priority_kinematic_control
