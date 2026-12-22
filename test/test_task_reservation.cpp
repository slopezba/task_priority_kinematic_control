#include "task_priority_kinematic_control/core/task_reservation.hpp"
#include "sura_manipulation_actions/base_trajectory_sampling.hpp"
#include <gtest/gtest.h>
#include <rcl/time.h>
#include <rclcpp/rclcpp.hpp>

namespace task_priority_kinematic_control
{
namespace
{
class SimpleWholeBodyBackend : public KinematicsBackend
{
public:
  explicit SimpleWholeBodyBackend(std::shared_ptr<WholeBodyModel> model) : model_(std::move(model)) {}
  void configure(const WholeBodyModel &, const std::string &, const rclcpp::Logger &) override {}
  void update(const WholeBodyState & state) override {state_ = state;}
  FrameState get_frame_state(const std::string & frame) const override {return compute_frame_state(state_, frame);}
  FrameState compute_frame_state(const WholeBodyState & state, const std::string & frame) const override
  {
    FrameState result;
    sura_manipulation_actions::BaseCoordinates base;
    base << state.base_position, state.base_rpy;
    result.pose = sura_manipulation_actions::basePose(base);
    result.jacobian = Eigen::MatrixXd::Zero(6, model_->total_dofs());
    if (frame == "left_tip") {result.pose.translation().x() += state.joint_positions(0);}
    else if (frame == "right_tip") {result.pose.translation().x() += state.joint_positions(model_->left_arm_dofs());}
    else if (frame != "base") {throw std::runtime_error("unknown frame");}
    return result;
  }
  Eigen::Isometry3d get_relative_transform(const std::string & from, const std::string & to) const override
  {return get_frame_state(from).pose.inverse() * get_frame_state(to).pose;}
  const std::vector<CollisionCapsule> & collision_capsules() const override {return capsules_;}
  std::string name() const override {return "simple";}
private:
  std::shared_ptr<WholeBodyModel> model_;
  WholeBodyState state_;
  std::vector<CollisionCapsule> capsules_;
};

class TaskReservationTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}
  void SetUp() override
  {
    node = std::make_shared<rclcpp::Node>("task_reservation_test");
    model = std::make_shared<WholeBodyModel>();
    model->configure("world_ned", "base", "left_tip", "right_tip", {"left_joint"}, {"right_joint"}, {0,1,2,3,4,5});
    clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
    ASSERT_EQ(rcl_enable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
    set_time(1.0);
    node->declare_parameter("task_ids", std::vector<std::string>{"stabilize_limits", "right_pose",
      "left_pose", "base_pose", "left_arm_nominal", "right_arm_nominal"});
    declare_task("left_arm_nominal", "JointNominalTask", false, {"left_joint"});
    declare_task("right_arm_nominal", "JointNominalTask", false, {"right_joint"});
    declare_task("base_pose", "FramePoseTask", true, {});
    node->declare_parameter("tasks.base_pose.frame_id", std::string("base"));
    declare_task("left_pose", "FramePoseTask", false, {});
    node->declare_parameter("tasks.left_pose.frame_id", std::string("left_tip"));
    declare_task("right_pose", "FramePoseTask", false, {});
    node->declare_parameter("tasks.right_pose.frame_id", std::string("right_tip"));
    declare_task("stabilize_limits", "StabilizeLimitsTask", true, {});
    node->declare_parameter("tasks.stabilize_limits.lower_limits", std::vector<double>{-0.35,-0.35});
    node->declare_parameter("tasks.stabilize_limits.upper_limits", std::vector<double>{0.35,0.35});
    manager = std::make_unique<TaskManager>(node->get_node_parameters_interface(), node->get_logger());
    manager->configure(TaskContext{model, {}, clock});
    backend = std::make_unique<SimpleWholeBodyBackend>(model);
    state.navigation_valid = state.joints_valid = state.ros_time_valid = true;
    state.joint_positions = Eigen::VectorXd::Zero(model->left_arm_dofs() + model->right_arm_dofs());
    state.joint_velocities = Eigen::VectorXd::Zero(state.joint_positions.size());
    backend->update(state);
    reservation.configure(*manager, model);
    manager->set_mutation_guard([this](const std::string &, std::string & message) {
      return reservation.allow_mutation(message);
    });
    // Equal priorities would leave the order to the sort.
    std::string reason;
    ASSERT_TRUE(manager->reorder_tasks({"stabilize_limits", "right_pose", "left_pose", "base_pose",
        "left_arm_nominal", "right_arm_nominal"}, reason)) << reason;
  }
  static geometry_msgs::msg::PoseStamped target(double x)
  {
    geometry_msgs::msg::PoseStamped target;
    target.header.frame_id = "world_ned";
    target.pose.orientation.w = 1.0;
    target.pose.position.x = x;
    return target;
  }
  void declare_task(const std::string & id, const std::string & plugin, bool enabled,
    const std::vector<std::string> & names)
  {
    node->declare_parameter("tasks."+id+".plugin", "task_priority_kinematic_control/"+plugin);
    node->declare_parameter("tasks."+id+".enabled", enabled);
    node->declare_parameter("tasks."+id+".priority", id == "stabilize_limits" ? 0.0 : 3.0);
    if (!names.empty()) {node->declare_parameter("tasks."+id+".joint_names", names);}
  }
  void set_time(double seconds)
  {
    const int64_t ns = static_cast<int64_t>(seconds * 1e9);
    ASSERT_EQ(rcl_set_ros_time_override(clock->get_clock_handle(), ns), RCL_RET_OK);
    state.ros_time_ns = ns;
  }
  std::shared_ptr<TaskBase> find(const std::string & id)
  {for (auto task : manager->tasks()) {if (task->id() == id) {return task;}} return {};}
  std::shared_ptr<rclcpp::Node> node;
  std::shared_ptr<WholeBodyModel> model;
  rclcpp::Clock::SharedPtr clock;
  std::unique_ptr<TaskManager> manager;
  std::unique_ptr<SimpleWholeBodyBackend> backend;
  WholeBodyState state;
  TaskReservation reservation;
};

TEST_F(TaskReservationTest, PostureReservationBlocksOtherCommandsAndReleasesOnInterruption)
{
  std::string reason;
  // base_pose sits above the tool task, so the posture does not command it.
  ASSERT_TRUE(manager->reorder_tasks({"stabilize_limits", "right_pose", "base_pose", "left_pose",
      "left_arm_nominal", "right_arm_nominal"}, reason)) << reason;
  ASSERT_TRUE(manager->set_task_enabled("right_pose", true, reason));
  ASSERT_TRUE(manager->set_task_pose_goal("right_pose", target(0.2), reason));
  ASSERT_TRUE(manager->set_task_pose_goal("base_pose", target(0.2), reason));
  const auto right_target = find("right_pose")->current_target();
  const auto base_target = find("base_pose")->current_target();
  ASSERT_TRUE(reservation.reserve_posture("left_pose"));
  EXPECT_FALSE(reservation.reserve_posture("left_pose"));
  EXPECT_FALSE(manager->set_task_enabled("left_arm_nominal", true, reason));
  EXPECT_NE(reason.find("Posture preparation"), std::string::npos);
  EXPECT_FALSE(manager->set_task_enabled("right_pose", false, reason));
  reservation.release(state, *backend);
  EXPECT_FALSE(reservation.active());
  EXPECT_TRUE(manager->allow_mutation("left_arm_nominal", reason));
  EXPECT_TRUE(find("right_pose")->enabled());
  EXPECT_EQ(find("right_pose")->current_target(), right_target);
  EXPECT_EQ(find("base_pose")->current_target(), base_target);
}

TEST_F(TaskReservationTest, CompletedPostureKeepsItsReferencesAndRestoresTheEnabledFlags)
{
  std::string reason;
  ASSERT_TRUE(reservation.reserve_posture("left_pose"));
  auto nominal = find("left_arm_nominal");
  ASSERT_TRUE(nominal->set_enabled(true));
  ASSERT_TRUE(nominal->set_joint_target({0.12}, reason));
  ASSERT_TRUE(nominal->set_joint_activation({false}, reason)) << reason;
  reservation.release(state, *backend, true);
  EXPECT_FALSE(reservation.active());
  EXPECT_FALSE(nominal->enabled());
  EXPECT_EQ(nominal->current_target(), std::vector<double>{0.12});
  EXPECT_EQ(nominal->build_status().joint_activation, std::vector<bool>{true});
}

// Cancellation, failure, operator stop and deactivation all release without keeping targets.
TEST_F(TaskReservationTest, InterruptedPostureHoldsTheMeasuredState)
{
  std::string reason;
  ASSERT_TRUE(manager->reorder_tasks({"stabilize_limits", "right_pose", "left_pose", "base_pose",
      "left_arm_nominal", "right_arm_nominal"}, reason)) << reason;
  ASSERT_TRUE(manager->set_task_pose_goal("base_pose", target(0.2), reason));
  ASSERT_TRUE(reservation.reserve_posture("left_pose"));
  auto left = find("left_arm_nominal");
  ASSERT_TRUE(left->set_enabled(true));
  ASSERT_TRUE(left->set_joint_target({0.3}, reason));
  ASSERT_TRUE(left->set_joint_activation({false}, reason)) << reason;
  ASSERT_TRUE(find("base_pose")->set_enabled(false));
  state.base_position.x() = 0.07;
  state.joint_positions << 0.11, 0.37;
  backend->update(state);
  reservation.release(state, *backend);
  EXPECT_FALSE(reservation.active());
  EXPECT_FALSE(left->enabled());
  EXPECT_NEAR(left->current_target()[0], 0.11, 1e-12);
  EXPECT_EQ(left->build_status().joint_activation, std::vector<bool>{true});
  EXPECT_NEAR(find("right_arm_nominal")->current_target()[0], 0.37, 1e-12);
  EXPECT_TRUE(find("base_pose")->enabled());
  EXPECT_NEAR(find("base_pose")->current_target()[0], 0.07, 1e-12);
  // A second release, as in stop followed by deactivation, changes nothing.
  state.joint_positions.setZero();
  reservation.release(state, *backend);
  EXPECT_NEAR(left->current_target()[0], 0.11, 1e-12);
}

TEST_F(TaskReservationTest, NothingIsReservedWithoutPostureTasks)
{
  std::string reason;
  ASSERT_TRUE(manager->reorder_tasks({"stabilize_limits", "left_arm_nominal", "right_arm_nominal",
      "base_pose", "right_pose", "left_pose"}, reason)) << reason;
  EXPECT_FALSE(reservation.reserve_posture("left_pose"));
  EXPECT_FALSE(reservation.active());
  EXPECT_TRUE(manager->allow_mutation("left_pose", reason));
}

TEST_F(TaskReservationTest, RemovedTasksAreReportedByName)
{
  for (const std::string plugin : {"EndEffectorsRelativePoseTask", "EndEffectorPlanRelativePoseTask",
    "BasePoseTrajectoryTask"})
  {
    ASSERT_TRUE(node->set_parameter(
        rclcpp::Parameter("tasks.right_pose.plugin", "task_priority_kinematic_control/" + plugin)).successful);
    try {
      manager->configure(TaskContext{model, {}, clock});
      FAIL() << plugin << " was accepted";
    } catch (const std::runtime_error & error) {
      EXPECT_NE(std::string(error.what()).find("Task 'right_pose' uses the removed plugin"), std::string::npos)
        << error.what();
    }
  }
}
}  // namespace
}  // namespace task_priority_kinematic_control
