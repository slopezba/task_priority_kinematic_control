#include "task_priority_kinematic_control/core/pose_task_io.hpp"
#include "task_priority_kinematic_control/tasks/end_effectors_facing_task.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <limits>
#include <thread>

namespace task_priority_kinematic_control
{
namespace
{
using namespace std::chrono_literals;
using Side = EndEffectorsFacingTask::Side;

class FacingOffsetIOTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    node = std::make_shared<rclcpp::Node>("facing_offset_io_test");
    auto model = std::make_shared<WholeBodyModel>();
    model->configure("world", "base", "left", "right", {"l"}, {"r"}, {});
    task = std::make_shared<EndEffectorsFacingTask>();
    task->configure("facing", "plugin", {{"offset_timeout", rclcpp::Parameter("offset_timeout", 0.0)}},
      TaskContext{model});
    io.configure(node.get(), {task}, "world", "base");
    io.set_active(true);
    executor.add_node(node);
  }

  template<typename Predicate>
  bool spin_until(Predicate done, std::chrono::milliseconds timeout = 2s)
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
      executor.spin_some();
      if (done()) {return true;}
      std::this_thread::sleep_for(2ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
  }

  const std::string prefix = "task_priority/tasks/facing/";
  rclcpp::Node::SharedPtr node;
  std::shared_ptr<EndEffectorsFacingTask> task;
  rclcpp::executors::SingleThreadedExecutor executor;
  PoseTaskIO io;
};

TEST_F(FacingOffsetIOTest, ValidatesEachFrameAndLatchesEachUseFlag)
{
  using Pose = geometry_msgs::msg::PoseStamped;
  using Bool = std_msgs::msg::Bool;
  auto left = node->create_publisher<Pose>(prefix + "left_offset", 1);
  auto right = node->create_publisher<Pose>(prefix + "right_offset", 1);
  ASSERT_TRUE(spin_until([&] {return left->get_subscription_count() && right->get_subscription_count();}));
  Pose msg;
  msg.header.frame_id = "right";
  msg.pose.orientation.w = 2.0;
  msg.pose.orientation.z = 2.0;
  left->publish(msg);                       // Right frame sent to the left subscriber.
  msg.pose.position.x = std::numeric_limits<double>::quiet_NaN();
  right->publish(msg);
  ASSERT_FALSE(spin_until([&] {
    return task->offset(Side::Left).ready() || task->offset(Side::Right).ready();
  }, 200ms));

  msg.pose.position.x = 0.04;
  right->publish(msg);
  msg.header.frame_id.clear();
  left->publish(msg);
  ASSERT_TRUE(spin_until([&] {
    return task->offset(Side::Left).ready() && task->offset(Side::Right).ready();
  }));
  std::string reason;
  ASSERT_TRUE(task->offset(Side::Right).set_use(true, reason));
  const auto point = task->offset(Side::Right).active();
  ASSERT_TRUE(point);
  EXPECT_TRUE((point->linear() * Eigen::Vector3d::UnitX()).isApprox(Eigen::Vector3d::UnitY()));
  const auto publish_states = [&] {io.publish_targets({task}, {}, node->now(), "world");};
  publish_states();
  std::vector<bool> left_states, right_states;
  const auto qos = rclcpp::QoS(1).reliable().transient_local();
  auto left_observer = node->create_subscription<Bool>(prefix + "left_use_offset", qos,
    [&](Bool::SharedPtr state) {left_states.push_back(state->data);});
  auto right_observer = node->create_subscription<Bool>(prefix + "right_use_offset", qos,
    [&](Bool::SharedPtr state) {right_states.push_back(state->data);});
  ASSERT_TRUE(spin_until([&] {return !left_states.empty() && !right_states.empty();}));
  EXPECT_FALSE(left_states.back());
  EXPECT_TRUE(right_states.back());

  ASSERT_TRUE(task->offset(Side::Left).set_use(true, reason));
  publish_states();
  ASSERT_TRUE(spin_until([&] {return left_states.size() == 2;}));
  EXPECT_TRUE(left_states.back());
  publish_states();
  EXPECT_FALSE(spin_until([&] {return left_states.size() > 2 || right_states.size() > 1;}, 200ms));
}
}  // namespace
}  // namespace task_priority_kinematic_control
