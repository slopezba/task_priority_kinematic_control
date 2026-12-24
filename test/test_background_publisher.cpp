#include "task_priority_kinematic_control/core/background_publisher.hpp"

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <string>
#include <vector>

using task_priority_kinematic_control::BackgroundPublisher;
using String = std_msgs::msg::String;

class BackgroundPublisherTest : public testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    const auto qos = rclcpp::QoS(1000).reliable();
    for (size_t i = 0; i < 2; ++i) {
      const auto topic = "background_publisher_test_" + std::to_string(i);
      publishers_.push_back(node_->create_publisher<String>(topic, qos));
      subscriptions_.push_back(node_->create_subscription<String>(topic, qos,
        [this, i](String::ConstSharedPtr message) {received_[i].push_back(message->data);}));
    }
    ASSERT_TRUE(spin_until([this] {
        return publishers_[0]->get_subscription_count() && publishers_[1]->get_subscription_count();
      }));
  }

  template<class Condition>
  bool spin_until(Condition condition)
  {
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!condition() && std::chrono::steady_clock::now() < limit) {
      rclcpp::spin_some(node_);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return condition();
  }

  rclcpp::Node::SharedPtr node_ = std::make_shared<rclcpp::Node>("background_publisher_test");
  std::vector<rclcpp::Publisher<String>::SharedPtr> publishers_;
  std::vector<rclcpp::Subscription<String>::SharedPtr> subscriptions_;
  std::vector<std::string> received_[2];
};

TEST_F(BackgroundPublisherTest, SendsOnlyWhatWasWritten)
{
  BackgroundPublisher publisher;
  auto * always = publisher.add<String>(publishers_[0]);
  auto * sometimes = publisher.add<String>(publishers_[1]);
  publisher.start();
  std::vector<std::string> expected[2];
  for (int i = 0; i < 20; ++i) {
    const auto text = std::to_string(i);
    while (!publisher.write([&] {
        always->next().data = text;
        if (i % 5 == 0) {sometimes->next().data = text;}
      })) {}
    expected[0].push_back(text);
    if (i % 5 == 0) {expected[1].push_back(text);}
    ASSERT_TRUE(spin_until([&] {return received_[0].size() == expected[0].size();}));
  }
  EXPECT_TRUE(spin_until([&] {return received_[1].size() == expected[1].size();}));
  EXPECT_EQ(received_[0], expected[0]);
  EXPECT_EQ(received_[1], expected[1]);
}

TEST_F(BackgroundPublisherTest, KeepsTheNewestWhenLateAndSendsItBeforeStopping)
{
  BackgroundPublisher publisher;
  auto * always = publisher.add<String>(publishers_[0]);
  auto * once = publisher.add<String>(publishers_[1]);
  while (!publisher.write([&] {once->next().data = "event";})) {}
  // Nothing is sent before start(): these replace each other but not the event.
  for (int i = 0; i < 1000; ++i) {
    while (!publisher.write([&] {always->next().data = std::to_string(i);})) {}
    if (i == 500) {publisher.start();}
  }
  publisher.stop();
  ASSERT_TRUE(spin_until([this] {return !received_[0].empty() && received_[0].back() == "999";}));
  ASSERT_TRUE(spin_until([this] {return !received_[1].empty();}));
  EXPECT_EQ(received_[1], std::vector<std::string>{"event"});
  for (size_t i = 1; i < received_[0].size(); ++i) {
    EXPECT_LT(std::stoi(received_[0][i - 1]), std::stoi(received_[0][i]));
  }
}
