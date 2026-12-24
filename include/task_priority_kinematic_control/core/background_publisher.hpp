#pragma once

#include <rclcpp/publisher.hpp>

#include <pthread.h>

#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace task_priority_kinematic_control
{

// Publishes the state messages of the control cycle from its own thread, because serializing
// and sending them takes several times longer than computing the command.
// The cycle only writes the messages, over the memory of earlier ones, and never waits: if the
// thread is late, a message not sent yet is replaced by the newer one.
class BackgroundPublisher
{
  struct ChannelBase
  {
    virtual ~ChannelBase() = default;
    virtual void take() = 0;
    virtual void publish() = 0;
  };

public:
  template<class Message>
  class Channel : public ChannelBase
  {
public:
    Channel(typename rclcpp::Publisher<Message>::SharedPtr publisher, const Message & initial)
    : publisher_(std::move(publisher)), pending_(initial), sending_(initial) {}

    // Only inside write(). Returns an earlier message, so every field has to be set.
    Message & next() {written_ = true; return pending_;}

private:
    void take() override
    {
      if (written_) {std::swap(pending_, sending_);}
      taken_ = std::exchange(written_, false);
    }
    void publish() override {if (std::exchange(taken_, false)) {publisher_->publish(sending_);}}

    typename rclcpp::Publisher<Message>::SharedPtr publisher_;
    Message pending_, sending_;
    bool written_{false}, taken_{false};
  };

  BackgroundPublisher() = default;
  BackgroundPublisher(const BackgroundPublisher &) = delete;
  BackgroundPublisher & operator=(const BackgroundPublisher &) = delete;
  ~BackgroundPublisher() {stop();}

  // Add every channel before start(). Fields equal in all messages can go in initial.
  template<class Message>
  Channel<Message> * add(
    typename rclcpp::Publisher<Message>::SharedPtr publisher, const Message & initial = Message())
  {
    auto channel = std::make_unique<Channel<Message>>(std::move(publisher), initial);
    auto * result = channel.get();
    channels_.push_back(std::move(channel));
    return result;
  }

  void start() {thread_ = std::thread([this] {run();});}

  // Sends what is still pending and joins the thread.
  void stop()
  {
    {
      std::scoped_lock lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    if (thread_.joinable()) {thread_.join();}
  }

  // Calls fill, which sets the messages through next(). Skips them, without waiting, in the
  // rare case that the thread is taking the previous ones at this very moment.
  template<class Fill>
  bool write(Fill && fill)
  {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock) {return false;}
    fill();
    ready_ = true;
    lock.unlock();
    wake_.notify_one();
    return true;
  }

private:
  void run()
  {
    // The controller may be activated from the real-time thread, whose priority is inherited.
    const sched_param priority{};
    pthread_setschedparam(pthread_self(), SCHED_OTHER, &priority);
    std::unique_lock lock(mutex_);
    while (true) {
      wake_.wait(lock, [this] {return ready_ || stop_;});
      if (!ready_) {return;}
      ready_ = false;
      for (auto & channel : channels_) {channel->take();}
      lock.unlock();
      for (auto & channel : channels_) {channel->publish();}
      lock.lock();
    }
  }

  std::vector<std::unique_ptr<ChannelBase>> channels_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool ready_{false}, stop_{false};
  std::thread thread_;
};

}  // namespace task_priority_kinematic_control
