#pragma once

#include "task_priority_kinematic_control/core/task_manager.hpp"

#include <memory>
#include <string>
#include <vector>

namespace task_priority_kinematic_control
{

// Reserves the tasks that posture preparation commands, blocks other changes to
// the hierarchy meanwhile and restores those tasks afterwards. All calls are
// serialized by the host's task mutex.
class TaskReservation
{
public:
  void configure(TaskManager &, const std::shared_ptr<WholeBodyModel> &);
  bool reserve_posture(const std::string & tip_task);
  bool active() const {return active_;}
  // Message for a rejected change, to be used by the task manager's mutation guard.
  bool allow_mutation(std::string & message) const;
  // Restores the reserved tasks. keep_targets retains the references they were given;
  // otherwise they hold the measured state.
  void release(const WholeBodyState &, const KinematicsBackend &, bool keep_targets = false);

private:
  struct Snapshot
  {
    std::shared_ptr<TaskBase> task;
    bool enabled;
    uint32_t priority;
    std::vector<bool> joint_activation;
  };
  TaskManager * manager_ = nullptr;
  std::shared_ptr<WholeBodyModel> model_;
  bool active_ = false;
  std::vector<Snapshot> snapshots_;
};

}  // namespace task_priority_kinematic_control
