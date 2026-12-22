#include "task_priority_kinematic_control/core/task_reservation.hpp"

#include "task_priority_kinematic_control/core/initial_posture.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"
#include "task_priority_kinematic_control/tasks/joint_nominal_task.hpp"
#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"

namespace task_priority_kinematic_control
{

void TaskReservation::configure(
  TaskManager & manager, const std::shared_ptr<WholeBodyModel> & model)
{
  manager_ = &manager;
  model_ = model;
  active_ = false;
  snapshots_.clear();
}

bool TaskReservation::reserve_posture(const std::string & tip_task)
{
  if (!manager_ || active_) {return false;}
  const auto commands = posture_command_tasks(manager_->tasks(), tip_task);
  if (commands.empty()) {return false;}
  for (const auto & task : commands) {
    snapshots_.push_back({task, task->enabled(), task->priority(), task->build_status().joint_activation});
  }
  active_ = true;
  return true;
}

bool TaskReservation::allow_mutation(std::string & message) const
{
  if (active_) {message = "Posture preparation owns the controller";}
  return !active_;
}

void TaskReservation::release(const WholeBodyState & state,
  const KinematicsBackend & backend, bool keep_targets)
{
  if (!active_) {return;}
  std::string ignored;
  for (const auto & snapshot : snapshots_) {
    auto & task = snapshot.task;
    const auto nominal = std::dynamic_pointer_cast<JointNominalTask>(task);
    const bool masked = nominal || std::dynamic_pointer_cast<RobotNominalTask>(task);
    if (keep_targets) {
      task->set_enabled(snapshot.enabled);
      if (masked) {task->set_joint_activation(snapshot.joint_activation, ignored);}
      continue;
    }
    task->set_enabled(false); task->reset(); task->set_priority(snapshot.priority);
    if (nominal) {
      std::vector<double> values;
      for (const auto & name : nominal->build_status().joint_names) {
        values.push_back(state.joint_positions(model_->joint_index(name)));
      }
      nominal->clear_velocity(); nominal->set_joint_target(values, ignored);
    }
    if (masked) {task->set_joint_activation(snapshot.joint_activation, ignored);}
    task->set_enabled(snapshot.enabled);
    if (auto pose_task = std::dynamic_pointer_cast<PoseTaskCommon>(task)) {
      pose_task->clear_feedforward();
      // Auto-target initialization captures the measured pose on its first
      // update; never resume a target from before the posture movement.
      try {
        const auto output = task->update(state, backend);
        if (output.has_frame_pose) {pose_task->capture_measured_target(output.frame_pose);}
      } catch (const std::exception &) {task->reset();}
    } else if (auto facing = std::dynamic_pointer_cast<FacingTaskCommon>(task)) {
      try {facing->capture_measured_target(backend);} catch (const std::exception &) {task->reset();}
    }
  }
  active_ = false;
  snapshots_.clear();
}

}  // namespace task_priority_kinematic_control
