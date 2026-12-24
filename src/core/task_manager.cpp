#include "task_priority_kinematic_control/tasks/self_collision_avoidance_task.hpp"
#include "task_priority_kinematic_control/core/task_manager.hpp"

#include "task_priority_kinematic_control/tasks/pose_task_common.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"
#include "task_priority_kinematic_control/tasks/robot_nominal_task.hpp"

#include <algorithm>
#include <rclcpp/logging.hpp>

namespace task_priority_kinematic_control
{

TaskManager::TaskManager(
  const rclcpp::node_interfaces::NodeParametersInterface::SharedPtr & parameters_interface,
  const rclcpp::Logger & logger)
: parameters_interface_(parameters_interface),
  logger_(logger),
  loader_("task_priority_kinematic_control", "task_priority_kinematic_control::TaskBase")
{
}

void TaskManager::configure(const TaskContext & context)
{
  model_ = context.model;
  tasks_.clear();
  unavailable_tasks_.clear();
  rclcpp::Parameter task_ids_param;
  if (!parameters_interface_->get_parameter("task_ids", task_ids_param)) {
    RCLCPP_WARN(logger_, "Task manager configured without a task_ids parameter");
    return;
  }

  const auto task_ids = task_ids_param.as_string_array();
  for (const auto & task_id : task_ids) {
    const auto params = parameters_for_task(task_id);
    const auto plugin_it = params.find("plugin");
    if (plugin_it == params.end()) {
      RCLCPP_WARN(logger_, "Skipping task '%s' because it has no plugin entry", task_id.c_str());
      continue;
    }
    const std::string plugin_name = plugin_it->second.as_string();
    for (const char * removed : {"EndEffectorsRelativePoseTask", "EndEffectorPlanRelativePoseTask",
        "BasePoseTrajectoryTask"})
    {
      if (plugin_name == std::string("task_priority_kinematic_control/") + removed) {
        throw std::runtime_error("Task '" + task_id + "' uses the removed plugin '" + plugin_name +
                "'; delete it from task_ids");
      }
    }
    auto task = loader_.createSharedInstance(plugin_name);
    try {
      task->configure(task_id, plugin_name, params, context);
    } catch (const UnavailableTaskResource & ex) {
      const auto enabled = params.find("enabled");
      if (enabled == params.end() || enabled->second.as_bool()) {throw;}
      unavailable_tasks_[task_id] = ex.what();
      RCLCPP_INFO(logger_, "Skipping disabled task: %s", ex.what());
      continue;
    }
    tasks_.push_back(task);
  }
  std::sort(tasks_.begin(), tasks_.end(), [](const auto & a, const auto & b) {
    return a->priority() < b->priority();
  });
  computations_.resize(tasks_.size());
  for (size_t i = 0; i < tasks_.size(); ++i) {tasks_[i]->prepare_computation(computations_[i]);}
}

std::vector<TaskComputation> TaskManager::update_all(
  const WholeBodyState & state,
  const KinematicsBackend & backend)
{
  return update_all_into(state, backend);
}

const std::vector<TaskComputation> & TaskManager::update_all_into(
  const WholeBodyState & state, const KinematicsBackend & backend)
{
  update_tasks_into(tasks_, computations_, state, backend);
  return computations_;
}

void TaskManager::finalize_command(WholeBodyCommand & command, int64_t timestamp_ns)
{
  finalize_tasks_command(tasks_, computations_, *model_, command, timestamp_ns);
}

void TaskManager::update_tasks_into(const std::vector<std::shared_ptr<TaskBase>> & tasks,
  std::vector<TaskComputation> & computations, const WholeBodyState & state,
  const KinematicsBackend & backend)
{
  for (const auto & task : tasks) {
    const auto * nominal = dynamic_cast<const RobotNominalTask *>(task.get());
    if (nominal && nominal->has_facing_transition()) {nominal->apply_facing_hold(tasks);}
  }
  for (size_t i = 0; i < tasks.size(); ++i) {
    auto & output = computations[i];
    tasks[i]->update_into(state, backend, output);
    if (const auto * nominal = dynamic_cast<const RobotNominalTask *>(tasks[i].get());
      nominal && nominal->has_facing_transition() && !nominal->facing_feedback_active(tasks, computations, i))
    {
      output.active = false;
      output.status_message = "waiting for facing equality feedback";
    }
  }
}

void TaskManager::finalize_tasks_command(const std::vector<std::shared_ptr<TaskBase>> & tasks,
  const std::vector<TaskComputation> & computations, const WholeBodyModel & model,
  WholeBodyCommand & command, int64_t timestamp_ns)
{
  const bool stop = std::any_of(computations.begin(), computations.end(),
    [](const TaskComputation & c) {return c.stop_arm_motion;});
  if (stop && !tasks.empty()) {
    // Each task uses the same whole-body ordering. Zero only the arm segments.
    // The caller passes a fully sized generalized command.
    command.generalized_velocity.segment(model.left_offset(), model.left_arm_dofs()).setZero();
    command.generalized_velocity.segment(model.right_offset(), model.right_arm_dofs()).setZero();
  }
  for (const auto & task : tasks) {task->observe_command(command, timestamp_ns);}
}

bool TaskManager::arm_motion_stopped() const
{
  return std::any_of(computations_.begin(), computations_.end(),
    [](const TaskComputation & c) {return c.stop_arm_motion;});
}

bool TaskManager::collision_clearance_safe() const
{
  return std::all_of(tasks_.begin(), tasks_.end(), [](const auto & task) {
    const auto * collision = dynamic_cast<const SelfCollisionAvoidanceTask *>(task.get());
    return !collision || !collision->enabled() || collision->disturbance_safe();
  });
}

bool TaskManager::set_task_pose_feedforward_option(const std::string & task_id,
  const std::string & field, const rclcpp::Parameter & parameter, std::string & message)
{
  return set_task_tracking_option(task_id, field, parameter, message);
}

bool TaskManager::set_task_tracking_option(const std::string & task_id,
  const std::string & field, const rclcpp::Parameter & parameter, std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (const auto & task : tasks_) {
    if (task->id() != task_id) {continue;}
    if (auto pose = std::dynamic_pointer_cast<PoseTaskCommon>(task)) {
      return pose->set_feedforward_option(field, parameter, message);
    }
    if (auto facing = std::dynamic_pointer_cast<FacingTaskCommon>(task)) {
      return facing->set_offset_option(field, parameter, message);
    }
    message = "Task does not accept tracking options";
    return false;
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_enabled(const std::string & task_id, bool enabled, std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  const auto unavailable = unavailable_tasks_.find(task_id);
  if (unavailable != unavailable_tasks_.end()) {
    message = unavailable->second;
    return !enabled;
  }
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      task->set_enabled(enabled);
      message = "Task state updated";
      return true;
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_pose_goal(
  const std::string & task_id,
  const geometry_msgs::msg::PoseStamped & goal,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      const bool accepted = task->set_pose_goal(goal);
      message = accepted ? "Goal updated" : "Task rejected pose goal";
      return accepted;
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_joint_target(
  const std::string & task_id,
  const std::vector<double> & target,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->set_joint_target(target, message);
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_facing_reference(
  const std::string & task_id,
  const sura_manipulation_actions::msg::FacingReference & reference,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      auto facing = std::dynamic_pointer_cast<FacingTaskCommon>(task);
      if (!facing) {
        message = "Task is not a facing task";
        return false;
      }
      return facing->set_facing_reference(reference, message);
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_facing_target(
  const std::string & task_id,
  const msg::FacingTarget & target,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      auto facing = std::dynamic_pointer_cast<FacingTaskCommon>(task);
      if (!facing) {
        message = "Task is not a facing task";
        return false;
      }
      return facing->set_facing_target(target, message);
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_joint_trajectory(
  const std::string & task_id,
  const trajectory_msgs::msg::JointTrajectory & trajectory,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->set_joint_trajectory(trajectory, message);
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::cancel_task_joint_trajectory(const std::string & task_id, std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->cancel_joint_trajectory(message);
    }
  }
  message = "Task not found";
  return false;
}

JointTrajectoryTaskStatus TaskManager::get_task_joint_trajectory_status(
  const std::string & task_id) const
{
  for (const auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->joint_trajectory_status();
    }
  }
  JointTrajectoryTaskStatus status;
  status.message = "Task not found";
  return status;
}

bool TaskManager::set_task_gain(
  const std::string & task_id,
  const std::vector<double> & gain,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->set_gain(gain, message);
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_gain_scalar(
  const std::string & task_id,
  double gain,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->set_gain_scalar(gain, message);
    }
  }
  message = "Task not found";
  return false;
}

bool TaskManager::set_task_joint_activation(
  const std::string & task_id,
  const std::vector<bool> & activation,
  std::string & message)
{
  if (!allow_mutation(task_id, message)) {return false;}
  for (auto & task : tasks_) {
    if (task->id() == task_id) {
      return task->set_joint_activation(activation, message);
    }
  }
  message = "Task not found";
  return false;
}

void TaskManager::disable_all_tasks()
{
  for (auto & task : tasks_) {
    task->set_enabled(false);
  }
}

bool TaskManager::reorder_tasks(const std::vector<std::string> & ordered_ids, std::string & message)
{
  if (!allow_mutation("*", message)) {return false;}
  if (ordered_ids.size() != tasks_.size()) {
    message = "Ordered task list size does not match current task count";
    return false;
  }

  std::vector<std::shared_ptr<TaskBase>> reordered;
  reordered.reserve(tasks_.size());
  for (size_t priority = 0; priority < ordered_ids.size(); ++priority) {
    auto it = std::find_if(tasks_.begin(), tasks_.end(), [&](const auto & task) {
      return task->id() == ordered_ids[priority];
    });
    if (it == tasks_.end()) {
      message = "Unknown task id in reorder request: " + ordered_ids[priority];
      return false;
    }
    (*it)->set_priority(static_cast<uint32_t>(priority));
    reordered.push_back(*it);
  }
  tasks_ = reordered;
  computations_.clear();
  computations_.resize(tasks_.size());
  for (size_t i = 0; i < tasks_.size(); ++i) {tasks_[i]->prepare_computation(computations_[i]);}
  message = "Tasks reordered";
  return true;
}

std::vector<msg::TaskStatus> TaskManager::get_task_statuses() const
{
  std::vector<msg::TaskStatus> statuses;
  fill_task_statuses(statuses);
  return statuses;
}

void TaskManager::fill_task_statuses(std::vector<msg::TaskStatus> & statuses) const
{
  statuses.resize(tasks_.size());
  for (size_t i = 0; i < tasks_.size(); ++i) {
    auto & status = statuses[i];
    tasks_[i]->fill_status(status);
    if (status.target_type == "none" && dynamic_cast<const PoseTaskCommon *>(tasks_[i].get())) {
      status.target_type = "pose";
    }
  }
}

const std::vector<std::shared_ptr<TaskBase>> & TaskManager::tasks() const
{
  return tasks_;
}

void TaskManager::reset()
{
  for (auto & task : tasks_) {
    task->reset();
  }
}

std::map<std::string, rclcpp::Parameter> TaskManager::parameters_for_task(const std::string & task_id) const
{
  std::map<std::string, rclcpp::Parameter> result;
  const std::string prefix = "tasks." + task_id;
  const auto listed = parameters_interface_->list_parameters({prefix}, 10);
  for (const auto & full_name : listed.names) {
    rclcpp::Parameter parameter;
    if (!parameters_interface_->get_parameter(full_name, parameter)) {
      continue;
    }
    const std::string expected_prefix = prefix + ".";
    if (full_name.rfind(expected_prefix, 0) != 0) {
      continue;
    }
    const std::string short_name = full_name.substr(expected_prefix.size());
    result.emplace(short_name, parameter);
  }
  return result;
}

}  // namespace task_priority_kinematic_control
