#pragma once

#include "sura_manipulation_actions/facing_geometry.hpp"
#include "sura_manipulation_actions/msg/facing_reference.hpp"
#include "task_priority_kinematic_control/msg/facing_target.hpp"
#include "task_priority_kinematic_control/tasks/controlled_offset.hpp"
#include "task_priority_kinematic_control/tasks/task_base.hpp"

#include <chrono>
#include <ostream>

namespace task_priority_kinematic_control
{

// Plugins derived from FacingTaskCommon (they take use_left_offset / use_right_offset).
inline bool is_facing_plugin(const std::string & plugin)
{
  return plugin == "task_priority_kinematic_control/EndEffectorsFacingTask" ||
         plugin == "task_priority_kinematic_control/FacingPointingTask" ||
         plugin == "task_priority_kinematic_control/FacingRollTask" ||
         plugin == "task_priority_kinematic_control/FacingDistanceTask";
}

// Common part of every task that makes two end effectors face each other: the frames and
// their controlled offsets, the facing target / streamed reference (goal axes, pointing
// reference, roll, distance), the expiring feedforward and the measured-target captures.
// Subclasses only build their rows from the full facing geometry (facing_geometry.hpp):
//   0-1 left pointing, 2-3 right pointing, 4 roll, 5 distance.
//
// After configure, reset or being enabled a task that needs a target stays inactive until it
// receives a FacingTarget or a FacingReference.
class FacingTaskCommon : public TaskBaseCommon
{
  friend class StpikTaskAccess;

public:
  void configure(
    const std::string & id,
    const std::string & plugin_name,
    const std::map<std::string, rclcpp::Parameter> & parameters,
    const TaskContext & context) override;

  TaskComputation update(
    const WholeBodyState & state,
    const KinematicsBackend & backend) override
  {TaskComputation out; update_into(state, backend, out); return out;}
  void update_into(
    const WholeBodyState & state, const KinematicsBackend & backend, TaskComputation & out) override;

  bool set_facing_target(const msg::FacingTarget & target, std::string & message);
  bool set_facing_reference(
    const sura_manipulation_actions::msg::FacingReference & reference, std::string & message);
  struct ReferenceCommand
  {
    sura_manipulation_actions::facing::PureAxis left_goal, right_goal;
    sura_manipulation_actions::facing::Reference reference;
    sura_manipulation_actions::facing::ReferenceRate rate;
  };
  // positive_distance: reject a distance <= 0 (tasks that measure the euclidean distance).
  static bool validate_facing_reference(
    const sura_manipulation_actions::msg::FacingReference & reference,
    ReferenceCommand & command, std::string & message, bool positive_distance = true);
  bool accepts_facing_reference(std::chrono::steady_clock::time_point received) const
  {return received > reference_cutoff_;}
  void apply_facing_reference(
    const ReferenceCommand & command, std::chrono::steady_clock::time_point received);
  bool set_enabled(bool enabled) override;
  void reset() override;
  const std::string & left_frame() const {return left_frame_;}
  const std::string & right_frame() const {return right_frame_;}
  enum class Side {Left, Right};
  ControlledOffset & offset(Side side) {return side == Side::Left ? left_offset_ : right_offset_;}
  const ControlledOffset & offset(Side side) const
  {return side == Side::Left ? left_offset_ : right_offset_;}
  bool set_offset_option(const std::string & field, const rclcpp::Parameter & parameter,
    std::string & message);
  // A requested but unavailable controlled point has no frame state.
  bool side_state(const KinematicsBackend & backend, Side side, FrameState & state,
    std::string & message) const;
  FrameState side_state(const KinematicsBackend & backend, Side side) const;
  double min_distance() const {return min_distance_;}
  // False when a target distance <= 0 is meaningless (euclidean distance).
  virtual bool requires_positive_distance() const {return false;}
  virtual bool tracks_pointing() const {return false;}
  virtual bool tracks_distance() const {return false;}
  virtual bool independent_guard() const {return false;}
  void fill_status(msg::TaskStatus & status) const override;
  void fill_target(std::vector<double> & target) const override;
  // Keeps the pointing axes and captures the measured roll and distance as the new target.
  void capture_measured_target(const KinematicsBackend & backend);

  struct Measurement
  {
    bool valid = false;           // false for an unavailable offset or an undefined distance
    double distance = 0.0;
    bool roll_valid = false;      // false when a roll reference is (almost) parallel to d
    double roll = 0.0;
  };
  Measurement measure(const KinematicsBackend & backend) const;

  // Returns false (and fills message) if axis is not a pure signed axis.
  static bool pure_axis_index(
    const Eigen::Vector3d & axis, int & index, double & sign, std::string & message);

  // Internal state that changes the commanded velocity (STPIK snapshot key).
  virtual void append_state(std::ostream & out, bool streamed = false) const;

protected:
  // Reads the subclass parameters; called at the end of configure.
  virtual void configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters) = 0;
  // Fills the rows of an enabled task whose sides and jacobians are valid. The rows in out are
  // those of the previous cycle: write every one of them, or leave them empty with inactive().
  virtual void compute(const FrameState & left, const FrameState & right, TaskComputation & out) = 0;
  // A task that does not need a target (e.g. a distance limit) is active right away.
  virtual bool needs_target() const {return true;}
  // Measured distance used for captures. Default: euclidean, undefined below min_distance.
  virtual bool measured_distance(const FrameState & left, const FrameState & right,
    double & distance) const;
  // Clears the set-based latches (frame unavailable, disabled, reset).
  virtual void clear_latches() {}
  static void inactive(TaskComputation & out, const char * message)
  {
    out.active = false;
    out.status_message = message;
    out.clear_rows();
  }

  Measurement measure(const FrameState & left, const FrameState & right) const;
  // Full facing rows for the current reference. The roll error is zero when the roll is
  // undefined or captured on this call; pending roll captures are resolved here.
  sura_manipulation_actions::facing::Rows evaluate_rows(
    const FrameState & left, const FrameState & right);
  // Resolves a pending distance capture with the measured value; returns true if captured.
  bool resolve_distance_capture(double measured);
  // Current feedforward rows (zero once expired); the roll entry is zero if the roll is undefined.
  Eigen::Matrix<double, 6, 1> feedforward(bool roll_valid);
  // Reads a gain vector of `size` values (default `fallback`); an empty vector keeps the default.
  static Eigen::VectorXd gain_values(const std::vector<double> & values, size_t size, double fallback);
  sura_manipulation_actions::facing::Reference reference() const;
  // World-frame left pointing reference axis.
  Eigen::Vector3d left_axis_world(const FrameState & left) const
  {return left.pose.rotation() * left_reference_axis_;}

  ControlledOffset left_offset_, right_offset_;
  std::string left_frame_;
  std::string right_frame_;
  sura_manipulation_actions::facing::PureAxis left_goal_;
  sura_manipulation_actions::facing::PureAxis right_goal_;
  // Current pointing reference, equal to the goal axes unless a reference is streamed.
  Eigen::Vector3d left_reference_axis_ = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d right_reference_axis_ = Eigen::Vector3d::UnitZ();
  Eigen::Matrix<double, 6, 1> feedforward_ = Eigen::Matrix<double, 6, 1>::Zero();
  std::chrono::steady_clock::time_point feedforward_time_;
  // Pending references must arrive after the last activation, reset or target change.
  std::chrono::steady_clock::time_point reference_cutoff_;
  double feedforward_timeout_ = 0.5;
  double target_roll_ = 0.0;
  double target_distance_ = 0.0;
  bool capture_roll_pending_ = true;
  bool capture_distance_pending_ = true;
  bool awaiting_target_ = true;
  double min_distance_ = 0.02;
  // Last measured values, only for status reporting.
  double measured_roll_ = 0.0;
  double measured_distance_ = 0.0;

private:
  void compute_update(const KinematicsBackend & backend, TaskComputation & computation);
  void clear_computation_status();
  void capture_roll_distance(const Measurement & measured);
  void restore_goal_reference();
  FrameState left_state_, right_state_;  // Reused every cycle
  bool last_active_ = false;
  std::string last_status_message_;
  std::vector<double> last_error_;
  std::vector<double> last_command_;
};

}  // namespace task_priority_kinematic_control
