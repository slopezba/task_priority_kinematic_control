#pragma once

#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"

namespace task_priority_kinematic_control
{

// Makes two end effectors face each other along the line that joins them, all rows in one task.
//
// Rows (fixed order, 6 DOF):
//   0-1  left_pointing_axis (left EE frame) aligned with +d (towards the right EE)
//   2-3  right_pointing_axis (right EE frame) aligned with -d (towards the left EE)
//   4    relative roll around d (left -> right) tracks roll_angle
//   5    distance between both EE tracks distance
// where d = (p_right - p_left) / ||p_right - p_left||.
//
// Goal pointing axes must be pure signed axes (+-x, +-y, +-z); a streamed FacingReference may
// move the pointing reference through any unit vector and adds an expiring feedforward.
// After configure, reset or being enabled the task stays inactive (it commands nothing)
// until it receives a FacingTarget or a FacingReference.
//
// The geometry is shared with the bimanual planner (facing_geometry.hpp).
// The zero of the roll uses a cyclic reference axis per goal axis: +-x -> +-y, +-y -> +-z, +-z -> +-x (same sign as the pointing axis).
// The roll is the signed angle around d from the left reference axis to the right one, both
// projected onto the plane orthogonal to d.
// The split tasks (FacingPointingTask, FacingRollTask, FacingDistanceTask) replace it.
class EndEffectorsFacingTask : public FacingTaskCommon
{
  friend class StpikTaskAccess;

public:
  bool set_gain(const std::vector<double> & gain, std::string & message) override;
  bool requires_positive_distance() const override {return true;}
  bool tracks_pointing() const override
  {return activation_.head<4>().all() && (gains_.head<4>().array() > 0.0).all();}
  bool tracks_distance() const override {return activation_(5) && gains_(5) > 0.0;}
  void append_state(std::ostream & out, bool streamed = false) const override;

protected:
  void configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters) override;
  void compute(const FrameState & left, const FrameState & right, TaskComputation & out) override;

private:
  Eigen::Matrix<double, 6, 1> gains_ = Eigen::Matrix<double, 6, 1>::Ones();
  Eigen::Matrix<bool, 6, 1> activation_ = Eigen::Matrix<bool, 6, 1>::Constant(true);
};

}  // namespace task_priority_kinematic_control
