#pragma once

#include "task_priority_kinematic_control/core/set_band.hpp"
#include "task_priority_kinematic_control/tasks/facing_task_common.hpp"

namespace task_priority_kinematic_control
{

// Split facing tasks. Each one is `mode: equality` (tracks the facing target) or
// `mode: set_based` (only acts outside a band, with hysteresis; fixed rows that stay zero
// while inactive). All share FacingTaskCommon: frames, offsets, FacingTarget/FacingReference.
enum class FacingMode {Equality, SetBased};

// Pointing: 4 rows, left axis towards the right EE (0-1) and right axis towards the left EE (2-3).
// Set-based: the angle of each EE axis to the line stays below the band; activates at
// activate_at and brings the angle back to hold_at.
class FacingPointingTask : public FacingTaskCommon
{
  friend class StpikTaskAccess;

public:
  bool set_gain(const std::vector<double> & gain, std::string & message) override;
  void append_state(std::ostream & out, bool streamed = false) const override;
  FacingMode mode() const {return mode_;}
  bool tracks_pointing() const override
  {return mode_ == FacingMode::Equality && (gains_.array() > 0.0).all();}

protected:
  void configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters) override;
  void compute(const FrameState & left, const FrameState & right, TaskComputation & out) override;
  void clear_latches() override {left_band_.clear(); right_band_.clear(); angles_valid_ = false;}

private:
  FacingMode mode_ = FacingMode::Equality;
  Eigen::Vector4d gains_ = Eigen::Vector4d::Constant(0.5);
  SetBand left_band_, right_band_;
  Eigen::Vector2d angles_ = Eigen::Vector2d::Zero();
  Eigen::Matrix<double, 2, Eigen::Dynamic> angle_jacobian_;
  bool angles_valid_ = false;
  double max_velocity_ = 0.3;
};

// Relative roll around the line: 1 row. It is only active while both pointing axes are
// aligned with the line (opens below align_activate, closes above align_release) and the
// roll is defined. Set-based: two-sided band on the roll error around the target.
class FacingRollTask : public FacingTaskCommon
{
  friend class StpikTaskAccess;

public:
  bool set_gain(const std::vector<double> & gain, std::string & message) override;
  void append_state(std::ostream & out, bool streamed = false) const override;
  FacingMode mode() const {return mode_;}
  bool aligned() const {return aligned_;}
  double align_activate() const {return align_activate_;}
  const SetBand & band() const {return band_;}

protected:
  void configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters) override;
  void compute(const FrameState & left, const FrameState & right, TaskComputation & out) override;
  void clear_latches() override {band_.clear(); aligned_ = false; last_roll_error_ = 0.0;}

private:
  FacingMode mode_ = FacingMode::Equality;
  double gain_ = 0.5;
  double align_activate_ = 0.349065850398866;  // 20 deg
  double align_release_ = 0.436332312998582;   // 25 deg
  bool aligned_ = false;
  double last_roll_error_ = 0.0;
  SetBand band_;
  double max_velocity_ = 0.3;
};

// Distance between both EE: 1 row.
//   measure: signed     s = (p_right - p_left) . a_left, a_left = left pointing axis (world).
//                        Equal to the distance while the right EE is in front of the left one,
//                        negative once it has gone through: a negative target keeps pushing.
//   measure: euclidean  r = ||p_right - p_left|| (undefined below min_distance).
// Set-based: upper band (e.g. a maximum absolute distance), active without a target.
class FacingDistanceTask : public FacingTaskCommon
{
  friend class StpikTaskAccess;

public:
  enum class Measure {Signed, Euclidean};
  bool set_gain(const std::vector<double> & gain, std::string & message) override;
  bool requires_positive_distance() const override
  {return measure_ == Measure::Euclidean && mode_ == FacingMode::Equality;}
  void append_state(std::ostream & out, bool streamed = false) const override;
  FacingMode mode() const {return mode_;}
  Measure measure_type() const {return measure_;}
  bool tracks_distance() const override {return mode_ == FacingMode::Equality && gain_ > 0.0;}
  bool independent_guard() const override
  {return mode_ == FacingMode::SetBased && measure_ == Measure::Euclidean;}
  const SetBand & band() const {return band_;}
  // Value and jacobian row of the selected measure; false if undefined.
  bool value(const FrameState & left, const FrameState & right, double & value,
    Eigen::RowVectorXd * jacobian = nullptr) const;

protected:
  void configure_rows(const std::map<std::string, rclcpp::Parameter> & parameters) override;
  void compute(const FrameState & left, const FrameState & right, TaskComputation & out) override;
  bool needs_target() const override {return mode_ == FacingMode::Equality;}
  bool measured_distance(const FrameState & left, const FrameState & right,
    double & distance) const override {return value(left, right, distance);}
  void clear_latches() override {band_.clear();}

private:
  Eigen::RowVectorXd row_;  // Reused every cycle
  FacingMode mode_ = FacingMode::Equality;
  Measure measure_ = Measure::Signed;
  double gain_ = 0.5;
  SetBand band_;
  double max_velocity_ = 0.1;
};

}  // namespace task_priority_kinematic_control
