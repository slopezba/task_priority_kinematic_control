#pragma once

#include <geometry_msgs/msg/pose.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <map>
#include <cstdint>
#include <string>
#include <vector>

namespace task_priority_kinematic_control
{

// How the hierarchy solver keeps the null space of the previous tasks. All of them span the same
// space and use the same rank tolerance.
enum class NullSpaceMethod
{
  kGramSchmidt,  // Projector, updated with a pivoted Gram-Schmidt of the projected Jacobian
  kQr,           // Projector, updated with a column-pivoted Householder QR
  kSvd,          // Projector, updated with a Jacobi SVD
  kBasis         // Orthonormal basis, which loses the directions that each task uses
};

enum class SolverMethod
{
  kDls,
  kPinv,
  kSvd
};

struct FrameState
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  Eigen::MatrixXd jacobian;
};

struct WholeBodyState
{
  // One ROS timestamp per host update; every trajectory samples this same clock.
  int64_t ros_time_ns = 0;
  bool ros_time_valid = false;
  Eigen::Vector3d base_position = Eigen::Vector3d::Zero();
  Eigen::Vector3d base_rpy = Eigen::Vector3d::Zero();
  Eigen::VectorXd joint_positions;
  Eigen::VectorXd joint_velocities;
  bool navigation_valid = false;
  bool joints_valid = false;
};

struct WholeBodyCommand
{
  Eigen::VectorXd generalized_velocity;
  Eigen::VectorXd base_velocity;
  Eigen::VectorXd left_arm_velocity;
  Eigen::VectorXd right_arm_velocity;
};

struct TaskComputation
{
  // Set-based tasks reserve rows for inactive constraints; these zeros are structural.
  bool structural_zero_rows = false;
  Eigen::MatrixXd jacobian;
  Eigen::VectorXd desired_velocity;
  Eigen::VectorXd error;
  Eigen::VectorXd feedforward;
  bool has_updated_target = false;
  geometry_msgs::msg::Pose updated_target;
  Eigen::Isometry3d frame_pose = Eigen::Isometry3d::Identity();
  bool active = false;
  bool stop_arm_motion = false;
  bool has_frame_pose = false;
  std::string frame_id;
  std::string status_message;

  // Default values for everything but the rows, whose storage is reused by the next ones.
  void restart()
  {
    structural_zero_rows = false;
    has_updated_target = false;
    updated_target = geometry_msgs::msg::Pose();
    frame_pose.setIdentity();
    active = stop_arm_motion = has_frame_pose = false;
    frame_id.clear();
    status_message.clear();
  }
  void clear_rows()
  {
    jacobian.resize(0, 0);
    desired_velocity.resize(0);
    error.resize(0);
    feedforward.resize(0);
  }
};

struct JointTrajectoryTaskStatus
{
  bool accepted = false;
  bool active = false;
  bool succeeded = false;
  bool canceled = false;
  bool timed_out = false;
  double final_error_norm = 0.0;
  std::string message;
};

struct CollisionCapsule
{
  std::string link_name;
  std::string parent_link_name;
  std::string source;
  Eigen::Vector3d local_a = Eigen::Vector3d::Zero();
  Eigen::Vector3d local_b = Eigen::Vector3d::Zero();
  double radius = 0.0;
};

inline Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d out = Eigen::Matrix3d::Zero();
  out(0, 1) = -v.z();
  out(0, 2) = v.y();
  out(1, 0) = v.z();
  out(1, 2) = -v.x();
  out(2, 0) = -v.y();
  out(2, 1) = v.x();
  return out;
}

}  // namespace task_priority_kinematic_control
