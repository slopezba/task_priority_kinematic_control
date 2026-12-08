#pragma once

#include "task_priority_kinematic_control/core/common.hpp"
#include "task_priority_kinematic_control/core/whole_body_model.hpp"

#include <rclcpp/logger.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace task_priority_kinematic_control
{

struct JointMetadata
{
  bool prismatic = false;
  bool continuous = false;
  double lower = -std::numeric_limits<double>::infinity();
  double upper = std::numeric_limits<double>::infinity();
  double velocity = std::numeric_limits<double>::infinity();
};

class KinematicsBackend
{
public:
  virtual ~KinematicsBackend() = default;

  virtual void configure(
    const WholeBodyModel & model,
    const std::string & robot_description,
    const rclcpp::Logger & logger) = 0;

  virtual void update(const WholeBodyState & state) = 0;

  virtual FrameState get_frame_state(const std::string & frame_id) const = 0;

  // KDL overrides this to copy directly into an already sized output matrix.
  virtual bool read_frame_state(const std::string & frame_id, FrameState & out) const
  {
    try {out = get_frame_state(frame_id); return true;}
    catch (const std::exception &) {return false;}
  }

  // true certifies tree ancestors, indexed in WholeBodyModel::all_joint_names().
  // Base DoFs are excluded. Unsupported backends retain the full joint Jacobian.
  virtual bool frame_joint_dependencies(
    const std::string &, std::vector<size_t> & joint_indices) const
  {
    joint_indices.clear();
    return false;
  }

  // Configuration-time lookup; the child link origin locates the joint marker.
  virtual bool joint_child_frame(const std::string &, std::string & frame_out) const
  {
    frame_out.clear();
    return false;
  }

  // Cached model metadata in WholeBodyModel joint order, when provided by the backend.
  virtual const std::vector<JointMetadata> & joint_metadata() const
  {
    static const std::vector<JointMetadata> empty;
    return empty;
  }

  virtual std::shared_ptr<KinematicsBackend> clone() const
  {
    return nullptr;
  }

  virtual FrameState compute_frame_state(
    const WholeBodyState &,
    const std::string & frame_id) const
  {
    throw std::runtime_error("Backend cannot evaluate arbitrary frame state: " + frame_id);
  }

  virtual Eigen::Isometry3d get_relative_transform(
    const std::string & from_frame,
    const std::string & to_frame) const = 0;

  virtual const std::vector<CollisionCapsule> & collision_capsules() const = 0;

  virtual std::string name() const = 0;
};

using KinematicsBackendPtr = std::shared_ptr<KinematicsBackend>;

}  // namespace task_priority_kinematic_control
