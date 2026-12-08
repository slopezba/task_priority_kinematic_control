#pragma once

#include "task_priority_kinematic_control/kinematics/kinematics_backend.hpp"

#include <kdl/chain.hpp>
#include <kdl/tree.hpp>

#include <memory>
#include <unordered_map>

namespace task_priority_kinematic_control
{

class KDLKinematicsBackend : public KinematicsBackend
{
public:
  void configure(
    const WholeBodyModel & model,
    const std::string & robot_description,
    const rclcpp::Logger & logger) override;

  void update(const WholeBodyState & state) override;

  FrameState get_frame_state(const std::string & frame_id) const override;

  bool read_frame_state(const std::string & frame_id, FrameState & out) const override;

  bool frame_joint_dependencies(
    const std::string & frame, std::vector<size_t> & joint_indices) const override;

  bool joint_child_frame(const std::string & joint_name, std::string & frame_out) const override;

  const std::vector<JointMetadata> & joint_metadata() const override {return joint_metadata_;}

  std::shared_ptr<KinematicsBackend> clone() const override;

  FrameState compute_frame_state(
    const WholeBodyState & state,
    const std::string & frame_id) const override;

  Eigen::Isometry3d get_relative_transform(
    const std::string & from_frame,
    const std::string & to_frame) const override;

  const std::vector<CollisionCapsule> & collision_capsules() const override;

  std::string name() const override;

private:
  struct ChainData
  {
    KDL::Chain chain;
    std::vector<std::string> joint_names;
  };

  static Eigen::Isometry3d to_isometry(const KDL::Frame & frame);
  ChainData build_chain_data(
    const KDL::Tree & tree,
    const std::string & base_frame,
    const std::string & tip_frame) const;
  Eigen::VectorXd q_for_chain(const ChainData & chain, const WholeBodyState & state) const;
  FrameState compute_chain_frame_state(
    const std::string & frame_id,
    const ChainData & chain,
    const WholeBodyState & state) const;

  WholeBodyModel model_;
  rclcpp::Logger logger_ = rclcpp::get_logger("KDLKinematicsBackend");
  WholeBodyState last_state_;
  KDL::Tree tree_;
  std::vector<JointMetadata> joint_metadata_;
  std::unordered_map<std::string, ChainData> chains_;
  std::unordered_map<std::string, std::string> joint_child_frames_;
  std::unordered_map<std::string, FrameState> cached_frames_;
  std::vector<CollisionCapsule> collision_capsules_;
};

}  // namespace task_priority_kinematic_control
