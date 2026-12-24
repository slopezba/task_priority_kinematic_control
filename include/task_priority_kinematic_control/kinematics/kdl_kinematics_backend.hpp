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

  // Only used on isolated planning snapshots. A values pass caches the FK
  // prefixes needed to materialize Jacobians if the trial is accepted.
  void prepare_planning_knots(size_t count, bool jacobians_for_values);
  void update_planning_knot(size_t knot, const WholeBodyState &, bool linearize);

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
    std::vector<int> joint_indices;
    size_t cache_index = 0;
  };

  struct PlanningFrame
  {
    FrameState result;
    std::vector<KDL::Frame> joint_prefixes;
    uint64_t pose_version = 0, jacobian_version = 0;
  };
  struct PlanningKnot
  {
    WholeBodyState state;
    Eigen::Isometry3d base;
    std::vector<PlanningFrame> frames;
    uint64_t version = 0;
  };
  const FrameState * planning_frame(const std::string & frame) const;
  bool matches_planning_state(const WholeBodyState &) const;
  void planning_jacobian(PlanningFrame &, const ChainData *, const PlanningKnot &) const;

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

  // The chain of most frames is the chain of another frame plus one segment, so a single
  // pass over the tree places them all.
  struct TreeFrame
  {
    int parent = -1;  // -1: starts at the base frame
    KDL::Segment segment;  // The added segment
    int joint = -1;  // Moving joint of the added segment, index in tree_joints_
    std::vector<int> joints;  // Moving joints between the base and the frame
    bool standalone = false;  // Not an extension of another frame: evaluated on its own
    KDL::Frame from_base;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  };
  struct TreeJoint
  {
    int position = -1;  // Index in WholeBodyState::joint_positions
    bool revolute = false;
    bool prismatic = false;
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();  // World
    Eigen::Vector3d axis = Eigen::Vector3d::Zero();    // World
  };
  void build_tree();
  // A null chain is the base frame.
  void write_frame_state(const ChainData * chain, FrameState & out) const;

  WholeBodyModel model_;
  rclcpp::Logger logger_ = rclcpp::get_logger("KDLKinematicsBackend");
  WholeBodyState last_state_;
  KDL::Tree tree_;
  std::vector<JointMetadata> joint_metadata_;
  std::unordered_map<std::string, ChainData> chains_;
  std::unordered_map<std::string, std::string> joint_child_frames_;
  std::vector<TreeFrame> tree_frames_;
  std::vector<TreeJoint> tree_joints_;
  Eigen::Isometry3d base_pose_ = Eigen::Isometry3d::Identity();
  bool updated_ = false;
  std::vector<CollisionCapsule> collision_capsules_;
  mutable std::vector<PlanningKnot> planning_knots_;
  size_t planning_index_ = 0;
  bool planning_ = false, planning_linearize_ = true, jacobians_for_values_ = false;
  Eigen::MatrixXd planning_zero_;
};

}  // namespace task_priority_kinematic_control
