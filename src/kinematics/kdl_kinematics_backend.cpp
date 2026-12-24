#include "task_priority_kinematic_control/kinematics/kdl_kinematics_backend.hpp"

#include <kdl_parser/kdl_parser.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>
#include <urdf/model.h>

#include <algorithm>
#include <sstream>

namespace task_priority_kinematic_control
{

namespace
{

std::string describe_chain(const KDL::Chain & chain)
{
  std::ostringstream stream;
  for (unsigned int i = 0; i < chain.getNrOfSegments(); ++i) {
    if (i > 0) {
      stream << " -> ";
    }
    const auto & segment = chain.getSegment(i);
    stream << segment.getName();
    const auto & joint = segment.getJoint();
    if (joint.getType() != KDL::Joint::None) {
      stream << "[" << joint.getName() << "]";
    }
  }
  return stream.str();
}

Eigen::Isometry3d base_pose_from_state(const WholeBodyState & state)
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = state.base_position;
  const Eigen::AngleAxisd roll(state.base_rpy.x(), Eigen::Vector3d::UnitX());
  const Eigen::AngleAxisd pitch(state.base_rpy.y(), Eigen::Vector3d::UnitY());
  const Eigen::AngleAxisd yaw(state.base_rpy.z(), Eigen::Vector3d::UnitZ());
  pose.linear() = (yaw * pitch * roll).toRotationMatrix();
  return pose;
}

Eigen::Vector3d to_eigen(const KDL::Vector & vector)
{
  return Eigen::Vector3d(vector.x(), vector.y(), vector.z());
}

bool is_revolute(KDL::Joint::JointType joint_type)
{
  switch (joint_type) {
    case KDL::Joint::RotAxis:
    case KDL::Joint::RotX:
    case KDL::Joint::RotY:
    case KDL::Joint::RotZ:
      return true;
    default:
      return false;
  }
}

bool is_prismatic(KDL::Joint::JointType joint_type)
{
  switch (joint_type) {
    case KDL::Joint::TransAxis:
    case KDL::Joint::TransX:
    case KDL::Joint::TransY:
    case KDL::Joint::TransZ:
      return true;
    default:
      return false;
  }
}

}  // namespace

void KDLKinematicsBackend::configure(
  const WholeBodyModel & model,
  const std::string & robot_description,
  const rclcpp::Logger & logger)
{
  model_ = model;
  logger_ = logger;
  urdf::Model urdf;
  if (!urdf.initString(robot_description) || !kdl_parser::treeFromUrdfModel(urdf, tree_)) {
    throw std::runtime_error("Failed to parse robot_description into a KDL tree");
  }
  joint_metadata_.clear();
  for (const auto & name : model.all_joint_names()) {
    auto & metadata = joint_metadata_.emplace_back();
    const auto joint = urdf.getJoint(name);
    if (!joint) {continue;}
    metadata.prismatic = joint->type == urdf::Joint::PRISMATIC;
    metadata.continuous = joint->type == urdf::Joint::CONTINUOUS;
    if (joint->limits) {
      if (metadata.prismatic || joint->type == urdf::Joint::REVOLUTE) {
        metadata.lower = joint->limits->lower;
        metadata.upper = joint->limits->upper;
      }
      metadata.velocity = joint->limits->velocity;
    }
  }
  // Collision geometry is configured manually by the task, never extracted from meshes.
  collision_capsules_.clear();

  planning_ = false;
  planning_knots_.clear();
  chains_.clear();
  joint_child_frames_.clear();
  for (const auto & entry : tree_.getSegments()) {
    const std::string & frame_id = entry.first;
    const auto & joint = GetTreeElementSegment(entry.second).getJoint();
    if (joint.getType() != KDL::Joint::None) {
      joint_child_frames_.emplace(joint.getName(), frame_id);
    }
    if (frame_id == model_.base_frame()) {
      continue;
    }
    try {
      auto chain = build_chain_data(tree_, model_.base_frame(), frame_id);
      chain.cache_index = chains_.size() + 1;
      for (const auto & joint : chain.joint_names) {chain.joint_indices.push_back(model_.joint_index(joint));}
      chains_.emplace(frame_id, std::move(chain));
    } catch (const std::exception &) {
      continue;
    }
  }
  build_tree();
  const auto log_arm_chain = [this](const char * arm, const std::string & tip) {
      const auto chain = chains_.find(tip);
      if (chain == chains_.end()) {
        throw std::invalid_argument(
                std::string("No KDL chain for the ") + arm + " arm from '" +
                model_.base_frame() + "' to '" + tip + "'");
      }
      RCLCPP_INFO(
        logger_, "KDL %s chain (%s -> %s): %s", arm, model_.base_frame().c_str(),
        tip.c_str(), describe_chain(chain->second.chain).c_str());
    };
  log_arm_chain("left", model_.left_tip_frame());
  if (model_.has_right_arm()) {
    log_arm_chain("right", model_.right_tip_frame());
  }
}

void KDLKinematicsBackend::build_tree()
{
  updated_ = false;
  tree_joints_.clear();
  std::vector<const std::string *> names(chains_.size());
  std::vector<const ChainData *> chains(chains_.size());
  for (const auto & [name, chain] : chains_) {
    names[chain.cache_index - 1] = &name;
    chains[chain.cache_index - 1] = &chain;
  }
  // Shortest chains first, so that every frame comes after the one it extends.
  std::vector<size_t> order(chains.size());
  for (size_t i = 0; i < order.size(); ++i) {order[i] = i;}
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      const auto na = chains[a]->chain.getNrOfSegments(), nb = chains[b]->chain.getNrOfSegments();
      return na != nb ? na < nb : a < b;
    });
  tree_frames_.clear();
  tree_frames_.reserve(chains.size());
  std::unordered_map<std::string, int> position;
  const auto segments = tree_.getSegments();
  for (const size_t index : order) {
    TreeFrame frame;
    const auto & chain = chains[index]->chain;
    const auto count = chain.getNrOfSegments();
    const auto element = segments.find(*names[index]);
    const std::string parent = element == segments.end() || element->second.parent == segments.end() ?
      std::string{} : GetTreeElementParent(element->second)->first;
    const auto found = position.find(parent);
    const bool extends_base = parent == model_.base_frame() && count == 1;
    const bool extends_frame = found != position.end() && !tree_frames_[found->second].standalone &&
      chains_.at(parent).chain.getNrOfSegments() + 1 == count;
    if (count > 0 && chain.getSegment(count - 1).getName() == *names[index] && (extends_base || extends_frame)) {
      if (extends_frame) {
        frame.parent = found->second;
        frame.joints = tree_frames_[found->second].joints;
      }
      frame.segment = chain.getSegment(count - 1);
      const auto & joint = frame.segment.getJoint();
      if (joint.getType() != KDL::Joint::None) {
        TreeJoint added;
        added.position = chains[index]->joint_indices.back();
        added.revolute = is_revolute(joint.getType());
        added.prismatic = is_prismatic(joint.getType());
        frame.joint = static_cast<int>(tree_joints_.size());
        tree_joints_.push_back(added);
        frame.joints.push_back(frame.joint);
      }
    } else {
      frame.standalone = true;
    }
    position.emplace(*names[index], static_cast<int>(tree_frames_.size()));
    tree_frames_.push_back(std::move(frame));
  }
  // From here on a chain names its frame by position in this order.
  for (auto & [name, chain] : chains_) {chain.cache_index = static_cast<size_t>(position.at(name)) + 1;}
}

void KDLKinematicsBackend::update(const WholeBodyState & state)
{
  planning_ = false;
  last_state_ = state;
  base_pose_ = base_pose_from_state(state);
  for (auto & frame : tree_frames_) {
    if (frame.standalone) {continue;}
    const KDL::Frame root = frame.parent < 0 ? KDL::Frame::Identity() :
      tree_frames_[static_cast<size_t>(frame.parent)].from_base;
    const auto & segment = frame.segment;
    double value = 0.0;
    if (frame.joint >= 0) {
      auto & joint = tree_joints_[static_cast<size_t>(frame.joint)];
      if (joint.position >= 0 && joint.position < state.joint_positions.size()) {
        value = state.joint_positions(joint.position);
      }
      const Eigen::Isometry3d base_to_root = to_isometry(root);
      joint.origin = state.base_position + base_pose_.linear() *
        (base_to_root * to_eigen(segment.getJoint().JointOrigin()));
      joint.axis = base_pose_.linear() *
        (base_to_root.linear() * to_eigen(segment.getJoint().JointAxis())).normalized();
    }
    frame.from_base = root * segment.pose(value);
    frame.pose = base_pose_ * to_isometry(frame.from_base);
  }
  updated_ = true;
}

// Jacobians are only built for the frames somebody asks for, straight into the output.
void KDLKinematicsBackend::write_frame_state(const ChainData * chain, FrameState & out) const
{
  const TreeFrame * frame = chain ? &tree_frames_[chain->cache_index - 1] : nullptr;
  if (frame && frame->standalone) {
    out = compute_chain_frame_state({}, *chain, last_state_);
    return;
  }
  out.pose = frame ? frame->pose : base_pose_;
  out.jacobian.setZero(6, static_cast<Eigen::Index>(model_.total_dofs()));
  const Eigen::Vector3d tip = out.pose.translation();
  const Eigen::Vector3d arm = tip - last_state_.base_position;
  const auto & axes = model_.active_base_dofs();
  for (size_t i = 0; i < axes.size(); ++i) {
    const int dof = axes[i];
    if (dof < 0 || dof > 5) {continue;}
    auto column = out.jacobian.col(static_cast<Eigen::Index>(i));
    column(dof) = 1.0;
    if (frame && dof >= 3) {column.head<3>() = Eigen::Vector3d::Unit(dof - 3).cross(arm);}
  }
  if (!frame) {return;}
  for (const int index : frame->joints) {
    const auto & joint = tree_joints_[static_cast<size_t>(index)];
    if (joint.position < 0) {continue;}
    auto column = out.jacobian.col(static_cast<Eigen::Index>(model_.base_dofs()) + joint.position);
    if (joint.revolute) {
      column.head<3>() = joint.axis.cross(tip - joint.origin);
      column.tail<3>() = joint.axis;
    } else if (joint.prismatic) {
      column.head<3>() = joint.axis;
    }
  }
}

void KDLKinematicsBackend::prepare_planning_knots(size_t count, bool jacobians_for_values)
{
  jacobians_for_values_ = jacobians_for_values;
  planning_zero_.setZero(6, model_.total_dofs());
  planning_knots_.resize(count);
  for (auto & knot : planning_knots_) {
    knot.frames.resize(chains_.size() + 1);
    for (auto & frame : knot.frames) {frame.result.jacobian = planning_zero_;}
    for (const auto & [name, chain] : chains_) {
      knot.frames[chain.cache_index].joint_prefixes.resize(chain.joint_indices.size());
    }
  }
}

bool KDLKinematicsBackend::matches_planning_state(const WholeBodyState & state) const
{
  if (!planning_) {return false;}
  const auto & knot = planning_knots_[planning_index_];
  return knot.version && knot.state.base_position == state.base_position &&
    knot.state.base_rpy == state.base_rpy &&
    knot.state.joint_positions.size() == state.joint_positions.size() &&
    knot.state.joint_positions == state.joint_positions;
}

void KDLKinematicsBackend::update_planning_knot(size_t index, const WholeBodyState & state, bool linearize)
{
  planning_index_ = index;
  planning_ = true;
  planning_linearize_ = linearize || jacobians_for_values_;
  if (matches_planning_state(state)) {return;}
  auto & knot = planning_knots_[index];
  knot.state = state;
  knot.base = base_pose_from_state(state);
  ++knot.version;
}

const FrameState * KDLKinematicsBackend::planning_frame(const std::string & name) const
{
  auto & knot = planning_knots_[planning_index_];
  const ChainData * chain = nullptr;
  if (name != model_.base_frame()) {
    const auto it = chains_.find(name);
    if (it == chains_.end()) {return nullptr;}
    chain = &it->second;
  }
  auto & cache = knot.frames[chain ? chain->cache_index : 0];
  if (cache.pose_version != knot.version) {
    KDL::Frame local = KDL::Frame::Identity();
    if (chain) {
      size_t joint = 0;
      for (unsigned int i = 0; i < chain->chain.getNrOfSegments(); ++i) {
        const auto & segment = chain->chain.getSegment(i);
        double value = 0.0;
        if (segment.getJoint().getType() != KDL::Joint::None) {
          cache.joint_prefixes[joint] = local;
          const auto index = chain->joint_indices[joint++];
          if (index >= 0 && index < knot.state.joint_positions.size()) {value = knot.state.joint_positions(index);}
        }
        local = local * segment.pose(value);
      }
    }
    cache.result.pose = knot.base * to_isometry(local);
    cache.pose_version = knot.version;
  }
  if (planning_linearize_ && cache.jacobian_version != knot.version) {
    planning_jacobian(cache, chain, knot);
    cache.jacobian_version = knot.version;
  }
  return &cache.result;
}

void KDLKinematicsBackend::planning_jacobian(
  PlanningFrame & frame, const ChainData * chain, const PlanningKnot & knot) const
{
  auto & jacobian = frame.result.jacobian;
  jacobian.setZero();
  const Eigen::Vector3d displacement = frame.result.pose.translation() - knot.state.base_position;
  Eigen::Matrix<double, 6, 6> base;
  base.setIdentity();
  base.topRightCorner<3, 3>() = -skew(displacement);
  const auto & axes = model_.active_base_dofs();
  for (size_t i = 0; i < axes.size(); ++i) {jacobian.col(i) = base.col(axes[i]);}
  if (!chain) {return;}
  size_t index = 0;
  for (unsigned int i = 0; i < chain->chain.getNrOfSegments(); ++i) {
    const auto & joint = chain->chain.getSegment(i).getJoint();
    if (joint.getType() == KDL::Joint::None) {continue;}
    const auto & prefix = frame.joint_prefixes[index];
    const int column = chain->joint_indices[index++];
    if (column < 0) {continue;}
    auto j = jacobian.col(model_.base_dofs() + column);
    const auto transform = knot.base * to_isometry(prefix);
    const Eigen::Vector3d axis = transform.rotation() * to_eigen(joint.JointAxis()).normalized();
    if (is_revolute(joint.getType())) {
      j.head<3>() = axis.cross(frame.result.pose.translation() - transform * to_eigen(joint.JointOrigin()));
      j.tail<3>() = axis;
    } else if (is_prismatic(joint.getType())) {
      j.head<3>() = axis;
    }
  }
}

FrameState KDLKinematicsBackend::get_frame_state(const std::string & frame_id) const
{
  if (planning_) {
    FrameState out;
    if (read_frame_state(frame_id, out)) {return out;}
    throw std::runtime_error("Requested frame is not available in the KDL model: " + frame_id);
  }
  FrameState out;
  if (!read_frame_state(frame_id, out)) {
    throw std::runtime_error("Requested frame is not available in the KDL backend cache: " + frame_id);
  }
  return out;
}

bool KDLKinematicsBackend::read_frame_state(const std::string & frame_id, FrameState & out) const
{
  if (planning_) {
    const auto * frame = planning_frame(frame_id);
    if (!frame) {return false;}
    out.pose = frame->pose;
    out.jacobian = planning_linearize_ ? frame->jacobian : planning_zero_;
    return true;
  }
  if (!updated_) {return false;}
  if (frame_id == model_.base_frame()) {write_frame_state(nullptr, out); return true;}
  const auto it = chains_.find(frame_id);
  if (it == chains_.end()) {return false;}
  write_frame_state(&it->second, out);
  return true;
}

bool KDLKinematicsBackend::frame_joint_dependencies(
  const std::string & frame, std::vector<size_t> & joint_indices) const
{
  joint_indices.clear();
  if (frame == model_.base_frame()) {return true;}
  const auto it = chains_.find(frame);
  if (it == chains_.end()) {return false;}
  for (const auto & joint : it->second.joint_names) {
    const int index = model_.joint_index(joint);
    if (index >= 0) {joint_indices.push_back(static_cast<size_t>(index));}
  }
  return true;
}

bool KDLKinematicsBackend::joint_child_frame(
  const std::string & joint_name, std::string & frame_out) const
{
  const auto it = joint_child_frames_.find(joint_name);
  if (it == joint_child_frames_.end()) {frame_out.clear(); return false;}
  frame_out = it->second;
  return true;
}

std::shared_ptr<KinematicsBackend> KDLKinematicsBackend::clone() const
{
  return std::make_shared<KDLKinematicsBackend>(*this);
}

FrameState KDLKinematicsBackend::compute_frame_state(
  const WholeBodyState & state,
  const std::string & frame_id) const
{
  if (matches_planning_state(state)) {return get_frame_state(frame_id);}
  if (frame_id == model_.base_frame()) {
    FrameState base_state;
    base_state.pose = base_pose_from_state(state);
    base_state.jacobian = Eigen::MatrixXd::Zero(6, model_.total_dofs());
    Eigen::Matrix<double, 6, 6> base_jacobian = Eigen::Matrix<double, 6, 6>::Zero();
    base_jacobian.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity();
    base_jacobian.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity();
    for (size_t i = 0; i < model_.active_base_dofs().size(); ++i) {
      const int dof = model_.active_base_dofs()[i];
      if (dof >= 0 && dof < 6) {
        base_state.jacobian.col(static_cast<Eigen::Index>(i)) = base_jacobian.col(dof);
      }
    }
    return base_state;
  }
  const auto it = chains_.find(frame_id);
  if (it == chains_.end()) {
    throw std::runtime_error("Requested frame is not available in the KDL backend model: " + frame_id);
  }
  return compute_chain_frame_state(frame_id, it->second, state);
}

Eigen::Isometry3d KDLKinematicsBackend::get_relative_transform(
  const std::string & from_frame,
  const std::string & to_frame) const
{
  const auto from = get_frame_state(from_frame).pose;
  const auto to = get_frame_state(to_frame).pose;
  return from.inverse() * to;
}

std::string KDLKinematicsBackend::name() const
{
  return "kdl";
}

const std::vector<CollisionCapsule> & KDLKinematicsBackend::collision_capsules() const
{
  return collision_capsules_;
}

Eigen::Isometry3d KDLKinematicsBackend::to_isometry(const KDL::Frame & frame)
{
  Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      out.linear()(row, col) = frame.M(row, col);
    }
    out.translation()(row) = frame.p(row);
  }
  return out;
}

KDLKinematicsBackend::ChainData KDLKinematicsBackend::build_chain_data(
  const KDL::Tree & tree,
  const std::string & base_frame,
  const std::string & tip_frame) const
{
  ChainData data;
  if (!tree.getChain(base_frame, tip_frame, data.chain)) {
    throw std::runtime_error("Failed to extract KDL chain from " + base_frame + " to " + tip_frame);
  }
  for (unsigned int i = 0; i < data.chain.getNrOfSegments(); ++i) {
    const auto & joint = data.chain.getSegment(i).getJoint();
    if (joint.getType() != KDL::Joint::None) {
      data.joint_names.push_back(joint.getName());
    }
  }
  return data;
}

Eigen::VectorXd KDLKinematicsBackend::q_for_chain(
  const ChainData & chain,
  const WholeBodyState & state) const
{
  Eigen::VectorXd q = Eigen::VectorXd::Zero(chain.joint_names.size());
  for (size_t i = 0; i < chain.joint_names.size(); ++i) {
    const int joint_idx = model_.joint_index(chain.joint_names[i]);
    if (joint_idx >= 0 && joint_idx < state.joint_positions.size()) {
      q(static_cast<Eigen::Index>(i)) = state.joint_positions(joint_idx);
    }
  }
  return q;
}

FrameState KDLKinematicsBackend::compute_chain_frame_state(
  const std::string &,
  const ChainData & chain,
  const WholeBodyState & state) const
{
  FrameState frame_state;
  const Eigen::VectorXd q = q_for_chain(chain, state);

  KDL::Frame base_to_tip_kdl = KDL::Frame::Identity();
  std::vector<Eigen::Vector3d> joint_origins;
  std::vector<Eigen::Vector3d> joint_axes;
  std::vector<KDL::Joint::JointType> joint_types;
  joint_origins.reserve(chain.joint_names.size());
  joint_axes.reserve(chain.joint_names.size());
  joint_types.reserve(chain.joint_names.size());

  size_t q_index = 0;
  for (unsigned int segment_index = 0; segment_index < chain.chain.getNrOfSegments(); ++segment_index) {
    const auto & segment = chain.chain.getSegment(segment_index);
    const auto & joint = segment.getJoint();
    double q_value = 0.0;

    if (joint.getType() != KDL::Joint::None) {
      if (q_index < static_cast<size_t>(q.size())) {
        q_value = q(static_cast<Eigen::Index>(q_index));
      }

      const Eigen::Isometry3d base_to_segment_root = to_isometry(base_to_tip_kdl);
      const Eigen::Vector3d joint_origin =
        base_to_segment_root * to_eigen(joint.JointOrigin());
      const Eigen::Vector3d joint_axis =
        (base_to_segment_root.rotation() * to_eigen(joint.JointAxis())).normalized();
      joint_origins.push_back(joint_origin);
      joint_axes.push_back(joint_axis);
      joint_types.push_back(joint.getType());
      ++q_index;
    }

    base_to_tip_kdl = base_to_tip_kdl * segment.pose(q_value);
  }

  const Eigen::Isometry3d base_to_tip = to_isometry(base_to_tip_kdl);
  const Eigen::Isometry3d world_to_base = base_pose_from_state(state);
  frame_state.pose = world_to_base * base_to_tip;

  frame_state.jacobian = Eigen::MatrixXd::Zero(6, model_.total_dofs());
  const Eigen::Vector3d p = frame_state.pose.translation() - state.base_position;
  Eigen::Matrix<double, 6, 6> base_jacobian = Eigen::Matrix<double, 6, 6>::Zero();
  base_jacobian.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity();
  base_jacobian.topRightCorner<3, 3>() = -skew(p);
  base_jacobian.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity();

  for (size_t i = 0; i < model_.active_base_dofs().size(); ++i) {
    const int dof = model_.active_base_dofs()[i];
    if (dof >= 0 && dof < 6) {
      frame_state.jacobian.col(static_cast<Eigen::Index>(i)) = base_jacobian.col(dof);
    }
  }

  for (size_t chain_col = 0; chain_col < chain.joint_names.size(); ++chain_col) {
    const int joint_idx = model_.joint_index(chain.joint_names[chain_col]);
    if (joint_idx < 0) {
      continue;
    }
    const Eigen::Index model_col =
      static_cast<Eigen::Index>(model_.base_dofs() + static_cast<size_t>(joint_idx));
    if (model_col < frame_state.jacobian.cols() &&
      chain_col < joint_origins.size() &&
      chain_col < joint_axes.size() &&
      chain_col < joint_types.size())
    {
      const Eigen::Vector3d world_axis = world_to_base.rotation() * joint_axes[chain_col];
      const Eigen::Vector3d world_joint_origin =
        state.base_position + world_to_base.rotation() * joint_origins[chain_col];
      if (is_revolute(joint_types[chain_col])) {
        frame_state.jacobian.col(model_col).head<3>() =
          world_axis.cross(frame_state.pose.translation() - world_joint_origin);
        frame_state.jacobian.col(model_col).tail<3>() = world_axis;
      } else if (is_prismatic(joint_types[chain_col])) {
        frame_state.jacobian.col(model_col).head<3>() = world_axis;
      }
    }
  }
  return frame_state;
}

}  // namespace task_priority_kinematic_control

PLUGINLIB_EXPORT_CLASS(
  task_priority_kinematic_control::KDLKinematicsBackend,
  task_priority_kinematic_control::KinematicsBackend)
