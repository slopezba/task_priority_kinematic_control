#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/pose.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "interactive_markers/interactive_marker_server.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "visualization_msgs/msg/interactive_marker.hpp"
#include "visualization_msgs/msg/interactive_marker_control.hpp"
#include "visualization_msgs/msg/interactive_marker_feedback.hpp"
#include "visualization_msgs/msg/marker.hpp"

namespace task_priority_kinematic_control
{
namespace
{

using PoseStamped = geometry_msgs::msg::PoseStamped;
using InteractiveMarker = visualization_msgs::msg::InteractiveMarker;
using InteractiveMarkerControl = visualization_msgs::msg::InteractiveMarkerControl;
using InteractiveMarkerFeedback = visualization_msgs::msg::InteractiveMarkerFeedback;
using Marker = visualization_msgs::msg::Marker;

struct Color
{
  float r;
  float g;
  float b;
  float a;
};

std::string strip_trailing_slash(std::string value)
{
  while (value.size() > 1 && value.back() == '/') {
    value.pop_back();
  }
  return value;
}

bool is_finite(const geometry_msgs::msg::Pose & pose)
{
  return
    std::isfinite(pose.position.x) &&
    std::isfinite(pose.position.y) &&
    std::isfinite(pose.position.z) &&
    std::isfinite(pose.orientation.x) &&
    std::isfinite(pose.orientation.y) &&
    std::isfinite(pose.orientation.z) &&
    std::isfinite(pose.orientation.w);
}

void normalize_quaternion(geometry_msgs::msg::Pose & pose)
{
  const double norm = std::sqrt(
    pose.orientation.x * pose.orientation.x +
    pose.orientation.y * pose.orientation.y +
    pose.orientation.z * pose.orientation.z +
    pose.orientation.w * pose.orientation.w);
  if (norm < 1e-9 || !std::isfinite(norm)) {
    pose.orientation.x = 0.0;
    pose.orientation.y = 0.0;
    pose.orientation.z = 0.0;
    pose.orientation.w = 1.0;
    return;
  }
  pose.orientation.x /= norm;
  pose.orientation.y /= norm;
  pose.orientation.z /= norm;
  pose.orientation.w /= norm;
}

bool poses_near(const geometry_msgs::msg::Pose & a, const geometry_msgs::msg::Pose & b)
{
  constexpr double kPositionEpsilon = 1e-6;
  constexpr double kOrientationEpsilon = 1e-6;
  return
    std::abs(a.position.x - b.position.x) < kPositionEpsilon &&
    std::abs(a.position.y - b.position.y) < kPositionEpsilon &&
    std::abs(a.position.z - b.position.z) < kPositionEpsilon &&
    std::abs(a.orientation.x - b.orientation.x) < kOrientationEpsilon &&
    std::abs(a.orientation.y - b.orientation.y) < kOrientationEpsilon &&
    std::abs(a.orientation.z - b.orientation.z) < kOrientationEpsilon &&
    std::abs(a.orientation.w - b.orientation.w) < kOrientationEpsilon;
}

Marker mesh_marker(
  const std::string & resource,
  const Color & color,
  double scale = 1.0,
  const geometry_msgs::msg::Pose & pose = geometry_msgs::msg::Pose())
{
  Marker marker;
  marker.type = Marker::MESH_RESOURCE;
  marker.mesh_resource = resource;
  marker.mesh_use_embedded_materials = false;
  marker.pose = pose;
  normalize_quaternion(marker.pose);
  marker.scale.x = scale;
  marker.scale.y = scale;
  marker.scale.z = scale;
  marker.color.r = color.r;
  marker.color.g = color.g;
  marker.color.b = color.b;
  marker.color.a = color.a;
  return marker;
}

Marker sphere_marker(const Color & color, double scale)
{
  Marker marker;
  marker.type = Marker::SPHERE;
  marker.pose.orientation.w = 1.0;
  marker.scale.x = scale;
  marker.scale.y = scale;
  marker.scale.z = scale;
  marker.color.r = color.r;
  marker.color.g = color.g;
  marker.color.b = color.b;
  marker.color.a = color.a;
  return marker;
}

geometry_msgs::msg::Quaternion quaternion_from_rpy(
  const double roll,
  const double pitch,
  const double yaw)
{
  const double cr = std::cos(roll * 0.5);
  const double sr = std::sin(roll * 0.5);
  const double cp = std::cos(pitch * 0.5);
  const double sp = std::sin(pitch * 0.5);
  const double cy = std::cos(yaw * 0.5);
  const double sy = std::sin(yaw * 0.5);

  geometry_msgs::msg::Quaternion quaternion;
  quaternion.w = cr * cp * cy + sr * sp * sy;
  quaternion.x = sr * cp * cy - cr * sp * sy;
  quaternion.y = cr * sp * cy + sr * cp * sy;
  quaternion.z = cr * cp * sy - sr * sp * cy;
  return quaternion;
}

constexpr size_t kPoseOffsetSize = 6;

geometry_msgs::msg::Pose mesh_pose_from_offset(
  const std::vector<double> & offsets, size_t index)
{
  const auto i = index * kPoseOffsetSize;
  geometry_msgs::msg::Pose pose;
  pose.position.x = offsets[i];
  pose.position.y = offsets[i + 1];
  pose.position.z = offsets[i + 2];
  pose.orientation = quaternion_from_rpy(offsets[i + 3], offsets[i + 4], offsets[i + 5]);
  return pose;
}

void validate_mesh_offsets(
  const std::string & parameter, const std::vector<double> & offsets, size_t count)
{
  if (offsets.size() != count * kPoseOffsetSize ||
    !std::all_of(offsets.begin(), offsets.end(), [](double value) {return std::isfinite(value);}))
  {
    throw std::invalid_argument(parameter + " must contain six finite xyz/rpy values per mesh");
  }
}

InteractiveMarkerControl visual_control(std::vector<Marker> markers)
{
  InteractiveMarkerControl control;
  control.always_visible = true;
  control.markers = std::move(markers);
  return control;
}

InteractiveMarkerControl axis_control(
  const std::string & name,
  uint8_t interaction_mode,
  double x,
  double y,
  double z)
{
  InteractiveMarkerControl control;
  control.name = name;
  control.orientation.w = 1.0;
  control.orientation.x = x;
  control.orientation.y = y;
  control.orientation.z = z;
  control.orientation_mode = InteractiveMarkerControl::FIXED;
  control.interaction_mode = interaction_mode;
  return control;
}

void add_6dof_controls(InteractiveMarker & marker)
{
  marker.controls.push_back(
    axis_control("move_x", InteractiveMarkerControl::MOVE_AXIS, 1.0, 0.0, 0.0));
  marker.controls.push_back(
    axis_control("move_y", InteractiveMarkerControl::MOVE_AXIS, 0.0, 0.0, 1.0));
  marker.controls.push_back(
    axis_control("move_z", InteractiveMarkerControl::MOVE_AXIS, 0.0, 1.0, 0.0));
  marker.controls.push_back(
    axis_control("rotate_roll", InteractiveMarkerControl::ROTATE_AXIS, 1.0, 0.0, 0.0));
  marker.controls.push_back(
    axis_control("rotate_pitch", InteractiveMarkerControl::ROTATE_AXIS, 0.0, 0.0, 1.0));
  marker.controls.push_back(
    axis_control("rotate_yaw", InteractiveMarkerControl::ROTATE_AXIS, 0.0, 1.0, 0.0));
}

rclcpp::QoS target_publisher_qos()
{
  return rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
}

}  // namespace

class TaskPriorityTargetMarkers : public rclcpp::Node
{
public:
  TaskPriorityTargetMarkers()
  : Node("task_priority_target_markers")
  {
    world_frame_ = declare_parameter<std::string>("world_frame", "world_ned");
    task_topic_prefix_ = strip_trailing_slash(
      declare_parameter<std::string>(
        "task_topic_prefix", "/cirtesub/alpha/controller/task_priority/tasks"));
    interactive_marker_namespace_ = strip_trailing_slash(
      declare_parameter<std::string>(
        "interactive_marker_namespace", ""));
    interactive_marker_suffix_ = strip_trailing_slash(
      declare_parameter<std::string>("interactive_marker_suffix", "interactive_marker"));
    target_task_ids_ = declare_parameter<std::vector<std::string>>(
      "target_task_ids", {"base_pose", "left_pose", "right_pose"});
    base_task_id_ = declare_parameter<std::string>("base_task_id", "base_pose");
    left_task_id_ = declare_parameter<std::string>("left_task_id", "left_pose");
    right_task_id_ = declare_parameter<std::string>("right_task_id", "right_pose");
    marker_scale_ = declare_parameter<double>("marker_scale", 0.45);
    base_marker_scale_ = declare_parameter<double>("base_marker_scale", 0.9);
    end_effector_marker_scale_ = declare_parameter<double>("end_effector_marker_scale", 0.35);
    base_visual_scale_ = declare_parameter<double>("base_visual_scale", 1.0);
    end_effector_visual_scale_ = declare_parameter<double>("end_effector_visual_scale", 1.0);
    fallback_sphere_scale_ = declare_parameter<double>("fallback_sphere_scale", 0.18);
    frame_visual_scale_ = declare_parameter<double>("frame_visual_scale", 0.12);
    configure_meshes();

    configure_tasks();
    RCLCPP_INFO(
      get_logger(),
      "Task priority target markers ready for %zu task namespaces",
      tasks_.size());
  }

private:
  void configure_meshes()
  {
    base_mesh_resource_ = declare_parameter<std::string>(
      "base_mesh_resource", "package://cirtesub_description/meshes/cirtesubdae.dae");
    const auto base_offset = declare_parameter<std::vector<double>>(
      "base_mesh_offset", {0.0, 0.0, 0.0, 0.0, -1.57, 0.0});
    validate_mesh_offsets("base_mesh_offset", base_offset, 1);
    base_mesh_pose_ = mesh_pose_from_offset(base_offset, 0);

    const std::vector<std::string> alpha_resources{
      "package://alpha_description/meshes/end_effectors/RS1-124.stl",
      "package://alpha_description/meshes/end_effectors/RS1-130.stl",
      "package://alpha_description/meshes/end_effectors/RS1-139.stl"};
    gripper_mesh_resources_ = declare_parameter<std::vector<std::string>>(
      "gripper_mesh_resources", alpha_resources);
    // Humble cannot infer the type of [] in a raw ROS parameter file.
    if (gripper_mesh_resources_ == std::vector<std::string>{""}) {
      gripper_mesh_resources_.clear();
    }
    std::vector<double> default_offsets;
    if (gripper_mesh_resources_ == alpha_resources) {
      default_offsets = {
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0155, 0.0069, 0.0, 0.0, 0.0,
        0.0, -0.0155, 0.0069, 0.0, 0.0, 0.0};
    }
    const auto offsets = declare_parameter<std::vector<double>>(
      "gripper_mesh_offsets", default_offsets);
    if (!offsets.empty()) {
      validate_mesh_offsets("gripper_mesh_offsets", offsets, gripper_mesh_resources_.size());
    }
    for (size_t i = 0; i < gripper_mesh_resources_.size(); ++i) {
      geometry_msgs::msg::Pose pose;
      pose.orientation.w = 1.0;
      gripper_mesh_poses_.push_back(offsets.empty() ? pose : mesh_pose_from_offset(offsets, i));
    }
  }

  struct TaskMarker
  {
    std::string task_id;
    std::string marker_name;
    std::string frame_id;
    std::string interactive_marker_namespace;
    PoseStamped last_target;
    bool has_target = false;
    rclcpp::Time last_target_stamp{0, 0, RCL_ROS_TIME};
    std::unique_ptr<interactive_markers::InteractiveMarkerServer> server;
    rclcpp::Publisher<PoseStamped>::SharedPtr publisher;
    rclcpp::Subscription<PoseStamped>::SharedPtr subscription;
    // The task controls an offset point (e.g. the zip-tie tip): draw a frame instead of the gripper.
    bool use_offset = false;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr offset_subscription;
  };

  void configure_tasks()
  {
    for (const auto & task_id : target_task_ids_) {
      if (task_id.empty()) {
        continue;
      }
      TaskMarker task;
      task.task_id = task_id;
      task.marker_name = task_id + "_target";
      task.frame_id = world_frame_;
      task.interactive_marker_namespace = interactive_marker_namespace_for_task(task_id);
      task.server = std::make_unique<interactive_markers::InteractiveMarkerServer>(
        task.interactive_marker_namespace,
        get_node_base_interface(),
        get_node_clock_interface(),
        get_node_logging_interface(),
        get_node_topics_interface(),
        get_node_services_interface());
      const std::string target_topic = task_topic_prefix_ + "/" + task_id + "/target";
      task.publisher = create_publisher<PoseStamped>(target_topic, target_publisher_qos());

      const auto inserted = tasks_.emplace(task_id, std::move(task));
      auto & stored_task = inserted.first->second;
      marker_to_task_[stored_task.marker_name] = task_id;
      stored_task.subscription = create_subscription<PoseStamped>(
        target_topic,
        rclcpp::SystemDefaultsQoS(),
        [this, task_id](const PoseStamped::SharedPtr msg)
        {
          handle_target(task_id, msg);
        });
      if (task_id == left_task_id_ || task_id == right_task_id_) {
        stored_task.offset_subscription = create_subscription<std_msgs::msg::Bool>(
          task_topic_prefix_ + "/" + task_id + "/use_offset",
          rclcpp::QoS(1).reliable().transient_local(),
          [this, task_id](const std_msgs::msg::Bool::SharedPtr msg)
          {
            handle_use_offset(task_id, msg->data);
          });
      }

      RCLCPP_INFO(
        get_logger(),
        "Watching task target '%s' on '%s'; marker namespace '%s'",
        task_id.c_str(),
        target_topic.c_str(),
        stored_task.interactive_marker_namespace.c_str());
    }
  }

  std::string interactive_marker_namespace_for_task(const std::string & task_id) const
  {
    if (interactive_marker_namespace_.empty()) {
      return task_topic_prefix_ + "/" + task_id + "/" + interactive_marker_suffix_;
    }

    constexpr char kTaskIdToken[] = "{task_id}";
    const auto token_position = interactive_marker_namespace_.find(kTaskIdToken);
    if (token_position != std::string::npos) {
      std::string resolved = interactive_marker_namespace_;
      resolved.replace(token_position, std::string(kTaskIdToken).size(), task_id);
      return strip_trailing_slash(resolved);
    }

    if (target_task_ids_.size() == 1) {
      return interactive_marker_namespace_;
    }

    return interactive_marker_namespace_ + "/" + task_id;
  }

  void handle_target(const std::string & task_id, const PoseStamped::SharedPtr msg)
  {
    if (!msg || !is_finite(msg->pose)) {
      return;
    }

    PoseStamped normalized = *msg;
    normalize_quaternion(normalized.pose);
    if (normalized.header.frame_id.empty()) {
      normalized.header.frame_id = world_frame_;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto task_it = tasks_.find(task_id);
    if (task_it == tasks_.end()) {
      return;
    }

    auto & task = task_it->second;
    const rclcpp::Time target_stamp(normalized.header.stamp);
    if (task.has_target && target_stamp < task.last_target_stamp) {
      RCLCPP_DEBUG(
        get_logger(),
        "Ignoring stale target for task '%s'",
        task_id.c_str());
      return;
    }

    const bool unchanged =
      task.has_target &&
      task.frame_id == normalized.header.frame_id &&
      poses_near(task.last_target.pose, normalized.pose);
    task.last_target = normalized;
    task.last_target_stamp = target_stamp;
    task.frame_id = normalized.header.frame_id;
    task.has_target = true;

    if (!unchanged) {
      rebuild_marker_locked(task);
    }
  }

  void handle_use_offset(const std::string & task_id, bool use_offset)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto task_it = tasks_.find(task_id);
    if (task_it == tasks_.end() || task_it->second.use_offset == use_offset) {
      return;
    }
    auto & task = task_it->second;
    task.use_offset = use_offset;
    if (task.has_target) {
      rebuild_marker_locked(task);
    }
  }

  void handle_feedback(const InteractiveMarkerFeedback::ConstSharedPtr & feedback)
  {
    if (!feedback || feedback->event_type != InteractiveMarkerFeedback::POSE_UPDATE) {
      return;
    }
    if (!is_finite(feedback->pose)) {
      return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto marker_it = marker_to_task_.find(feedback->marker_name);
    if (marker_it == marker_to_task_.end()) {
      return;
    }
    auto task_it = tasks_.find(marker_it->second);
    if (task_it == tasks_.end()) {
      return;
    }

    auto & task = task_it->second;
    PoseStamped target;
    target.header.stamp = now();
    target.header.frame_id = task.frame_id.empty() ? world_frame_ : task.frame_id;
    target.pose = feedback->pose;
    normalize_quaternion(target.pose);

    task.last_target = target;
    task.last_target_stamp = rclcpp::Time(target.header.stamp);
    task.has_target = true;
    if (task.server) {
      if (!task.server->setPose(task.marker_name, target.pose, target.header)) {
        RCLCPP_DEBUG(
          get_logger(),
          "Could not update interactive marker pose for task '%s'",
          task.task_id.c_str());
      }
      task.server->applyChanges();
    }
    task.publisher->publish(target);
  }

  void rebuild_marker_locked(TaskMarker & task)
  {
    if (!task.server || !task.has_target) {
      return;
    }

    task.server->clear();
    InteractiveMarker marker = build_marker(task);
    task.server->insert(
      marker,
      std::bind(&TaskPriorityTargetMarkers::handle_feedback, this, std::placeholders::_1));
    task.server->applyChanges();
  }

  InteractiveMarker build_marker(const TaskMarker & task) const
  {
    InteractiveMarker marker;
    marker.header.frame_id = task.frame_id.empty() ? world_frame_ : task.frame_id;
    marker.header.stamp = now();
    marker.name = task.marker_name;
    marker.description = task.task_id + " target";
    marker.scale = scale_for_task(task.task_id);
    marker.pose = task.last_target.pose;
    normalize_quaternion(marker.pose);

    if (task.task_id == base_task_id_) {
      add_base_visual(marker);
    } else if (task.task_id == left_task_id_) {
      if (task.use_offset) {add_frame_visual(marker);}
      else {add_gripper_visual(marker, Color{0.0F, 0.9F, 1.0F, 0.55F});}
    } else if (task.task_id == right_task_id_) {
      if (task.use_offset) {add_frame_visual(marker);}
      else {add_gripper_visual(marker, Color{0.2F, 1.0F, 0.35F, 0.55F});}
    } else {
      const Color color{1.0F, 1.0F, 1.0F, 0.65F};
      marker.controls.push_back(visual_control({
        sphere_marker(color, fallback_sphere_scale_)}));
    }

    add_6dof_controls(marker);
    return marker;
  }

  void add_base_visual(InteractiveMarker & marker) const
  {
    if (base_mesh_resource_.empty()) {
      add_frame_visual(marker);
      return;
    }
    const Color body_color{1.0F, 0.72F, 0.22F, 0.45F};
    marker.controls.push_back(visual_control({
      mesh_marker(base_mesh_resource_, body_color, base_visual_scale_, base_mesh_pose_)}));
  }

  // Axes of the controlled point (x red, y green, z blue) instead of the gripper meshes.
  void add_frame_visual(InteractiveMarker & marker) const
  {
    auto arrow = [this](const Color & color, double roll, double pitch, double yaw) {
      Marker m;
      m.type = Marker::ARROW;
      m.pose.orientation = quaternion_from_rpy(roll, pitch, yaw);
      m.scale.x = frame_visual_scale_;
      m.scale.y = frame_visual_scale_ * 0.08;
      m.scale.z = frame_visual_scale_ * 0.16;
      m.color.r = color.r;
      m.color.g = color.g;
      m.color.b = color.b;
      m.color.a = color.a;
      return m;
    };
    constexpr double kHalfPi = 1.5707963267948966;
    marker.controls.push_back(visual_control({
      arrow(Color{1.0F, 0.1F, 0.1F, 0.9F}, 0.0, 0.0, 0.0),
      arrow(Color{0.1F, 1.0F, 0.1F, 0.9F}, 0.0, 0.0, kHalfPi),
      arrow(Color{0.2F, 0.4F, 1.0F, 0.9F}, 0.0, -kHalfPi, 0.0)}));
  }

  void add_gripper_visual(InteractiveMarker & marker, const Color & color) const
  {
    if (gripper_mesh_resources_.empty()) {
      add_frame_visual(marker);
      return;
    }
    std::vector<Marker> meshes;
    meshes.reserve(gripper_mesh_resources_.size());
    for (size_t i = 0; i < gripper_mesh_resources_.size(); ++i) {
      meshes.push_back(mesh_marker(
        gripper_mesh_resources_[i], color, end_effector_visual_scale_, gripper_mesh_poses_[i]));
    }
    marker.controls.push_back(visual_control(std::move(meshes)));
  }

  double scale_for_task(const std::string & task_id) const
  {
    if (task_id == base_task_id_) {
      return base_marker_scale_;
    }
    if (task_id == left_task_id_ || task_id == right_task_id_) {
      return end_effector_marker_scale_;
    }
    return marker_scale_;
  }

  std::mutex mutex_;
  std::map<std::string, TaskMarker> tasks_;
  std::map<std::string, std::string> marker_to_task_;
  std::string world_frame_;
  std::string task_topic_prefix_;
  std::string interactive_marker_namespace_;
  std::string interactive_marker_suffix_;
  std::vector<std::string> target_task_ids_;
  std::string base_task_id_;
  std::string left_task_id_;
  std::string right_task_id_;
  std::string base_mesh_resource_;
  geometry_msgs::msg::Pose base_mesh_pose_;
  std::vector<std::string> gripper_mesh_resources_;
  std::vector<geometry_msgs::msg::Pose> gripper_mesh_poses_;
  double marker_scale_{0.45};
  double base_marker_scale_{0.9};
  double end_effector_marker_scale_{0.35};
  double base_visual_scale_{1.0};
  double end_effector_visual_scale_{1.0};
  double fallback_sphere_scale_{0.18};
  double frame_visual_scale_{0.12};
};

}  // namespace task_priority_kinematic_control

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<task_priority_kinematic_control::TaskPriorityTargetMarkers>());
  rclcpp::shutdown();
  return 0;
}
