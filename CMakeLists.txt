cmake_minimum_required(VERSION 3.8)
project(task_priority_kinematic_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(control_msgs REQUIRED)
find_package(controller_interface REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(osqp_vendor REQUIRED)
find_package(osqp REQUIRED)
find_package(moveit_core REQUIRED)
find_package(srdfdom REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(Threads REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(interactive_markers REQUIRED)
find_package(kdl_parser REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sura_msgs REQUIRED)
find_package(sura_manipulation_actions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(urdf REQUIRED)
find_package(visualization_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ControllerOutput.msg"
  "msg/TaskState.msg"
  "msg/TaskStatus.msg"
  "msg/TaskGainUpdate.msg"
  "msg/HierarchyState.msg"
  "msg/SolverDiagnostics.msg"
  "msg/FacingTarget.msg"
  "srv/SetTaskEnabled.srv"
  "srv/SetTaskDisabled.srv"
  "srv/SetSolverConfig.srv"
  "srv/SetTaskGains.srv"
  "srv/SetTaskJointActivation.srv"
  "srv/ReorderTasks.srv"
  "srv/ListTasks.srv"
  "srv/SwitchBackend.srv"
  DEPENDENCIES std_msgs geometry_msgs
)

set(core_target ${PROJECT_NAME}_core)

add_library(${core_target} SHARED
  src/core/whole_body_model.cpp
  src/core/hierarchy_solver.cpp
  src/geometry/capsule_geometry.cpp
  src/geometry/plane_geometry.cpp
  src/core/capsule_observer.cpp
  src/core/stabilize_limits_markers.cpp
  src/core/frame_pose_limits_markers.cpp
  src/core/frame_position_norm_markers.cpp
  src/core/frame_orientation_norm_markers.cpp
  src/core/arm_manipulability_markers.cpp
  src/core/stpik_snapshot.cpp
  src/core/local_prediction.cpp
  src/core/recovery_diagnostics.cpp
  src/core/disturbance.cpp
  src/core/disturbance_io.cpp
  src/core/progress_reference.cpp
  src/core/exploration_strategy.cpp
  src/core/stpik_check.cpp
  src/core/initial_posture.cpp
  src/core/nominal_trajectory.cpp
  src/core/posture_action.cpp
  src/core/stpik_check_io.cpp
  src/core/task_manager.cpp
  src/core/cartesian_trajectory_coordinator.cpp
  src/core/task_priority_controller.cpp
  src/core/runtime_node.cpp
  src/kinematics/kdl_kinematics_backend.cpp
  src/kinematics/pinocchio_kinematics_backend.cpp
  src/tasks/task_base.cpp
  src/tasks/controlled_offset.cpp
  src/tasks/pose_task_common.cpp
  src/tasks/end_effector_position_task.cpp
  src/tasks/end_effector_orientation_task.cpp
  src/tasks/end_effector_pose_task.cpp
  src/tasks/end_effectors_relative_pose_task.cpp
  src/tasks/facing_task_common.cpp
  src/tasks/end_effectors_facing_task.cpp
  src/tasks/facing_tasks.cpp
  src/tasks/end_effector_plan_relative_pose_task.cpp
  src/tasks/frame_pose_task.cpp
  src/tasks/frame_pose_limits_task.cpp
  src/tasks/frame_position_norm_limits_task.cpp
  src/tasks/frame_orientation_norm_limits_task.cpp
  src/tasks/joint_nominal_task.cpp
  src/tasks/robot_nominal_task.cpp
  src/tasks/arm_manipulability_task.cpp
  src/tasks/joint_trajectory_task.cpp
  src/tasks/base_pose_trajectory_task.cpp
  src/tasks/joint_limits_task.cpp
  src/tasks/stabilize_limits_task.cpp
  src/tasks/base_yaw_task.cpp
  src/tasks/self_collision_avoidance_task.cpp
)

target_compile_features(${core_target} PUBLIC cxx_std_17)

set_target_properties(${core_target} PROPERTIES OUTPUT_NAME ${PROJECT_NAME})

target_include_directories(${core_target} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(${core_target}
  Eigen3::Eigen
  Threads::Threads
  osqp::osqp
)

ament_target_dependencies(${core_target}
  srdfdom
  moveit_core
  controller_interface
  ament_index_cpp
  control_msgs
  geometry_msgs
  hardware_interface
  kdl_parser
  pluginlib
  rclcpp
  rclcpp_action
  realtime_tools
  sensor_msgs
  std_msgs
  std_srvs
  sura_msgs
  sura_manipulation_actions
  tf2_ros
  trajectory_msgs
  visualization_msgs
  urdf
)

rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(${core_target} ${cpp_typesupport_target})

add_executable(task_priority_runtime src/main.cpp)
target_link_libraries(task_priority_runtime ${core_target})
ament_target_dependencies(task_priority_runtime rclcpp)

add_executable(task_priority_target_markers src/task_priority_target_markers.cpp)
ament_target_dependencies(task_priority_target_markers
  geometry_msgs
  interactive_markers
  rclcpp
  visualization_msgs
)

pluginlib_export_plugin_description_file(controller_interface task_priority_kinematic_control_plugins.xml)
pluginlib_export_plugin_description_file(task_priority_kinematic_control task_priority_kinematic_control_core_plugins.xml)

install(
  TARGETS ${core_target}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(
  TARGETS task_priority_runtime task_priority_target_markers
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

install(
  FILES
    task_priority_kinematic_control_plugins.xml
    task_priority_kinematic_control_core_plugins.xml
  DESTINATION share/${PROJECT_NAME}
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  osqp_vendor
  osqp
  moveit_core
  srdfdom
  Eigen3
  Threads
  controller_interface
  ament_index_cpp
  control_msgs
  geometry_msgs
  hardware_interface
  interactive_markers
  kdl_parser
  pluginlib
  rclcpp
  rclcpp_action
  realtime_tools
  sensor_msgs
  std_msgs
  std_srvs
  sura_msgs
  sura_manipulation_actions
  tf2_ros
  trajectory_msgs
  urdf
  visualization_msgs
  rosidl_default_runtime
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_stpik_check test/test_stpik_check.cpp)
  if(TARGET test_stpik_check)
    target_link_libraries(test_stpik_check ${core_target})
    ament_target_dependencies(test_stpik_check rclcpp sura_manipulation_actions)
  endif()

  ament_add_gtest(test_local_prediction test/test_local_prediction.cpp)
  if(TARGET test_local_prediction)
    target_link_libraries(test_local_prediction ${core_target})
    ament_target_dependencies(test_local_prediction rclcpp sura_manipulation_actions)
  endif()

  foreach(collision_test IN ITEMS capsule_geometry plane_geometry self_collision_avoidance_task capsule_visualization joint_limits_markers stabilize_limits_markers)
    ament_add_gtest(test_${collision_test} test/test_${collision_test}.cpp)
    if(TARGET test_${collision_test})
      target_link_libraries(test_${collision_test} ${core_target})
      ament_target_dependencies(test_${collision_test} rclcpp visualization_msgs)
    endif()
  endforeach()


  ament_add_gtest(test_pose_feedforward test/test_pose_feedforward.cpp)
  if(TARGET test_pose_feedforward)
    target_link_libraries(test_pose_feedforward ${core_target})
    ament_target_dependencies(test_pose_feedforward rclcpp tf2_ros)
  endif()

  ament_add_gtest(test_pose_offset test/test_pose_offset.cpp)
  if(TARGET test_pose_offset)
    target_link_libraries(test_pose_offset ${core_target})
    ament_target_dependencies(test_pose_offset rclcpp tf2_ros std_msgs)
  endif()

  ament_add_gtest(test_controller_interfaces test/test_controller_interfaces.cpp)
  if(TARGET test_controller_interfaces)
    target_link_libraries(test_controller_interfaces ${core_target})
    ament_target_dependencies(test_controller_interfaces rclcpp)
  endif()

  ament_add_gtest(test_hierarchy_solver test/test_hierarchy_solver.cpp)
  if(TARGET test_hierarchy_solver)
    target_link_libraries(test_hierarchy_solver ${core_target})
    ament_target_dependencies(test_hierarchy_solver rclcpp)
  endif()

  ament_add_gtest(test_joint_trajectory_task test/test_joint_trajectory_task.cpp)
  if(TARGET test_joint_trajectory_task)
    target_link_libraries(test_joint_trajectory_task ${core_target})
    ament_target_dependencies(test_joint_trajectory_task rclcpp)
  endif()

  ament_add_gtest(test_base_pose_trajectory_task test/test_base_pose_trajectory_task.cpp)
  if(TARGET test_base_pose_trajectory_task)
    target_link_libraries(test_base_pose_trajectory_task ${core_target})
    ament_target_dependencies(test_base_pose_trajectory_task rclcpp sura_manipulation_actions)
  endif()

  ament_add_gtest(test_cartesian_trajectory_coordinator test/test_cartesian_trajectory_coordinator.cpp)
  if(TARGET test_cartesian_trajectory_coordinator)
    target_link_libraries(test_cartesian_trajectory_coordinator ${core_target})
    ament_target_dependencies(test_cartesian_trajectory_coordinator rclcpp sura_manipulation_actions)
  endif()

  ament_add_gtest(test_robot_nominal test/test_robot_nominal.cpp TIMEOUT 300)
  if(TARGET test_robot_nominal)
    target_link_libraries(test_robot_nominal ${core_target})
    ament_target_dependencies(test_robot_nominal rclcpp sura_manipulation_actions)
  endif()

  ament_add_gtest(test_joint_nominal_task test/test_joint_nominal_task.cpp)
  if(TARGET test_joint_nominal_task)
    target_link_libraries(test_joint_nominal_task ${core_target})
    ament_target_dependencies(test_joint_nominal_task rclcpp)
  endif()

  ament_add_gtest(test_arm_manipulability_task test/test_arm_manipulability_task.cpp)
  if(TARGET test_arm_manipulability_task)
    target_link_libraries(test_arm_manipulability_task ${core_target})
    ament_target_dependencies(test_arm_manipulability_task rclcpp visualization_msgs)
  endif()

  ament_add_gtest(test_joint_limits_task test/test_joint_limits_task.cpp)
  if(TARGET test_joint_limits_task)
    target_link_libraries(test_joint_limits_task ${core_target})
    ament_target_dependencies(test_joint_limits_task rclcpp)
  endif()

  ament_add_gtest(test_stabilize_limits_task test/test_stabilize_limits_task.cpp)
  if(TARGET test_stabilize_limits_task)
    target_link_libraries(test_stabilize_limits_task ${core_target})
    ament_target_dependencies(test_stabilize_limits_task rclcpp)
  endif()

  ament_add_gtest(test_frame_pose_limits_task test/test_frame_pose_limits_task.cpp)
  if(TARGET test_frame_pose_limits_task)
    target_link_libraries(test_frame_pose_limits_task ${core_target})
    ament_target_dependencies(test_frame_pose_limits_task rclcpp)
  endif()

  foreach(norm_test IN ITEMS frame_position_norm_limits_task frame_orientation_norm_limits_task)
    ament_add_gtest(test_${norm_test} test/test_${norm_test}.cpp)
    if(TARGET test_${norm_test})
      target_link_libraries(test_${norm_test} ${core_target})
      ament_target_dependencies(test_${norm_test} rclcpp visualization_msgs)
    endif()
  endforeach()

  ament_add_gtest(test_end_effectors_relative_pose_task test/test_end_effectors_relative_pose_task.cpp)
  if(TARGET test_end_effectors_relative_pose_task)
    target_link_libraries(test_end_effectors_relative_pose_task ${core_target})
    ament_target_dependencies(test_end_effectors_relative_pose_task rclcpp)
  endif()

  ament_add_gtest(test_end_effectors_facing_task
    test/test_end_effectors_facing_task.cpp test/test_facing_offset_io.cpp)
  if(TARGET test_end_effectors_facing_task)
    target_link_libraries(test_end_effectors_facing_task ${core_target})
    ament_target_dependencies(test_end_effectors_facing_task rclcpp tf2_ros std_msgs)
  endif()

  ament_add_gtest(test_facing_tasks test/test_facing_tasks.cpp)
  if(TARGET test_facing_tasks)
    target_link_libraries(test_facing_tasks ${core_target})
    ament_target_dependencies(test_facing_tasks rclcpp)
  endif()

  ament_add_gtest(test_end_effector_plan_relative_pose_task test/test_end_effector_plan_relative_pose_task.cpp)
  if(TARGET test_end_effector_plan_relative_pose_task)
    target_link_libraries(test_end_effector_plan_relative_pose_task ${core_target})
    ament_target_dependencies(test_end_effector_plan_relative_pose_task rclcpp)
  endif()
endif()

ament_package()
