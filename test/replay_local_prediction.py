#!/usr/bin/env python3
"""Replay measured Stonefish offsets against the STPIK controller model and record actual ROS timer intervals."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Transform, TwistStamped, Vector3
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from sura_manipulation_actions.action import CheckCartesianTrajectory as Check
from sura_manipulation_actions.msg import DisturbanceAnchor, DisturbanceResult, DisturbanceStatus
from sura_manipulation_actions.msg import FacingPathPoint, FacingReference, RobotNominalReference
from sura_manipulation_actions.srv import InjectDisturbance
from sura_msgs.msg import Navigator
from task_priority_kinematic_control.msg import TaskState
from trajectory_msgs.msg import JointTrajectoryPoint, MultiDOFJointTrajectoryPoint
import yaml


FACING_FOLLOWERS = ['Facing_pointing', 'Facing_roll', 'Facing_distance']
FACING_GUARDS = ['Facing_max_distance']


def summary(values):
    if not values:
        return None
    return dict(zip(('p50', 'p95', 'max'), np.percentile(values, [50, 95, 100]).tolist()))


def attach_facing_path(goal, left, right, minimum_distance):
    def position(pose):
        return np.array([pose.position.x, pose.position.y, pose.position.z])

    def vector(values):
        x, y, z = (float(value) for value in values)
        return Vector3(x=x, y=y, z=z)

    def rotation(pose):
        q = pose.orientation
        skew = np.array([[0., -q.z, q.y], [q.z, 0., -q.x], [-q.y, q.x, 0.]])
        return np.eye(3) + 2. * (q.w * skew + skew @ skew)

    delta = position(right) - position(left)
    distance = float(np.linalg.norm(delta))
    if distance < minimum_distance or distance <= 0.:
        raise RuntimeError('Initial tools are closer than the facing minimum distance')
    line = delta / distance
    left_rotation, right_rotation = rotation(left), rotation(right)
    # Both configured pure goal axes are +x. The cyclic roll reference is +y.
    a, b = left_rotation[:, 1], right_rotation[:, 1]
    roll_x = a @ b - (line @ a) * (line @ b)
    roll_y = line @ np.cross(a, b)
    roll = float(np.arctan2(roll_y, roll_x))
    reference = FacingReference(
        left_goal_axis=Vector3(x=1.), right_goal_axis=Vector3(x=1.),
        left_pointing_axis=vector(left_rotation.T @ line),
        right_pointing_axis=vector(-(right_rotation.T @ line)),
        roll_angle=roll, distance=distance)
    goal.task_id = FACING_FOLLOWERS[0]
    goal.facing_guard_tasks = FACING_GUARDS
    goal.facing_tasks = FACING_FOLLOWERS + FACING_GUARDS
    goal.facing_path.left_goal_axis = reference.left_goal_axis
    goal.facing_path.right_goal_axis = reference.right_goal_axis
    for progress in (0., 1.):
        goal.facing_path.points.append(FacingPathPoint(
            progress=progress, left_pointing_axis=reference.left_pointing_axis,
            right_pointing_axis=reference.right_pointing_axis, roll_angle=roll, distance=distance))
    goal.nominal_activation = [False] * 6 + [True] * len(goal.nominal_joints.joint_names)
    return reference


def replay_disturbance(node, ns, output, spin_until, goal, tip, facing, options):
    """Drive the same arm/anchor protocol with a stationary geometric reference."""
    controller = ns + '/task_priority_runtime'
    transport = ns + '/task_priority/check_cartesian_trajectory/disturbance'
    service = node.create_client(InjectDisturbance, controller + '/inject_disturbance')
    anchor_pub = node.create_publisher(DisturbanceAnchor, transport + '/anchor', 1)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    results, statuses = {}, {}
    node.create_subscription(DisturbanceStatus, transport + '/status',
                             lambda status: statuses.update({status.id: status}), qos)
    node.create_subscription(DisturbanceResult, controller + '/disturbance_result',
                             lambda result: results.update({result.id: result}), qos)
    spin_until(service.service_is_ready)
    request = InjectDisturbance.Request(
        mode=options.disturbance, tangent_norm=options.tangent_norm, normal_norm=options.normal_norm,
        duration=options.duration, trigger_progress=options.trigger_progress, seed=options.seed)
    response = service.call_async(request)
    spin_until(response.done)
    response = response.result()
    if not response.accepted:
        raise RuntimeError(response.message)
    spin_until(lambda: response.id in statuses)

    anchor = DisturbanceAnchor(id=response.id)
    anchor.position_scale = goal.prediction.position_scale
    anchor.angle_scale = goal.prediction.angle_scale
    anchor.fixed_base = facing is not None
    if facing is None:
        anchor.pose_task = goal.task_id
        anchor.pose_target = copy.deepcopy(tip)
    else:
        anchor.facing_tasks = FACING_FOLLOWERS
        anchor.facing_target = facing
        anchor.command.activation = goal.nominal_activation
    anchor.command.header.frame_id = goal.trajectory.header.frame_id
    anchor.command.joint_names = goal.nominal_joints.joint_names
    anchor.command.positions = goal.nominal_joints.points[0].positions
    anchor.command.velocities = [0.] * len(anchor.command.positions)
    anchor.command.base_pose.orientation.w = 1.
    anchor.nominal = copy.deepcopy(anchor.command)
    topics = ns + '/task_priority/tasks/'
    nominal_pub = node.create_publisher(RobotNominalReference, topics + 'robot_nominal/reference', 1)
    if facing is None:
        target_pub = node.create_publisher(PoseStamped, topics + goal.task_id + '/target', 1)
    else:
        facing_pubs = [node.create_publisher(FacingReference, topics + name + '/facing_reference', 1)
                       for name in FACING_FOLLOWERS]
    started = time.monotonic()
    frozen = False

    def send_anchor():
        nonlocal frozen
        anchor.command.header.stamp = node.get_clock().now().to_msg()
        nominal_pub.publish(anchor.command)
        if facing is None:
            target_pub.publish(PoseStamped(header=anchor.command.header, pose=anchor.pose_target))
        else:
            anchor.facing_target.header = anchor.command.header
            for pub in facing_pubs:
                pub.publish(anchor.facing_target)
        if response.id in results:
            return
        if not frozen:
            s = min(1., (time.monotonic() - started) / goal.trajectory.duration)
            if s < request.trigger_progress:
                return
            anchor.progress = max(0., request.trigger_progress) if request.trigger_progress >= 0. else s
            frozen = True
        anchor_pub.publish(anchor)

    node.create_timer(.02, send_anchor)
    spin_until(lambda: response.id in results, 35)
    result = results[response.id]
    report = {key: getattr(result, key) for key in (
        'id', 'mode', 'trigger_progress', 'infeasible', 'canceled', 'reason',
        'joint_names', 'tangent_norm', 'normal_norm', 'hierarchy_error_norm')}
    report['delta_joints'] = list(result.delta_joints)
    report['delta_base'] = list(result.delta_base)
    for key in ('tangent_norm', 'normal_norm', 'hierarchy_error_norm'):
        if not np.isfinite(report[key]):
            report[key] = None
    (output/'disturbance.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))
    return result


def run(output, directory, posture, options):
    root = Path(__file__).resolve().parent
    sample = options.sample or root / 'data/stonefish_zip_tie_sample.json'
    data = json.loads(sample.read_text())
    description = Path(get_package_share_directory('cirtesub_description'))
    urdf = subprocess.check_output(['xacro', str(description/'urdf/cirtesub_dual_alpha.urdf.xacro')], text=True)
    config = yaml.safe_load((root.parent/'config/task_priority_kinematic_control.yaml').read_text())
    params = config['task_priority_runtime']['ros__parameters']
    ns = '/local_prediction_replay_' + str(os.getpid())
    params.update(robot_description=urdf, navigator_topic=ns+'/navigation', joint_states_topic=ns+'/joints',
                  base_command_topic=ns+'/tick', left_arm_command_topic=ns+'/left_output',
                  right_arm_command_topic=ns+'/right_output')
    facing_run = options.profile == 'facing'
    params['tasks.right_pose.use_offset'] = not facing_run
    params['robot_description_source_node'] = ''
    if options.disturbance:
        params['disturbance.enabled'] = True
        params['disturbance.kinematic'] = True
        params['tasks.right_arm_nominal.enabled'] = False
        if facing_run:
            params['tasks.left_arm_nominal.enabled'] = False
            for task in FACING_FOLLOWERS + FACING_GUARDS:
                params['tasks.' + task + '.enabled'] = True
            for side in ('left', 'right'):
                params['tasks.' + side + '_pose.priority'] = 100.
                params['tasks.' + side + '_pose.gain'] = [0.] * 6
        else:
            params['tasks.left_pose.enabled'] = False
    config_file = Path(directory)/'runtime.yaml'
    config_file.write_text(yaml.safe_dump({'/**': {'ros__parameters': params}}))
    goal = Check.Goal()
    goal.task_id = 'right_pose'
    goal.tip_frame = data['frame']
    goal.trajectory.header.frame_id = params['world_frame']
    goal.trajectory.duration = 2.0
    goal.tolerance_orientation.w = 1.0
    goal.path_tolerance = [0.02]*3 + [0.3]*3
    goal.goal_tolerance = list(goal.path_tolerance)
    prediction = goal.prediction
    joints = JointState()
    names = params['left_arm_joints'] + params['right_arm_joints']
    model_joints = {joint.attrib['name'] for joint in ET.fromstring(urdf).findall('joint')}
    joints.name = [name for name in data['stonefish_joints'] if name in model_joints]
    joints.position = [float(data['stonefish_joints'][name]) for name in joints.name]
    # Match alpha_hardware's signed two-finger reduction to its single gripper coordinate.
    for side, finger in [('left','axis_a1L'), ('right','axis_a1R')]:
        prefix = 'cirtesub/alpha_' + side + '/'
        index = joints.name.index(prefix+'axis_a')
        joints.position[index] = (joints.position[index]-data['stonefish_joints'][prefix+finger]) / (2*51.0)
    if posture == 'nominal':
        for side in ('left','right'):
            ids = params[side+'_arm_joints']
            for name, value in zip(ids,params['tasks.'+side+'_arm_nominal.target']):
                joints.position[joints.name.index(name)] = value
    prediction.global_progress = [0., 1.]
    prediction.horizon = 0.2
    prediction.budget = 3.0
    goal.nominal_joints.joint_names = names
    goal.nominal_base.header.frame_id = params['world_frame']
    goal.nominal_base.joint_names = ['floating_base']
    for i in (0, 1):
        joint = JointTrajectoryPoint(positions=[joints.position[joints.name.index(n)] for n in names])
        joint.time_from_start.sec = 2*i
        base = MultiDOFJointTrajectoryPoint()
        pose = Transform()
        pose.rotation.w = 1.
        base.transforms = [pose]
        base.time_from_start = joint.time_from_start
        goal.nominal_base.points.append(base)
        goal.nominal_joints.points.append(joint)

    node = rclpy.create_node('replay', namespace=ns)
    state = {}
    ticks = []
    node.create_subscription(TaskState, ns+'/task_priority/tasks/right_pose/state',
                             lambda msg: state.update(tip=msg.frame_pose) if msg.active and msg.has_frame_pose else None, 10)
    if facing_run:
        node.create_subscription(TaskState, ns+'/task_priority/tasks/left_pose/state',
                                 lambda msg: state.update(left=msg.frame_pose)
                                 if msg.active and msg.has_frame_pose else None, 10)
    node.create_subscription(TwistStamped, ns+'/tick',
                             lambda m: ticks.append(m.header.stamp.sec + m.header.stamp.nanosec*1e-9), 100)
    client = ActionClient(node, Check, ns+'/task_priority/check_cartesian_trajectory')
    jpub = node.create_publisher(JointState, ns+'/joints', 10)
    npub = node.create_publisher(Navigator, ns+'/navigation', 10)
    opub = node.create_publisher(PoseStamped, ns+'/task_priority/tasks/right_pose/offset', 10)
    offset = PoseStamped()
    offset.header.frame_id = data['frame']

    def select_offset(i):
        sample = data['samples'][i]
        offset.pose.position.x, offset.pose.position.y, offset.pose.position.z = sample['xyz']
        q = offset.pose.orientation
        q.x,q.y,q.z,q.w = sample['xyzw']

    def publish():
        joints.header.stamp = offset.header.stamp = node.get_clock().now().to_msg()
        jpub.publish(joints)
        npub.publish(Navigator())
        opub.publish(offset)

    select_offset(0)
    node.create_timer(.02, publish)
    def spin_until(condition, timeout=10.0):
        end = time.monotonic()+timeout
        while not condition():
            if process.poll() is not None:
                raise RuntimeError('Task Priority runtime exited. Inspect runtime.log')
            if time.monotonic() > end:
                raise TimeoutError('Timed out waiting for runtime or action')
            rclpy.spin_once(node, timeout_sec=.02)

    with (output/'runtime.log').open('w') as log:
        process = subprocess.Popen(['ros2','run','task_priority_kinematic_control','task_priority_runtime',
                                    '--ros-args','-r','__ns:='+ns,'--params-file',str(config_file)],
                                   stdout=log, stderr=log, start_new_session=True)
        try:
            spin_until(lambda: 'tip' in state and (not facing_run or 'left' in state)
                       and client.server_is_ready(), 20)
            if options.disturbance:
                # A stationary path gives an invariant nominal while the replay progress clock advances.
                frozen_tip = copy.deepcopy(state['tip'])
                goal.trajectory.start_pose = goal.trajectory.target_pose = frozen_tip
                facing = attach_facing_path(goal, state['left'], frozen_tip,
                                            params['tasks.Facing_pointing.min_distance']) if facing_run else None
                result = replay_disturbance(node, ns, output, spin_until, goal, frozen_tip, facing, options)
                if not result.infeasible and not result.canceled:
                    prediction.start_progress = prediction.maximum_progress = result.trigger_progress
                    prediction.progress_rate_scale = 0.
                    prediction.explore = not options.no_explore
                    sent = client.send_goal_async(goal)
                    spin_until(sent.done)
                    handle = sent.result()
                    if not handle.accepted:
                        raise RuntimeError('Prediction action rejected')
                    future = handle.get_result_async()
                    spin_until(future.done, 15)
                    recovery = future.result().result
                    (output/'disturbance_recovery.json').write_text(json.dumps({
                        'code': recovery.code, 'reason': recovery.message, 'strategy': recovery.selected_strategy,
                        'configuration_error': recovery.configuration_error,
                    }, indent=2)+'\n')
                return
            spin_until(lambda: len(ticks) >= 25)
            idle_period = summary((1000*np.diff(ticks)).tolist())
            windows, compute = [], []
            with (output/'trials.csv').open('w') as trials, (output/'steps.csv').open('w') as steps:
                tw, sw = csv.writer(trials), csv.writer(steps)
                tw.writerow(['offset','moving','explore','outcome','feasible','recovered_at_horizon',
                             'configuration_error','candidate_count','planner_compute_ms','request_ms','reason'])
                sw.writerow(['offset','moving','explore','tau','s','confirmed_s','configuration_error','rank',
                             'clearance','active_constraints','ex','ey','ez','rx','ry','rz'])
                for moving in (False, True):
                    for index in range(len(data['samples'])):
                        select_offset(index)
                        count = len(ticks)
                        spin_until(lambda: len(ticks) >= count+3)
                        goal.trajectory.start_pose = copy.deepcopy(state['tip'])
                        goal.trajectory.target_pose = copy.deepcopy(state['tip'])
                        joint_base_end = goal.nominal_base.points[-1].transforms[0]
                        joint_base_end.translation.z = 0.015 if moving else 0.
                        goal.trajectory.target_pose.position.z += joint_base_end.translation.z
                        prediction.start_progress = prediction.maximum_progress = 0. if moving else .4
                        prediction.progress_rate_scale = float(moving)
                        for explore in (False, True):
                            prediction.explore = explore
                            started = time.monotonic()
                            request_start = time.time()
                            sent = client.send_goal_async(goal)
                            spin_until(sent.done)
                            handle = sent.result()
                            if not handle.accepted:
                                raise RuntimeError('Prediction action rejected')
                            future = handle.get_result_async()
                            spin_until(future.done, 15)
                            result = future.result().result
                            windows.append((request_start,time.time()))
                            compute.append(1000*result.compute_seconds)
                            feasible = result.outcome == result.SUCCESS
                            recovered = feasible and result.configuration_error <= prediction.recovery_threshold
                            tw.writerow([index,moving,explore,result.code,feasible,recovered,
                                         result.configuration_error,result.candidates,compute[-1],
                                         1000*(time.monotonic()-started),result.message])
                            for step in result.trace:
                                sw.writerow([index,moving,explore,step.elapsed,step.progress,step.confirmed_progress,
                                             step.configuration_error,step.hierarchy_rank,step.clearance,
                                             ' '.join(step.active_constraints),*step.cartesian_error])
            count = len(ticks)
            spin_until(lambda: len(ticks) >= count + 2)
            periods = [1000*(b-a) for a,b in zip(ticks,ticks[1:])
                       if any(start <= b and stop >= a for start,stop in windows)]
            stats = {'idle_runtime_period_ms': idle_period,'prediction_runtime_period_ms': summary(periods),
                     'prediction_compute_ms': summary(compute), 'requests':len(compute)}
            (output/'timing.json').write_text(json.dumps(stats,indent=2)+'\n')
            print(json.dumps(stats))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=8)
            node.destroy_node()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--posture', choices=['captured','nominal'], default='captured')
    parser.add_argument('--domain', type=int, default=186)
    parser.add_argument('--sample', type=Path, help='Use another capture in the Stonefish sample JSON format')
    parser.add_argument('--profile', choices=['cartesian', 'facing'], default='cartesian')
    parser.add_argument('--disturbance', choices=['in_manifold', 'off_manifold', 'combined'])
    parser.add_argument('--tangent-norm', type=float, default=0.)
    parser.add_argument('--normal-norm', type=float, default=0.)
    parser.add_argument('--duration', type=float, default=1.)
    parser.add_argument('--trigger-progress', type=float, default=-1.)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--no-explore', action='store_true', help='Use nominal prediction after injection')
    args = parser.parse_args()
    if args.profile == 'facing' and not args.disturbance:
        parser.error('--profile facing requires --disturbance')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['ROS_DOMAIN_ID'] = str(args.domain)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    rclpy.init()
    try:
        with tempfile.TemporaryDirectory() as directory:
            run(args.output, directory, args.posture, args)
    finally:
        rclpy.shutdown()
