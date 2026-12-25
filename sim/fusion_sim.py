#!/usr/bin/env python3
"""Closed-loop sentry fusion simulation: decision + navigation + 0x5A auto-aim core.

Uses the real sentry_decision node, mock Nav2, nav_spin_request, a simulated
gimbal/firmware plant, and autoaim_sim_node (real Planner/Target/Searcher from
the current sp_vision branch). No hardware, camera, OpenVINO or serial port is
used.

The plant can model either:
  * current firmware semantics: gimbal locked during tracking 2/4, USB gimbal
    rate limit 3 rad/s, fire/vision gimbal command not usable during spin; or
  * fused candidate: vision gimbal target accepted during spin, configurable
    gimbal relative rate limit, vision fire request accepted.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

# Set the isolated domain before importing rclpy / mock_nav2_sim.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument('--domain-id', default=os.environ.get('SENTRY_FUSION_DOMAIN_ID', '199'))
_pre.add_argument('--chassis-test-dir',
                  default='/home/whiper/ros_ws/chassis-observer/sentry_decision/test')
_known, _ = _pre.parse_known_args()
os.environ['ROS_LOCALHOST_ONLY'] = '1'
os.environ['ROS_DOMAIN_ID'] = str(_known.domain_id)
os.environ['SENTRY_SIM_DOMAIN_ID'] = str(_known.domain_id)
os.environ.setdefault('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp')
for _key in ('FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE',
             'ROS_DISCOVERY_SERVER', 'ROS_NAMESPACE'):
    os.environ.pop(_key, None)

sys.path.insert(0, str(Path(_known.chassis_test_dir)))
import rclpy
from geometry_msgs.msg import Twist  # noqa: F401 (keeps message types loaded)
from example_interfaces.msg import UInt8 as ExampleUInt8
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

import sim_decision_closed_loop as sdc
from mock_nav2_sim import MockNavSim


def wrap(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def stop_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=4.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


class FusionPlant(Node):
    """Simulated firmware + chassis spin + gimbal rate limit + fire gating."""

    def __init__(self, *, gimbal_max_rate=20.0, pitch_max_rate=20.0,
                 firmware_hold_in_spin=True, allow_gimbal_in_spin=False,
                 allow_fire=True, allow_fire_in_spin=False):
        super().__init__('fusion_plant')
        self.gimbal_max_rate = float(gimbal_max_rate)
        self.pitch_max_rate = float(pitch_max_rate)
        self.firmware_hold_in_spin = bool(firmware_hold_in_spin)
        self.allow_gimbal_in_spin = bool(allow_gimbal_in_spin)
        self.allow_fire = bool(allow_fire)
        self.allow_fire_in_spin = bool(allow_fire_in_spin)

        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.last_t = time.monotonic()
        self.chassis_yaw = 0.0
        self.rel_yaw = 0.0
        self.gimbal_yaw = 0.0
        self.gimbal_pitch = 0.0
        self.cmd_yaw = None
        self.cmd_pitch = None
        self.cmd_t = None
        self.cmd_fire = False
        self.cmd_fire_t = None
        self.fire_effective = False
        self.tracking = 2
        self.spin_rate = 0.0
        self.autoaim_enabled = False
        self.hold_active = False
        self.hold_yaw = 0.0
        self.hold_pitch = 0.0
        self.autoaim = {}
        self.records = []
        self.publish_count = 0
        self.gimbal_valid = False

        self.create_subscription(JointState, '/cmd_gimbal_joint', self.on_cmd_gimbal, 10)
        self.create_subscription(ExampleUInt8, '/cmd_shoot', self.on_cmd_shoot, 10)
        self.create_subscription(ExampleUInt8, '/cmd_mode_request', self.on_mode, 10)
        self.create_subscription(Float64MultiArray, '/chassis_observation', self.on_obs, 10)
        self.create_subscription(String, '/sim/autoaim_status', self.on_autoaim, 20)
        self.create_subscription(String, '/decision/state', self.on_decision, 10)
        self.create_subscription(Bool, '/decision/autoaim_enable', self.on_autoaim_enable, 10)

        self.joint_pub = self.create_publisher(JointState, '/serial/gimbal_joint_state', 10)
        self.target_pub = self.create_publisher(Bool, '/sim/target_visible', 10)
        self.decision_state = 'UNKNOWN'
        self.target_visible = False

        self.create_timer(0.01, self.step)
        self.publish_target_visible(False)

    def publish_target_visible(self, visible):
        self.target_visible = bool(visible)
        msg = Bool()
        msg.data = bool(visible)
        self.target_pub.publish(msg)

    def on_cmd_gimbal(self, msg):
        yaw = pitch = None
        for i, name in enumerate(msg.name):
            if i >= len(msg.position):
                break
            if name == 'gimbal_yaw_joint':
                yaw = float(msg.position[i])
            elif name == 'gimbal_pitch_joint':
                pitch = float(msg.position[i])
        if yaw is None or pitch is None:
            return
        with self.lock:
            self.cmd_yaw = yaw
            self.cmd_pitch = pitch
            self.cmd_t = time.monotonic()

    def on_cmd_shoot(self, msg):
        with self.lock:
            self.cmd_fire = bool(msg.data)
            self.cmd_fire_t = time.monotonic()

    def on_mode(self, msg):
        with self.lock:
            self.tracking = int(msg.data)

    def on_obs(self, msg):
        if len(msg.data) > 1:
            with self.lock:
                self.spin_rate = float(msg.data[1])

    def on_autoaim(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        with self.lock:
            self.autoaim = data

    def on_decision(self, msg):
        self.decision_state = msg.data

    def on_autoaim_enable(self, msg):
        self.autoaim_enabled = bool(msg.data)

    def step(self):
        now = time.monotonic()
        with self.lock:
            dt = max(0.0, min(0.05, now - self.last_t))
            self.last_t = now
            self.chassis_yaw = wrap(self.chassis_yaw + self.spin_rate * dt)
            spin_mode = self.tracking in (2, 4)
            cmd_fresh = (
                self.cmd_yaw is not None and
                now - (self.cmd_t or 0.0) <= 0.5)
            vision_active = bool(
                self.autoaim_enabled and cmd_fresh and
                (self.allow_gimbal_in_spin or not spin_mode))

            if spin_mode and (self.firmware_hold_in_spin or not vision_active):
                # Current firmware semantics: always lock world angle in spin.
                # Fused candidate: lock world angle while auto-aim is disabled
                # or has not sent a fresh vision command yet.
                if not self.hold_active:
                    self.hold_active = True
                    self.hold_yaw = self.gimbal_yaw
                    self.hold_pitch = self.gimbal_pitch
                self.gimbal_yaw = self.hold_yaw
                self.gimbal_pitch = self.hold_pitch
                self.rel_yaw = wrap(self.gimbal_yaw - self.chassis_yaw)
            else:
                self.hold_active = False
                if vision_active:
                    des_rel = wrap(self.cmd_yaw - self.chassis_yaw)
                    delta = max(-self.gimbal_max_rate * dt,
                                min(self.gimbal_max_rate * dt,
                                    wrap(des_rel - self.rel_yaw)))
                    self.rel_yaw = wrap(self.rel_yaw + delta)
                    p_delta = max(-self.pitch_max_rate * dt,
                                  min(self.pitch_max_rate * dt,
                                      self.cmd_pitch - self.gimbal_pitch))
                    self.gimbal_pitch = max(-1.2, min(1.2, self.gimbal_pitch + p_delta))
                self.gimbal_yaw = wrap(self.chassis_yaw + self.rel_yaw)
            if not self.gimbal_valid:
                self.gimbal_valid = True

            fire_req = self.cmd_fire and (self.cmd_fire_t is not None) and (now - self.cmd_fire_t <= 0.2)
            self.fire_effective = bool(
                self.allow_fire and self.autoaim_enabled and fire_req and
                not self.hold_active and
                (self.allow_fire_in_spin or not spin_mode))

            aa = dict(self.autoaim)
            row = {
                't': now - self.t0,
                'chassis_yaw': self.chassis_yaw,
                'spin_rate': self.spin_rate,
                'tracking': self.tracking,
                'autoaim_enabled': self.autoaim_enabled,
                'vision_active': vision_active,
                'hold_active': self.hold_active,
                'gimbal_yaw': self.gimbal_yaw,
                'gimbal_pitch': self.gimbal_pitch,
                'gimbal_rel_yaw': self.rel_yaw,
                'cmd_yaw': self.cmd_yaw,
                'cmd_pitch': self.cmd_pitch,
                'cmd_fire': fire_req,
                'fire_effective': self.fire_effective,
                'decision_state': self.decision_state,
                'aa_target_visible': aa.get('target_visible'),
                'aa_target_present': aa.get('target_present'),
                'aa_control': aa.get('control'),
                'aa_fire': aa.get('fire'),
                'aa_plan_yaw': aa.get('plan_yaw'),
                'aa_plan_pitch': aa.get('plan_pitch'),
                'aa_target_yaw': aa.get('target_yaw'),
                'aa_target_pitch': aa.get('target_pitch'),
                'aa_gimbal_valid': aa.get('gimbal_valid'),
                'aa_yaw_error': aa.get('yaw_error'),
                'aa_pitch_error': aa.get('pitch_error'),
            }
            if row['aa_target_yaw'] is not None:
                row['phys_yaw_err_deg'] = math.degrees(
                    abs(wrap(self.gimbal_yaw - float(row['aa_target_yaw']))))
            if row['aa_target_pitch'] is not None:
                row['phys_pitch_err_deg'] = abs(
                    self.gimbal_pitch - float(row['aa_target_pitch'])) * 180.0 / math.pi
            self.records.append(row)
            self.publish_count += 1
            gimbal_yaw = self.gimbal_yaw
            gimbal_pitch = self.gimbal_pitch
            gimbal_rel = self.rel_yaw

        if self.publish_count % 2 == 0:
            j = JointState()
            j.header.stamp = self.get_clock().now().to_msg()
            j.name = ['gimbal_pitch_joint', 'gimbal_yaw_joint',
                      'gimbal_pitch_odom_joint', 'gimbal_yaw_odom_joint']
            j.position = [gimbal_pitch, gimbal_yaw, gimbal_pitch, gimbal_rel]
            self.joint_pub.publish(j)


def stats(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    p95 = s[min(n - 1, int(0.95 * (n - 1)))]
    return {
        'n': n,
        'mean': sum(values) / n,
        'p95': p95,
        'max': max(values),
    }


def phase_metrics(plant, start_t, end_t, target_visible):
    rows = [r for r in plant.records if start_t <= r['t'] <= end_t]
    if not rows:
        return {'samples': 0}
    yaw = [r['phys_yaw_err_deg'] for r in rows
           if 'phys_yaw_err_deg' in r and r.get('aa_target_visible') == target_visible]
    pitch = [r['phys_pitch_err_deg'] for r in rows
             if 'phys_pitch_err_deg' in r and r.get('aa_target_visible') == target_visible]
    spin = [r['spin_rate'] for r in rows]
    fire_eff = [1.0 if r['fire_effective'] else 0.0 for r in rows]
    aa_fire = [1.0 if r.get('aa_fire') else 0.0 for r in rows]
    hold = [1.0 if r['hold_active'] else 0.0 for r in rows]
    enabled = [1.0 if r.get('autoaim_enabled') else 0.0 for r in rows]
    vision = [1.0 if r.get('vision_active') else 0.0 for r in rows]
    gyaw = [r['gimbal_yaw'] for r in rows]
    gyaw_unwrapped = []
    for value in gyaw:
        if not gyaw_unwrapped:
            gyaw_unwrapped.append(value)
        else:
            gyaw_unwrapped.append(gyaw_unwrapped[-1] + wrap(value - gyaw_unwrapped[-1]))
    gyaw_span = (math.degrees(max(gyaw_unwrapped) - min(gyaw_unwrapped))
                 if gyaw_unwrapped else 0.0)
    modes = sorted(set(r['tracking'] for r in rows))
    return {
        'samples': len(rows),
        'spin_rate_mean': sum(spin) / len(spin),
        'spin_rate_min': min(spin),
        'spin_rate_max': max(spin),
        'yaw_err_deg': stats(yaw),
        'pitch_err_deg': stats(pitch),
        'fire_effective_rate': sum(fire_eff) / len(fire_eff),
        'aa_fire_rate': sum(aa_fire) / len(aa_fire),
        'hold_active_rate': sum(hold) / len(hold),
        'autoaim_enabled_rate': sum(enabled) / len(enabled),
        'vision_active_rate': sum(vision) / len(vision),
        'gimbal_yaw_span_deg': gyaw_span,
        'tracking_modes': modes,
        'decision_states': sorted(set(r['decision_state'] for r in rows)),
    }


def wait_until(cond, timeout, desc):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.02)
    raise RuntimeError(f'timeout waiting for {desc}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain-id', default=os.environ.get('SENTRY_FUSION_DOMAIN_ID', '199'))
    parser.add_argument('--chassis-test-dir',
                        default='/home/whiper/ros_ws/chassis-observer/sentry_decision/test')
    parser.add_argument('--region-file',
                        default='/home/whiper/maps/slam_20261219-151100/region.yaml')
    parser.add_argument('--waypoint-file',
                        default='/home/whiper/maps/slam_20261219-151100/sim_test.csv')
    parser.add_argument('--map-yaml',
                        default='/home/whiper/maps/slam_20261219-151100/map.yaml')
    parser.add_argument('--bt-xml',
                        default='/home/whiper/ros_ws/chassis-observer/'
                                'sentry_decision/behavior_trees/sentry_decision.xml')
    parser.add_argument('--decision-bin',
                        default='/tmp/sentry_ws/install/sentry_decision/lib/'
                                'sentry_decision/sentry_decision_node')
    parser.add_argument('--nav-spin-script',
                        default='/home/whiper/ros_ws/chassis-observer/tools/nav_spin_request.py')
    parser.add_argument('--autoaim-bin', default='/tmp/autoaim_fusion_build/autoaim_sim_node')
    parser.add_argument('--autoaim-config',
                        default='/home/whiper/ros_ws/sp_vision_25_kaiwu/configs/standard3.yaml')
    parser.add_argument('--out', default='/tmp/sentry_fusion_sim')
    parser.add_argument('--speed', type=float, default=4.0)
    parser.add_argument('--gimbal-max-rate', type=float, default=20.0)
    parser.add_argument('--pitch-max-rate', type=float, default=20.0)
    parser.add_argument('--target-w', type=float, default=4.0)
    parser.add_argument('--target-distance', type=float, default=3.0)
    parser.add_argument('--bullet-speed', type=float, default=22.0)
    parser.add_argument('--firmware-hold-in-spin', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='True simulates firmware auto_spin_hold ignoring gimbal cmds')
    parser.add_argument('--allow-gimbal-in-spin', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--allow-fire', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--allow-fire-in-spin', action=argparse.BooleanOptionalAction,
                        default=True)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    decision_bin = Path(args.decision_bin)
    autoaim_bin = Path(args.autoaim_bin)
    if not decision_bin.is_file():
        raise FileNotFoundError(decision_bin)
    if not autoaim_bin.is_file():
        raise FileNotFoundError(autoaim_bin)

    # Launch runtime processes before/alongside the rclpy executor.
    rclpy.init(args=[])
    sim = MockNavSim(args.map_yaml, args.waypoint_file,
                     speed=args.speed, auto_referee=True, auto_goal_blocked=False)
    plant = FusionPlant(
        gimbal_max_rate=args.gimbal_max_rate,
        pitch_max_rate=args.pitch_max_rate,
        firmware_hold_in_spin=args.firmware_hold_in_spin,
        allow_gimbal_in_spin=args.allow_gimbal_in_spin,
        allow_fire=args.allow_fire,
        allow_fire_in_spin=args.allow_fire_in_spin)
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(sim)
    executor.add_node(plant)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    time.sleep(0.3)

    # Do not publish referee state yet: decision stays WAIT_REFEREE, no
    # waypoint is issued, and auto-aim must stay disabled (gimbal held).
    nav_spin_log = open(out_dir / 'nav_spin_request.log', 'w', encoding='utf-8')
    decision_log = open(out_dir / 'decision.log', 'w', encoding='utf-8')
    autoaim_log = open(out_dir / 'autoaim_sim_node.log', 'w', encoding='utf-8')
    d_args = SimpleNamespace(
        region_file=args.region_file, waypoint_file=args.waypoint_file,
        bt_xml=args.bt_xml, default_wait_sec=0.3, groot_port=5565,
        referee_topic='/referee_state', goal_blocked_topic='/goal_blocked',
        robot_base_frame='base_footprint', map_frame='map')
    decision_cmd = sdc.build_decision_command(d_args, decision_bin)
    decision_env = sdc.decision_env(decision_bin)
    autoaim_env = os.environ.copy()
    autoaim_env['PYTHONDONTWRITEBYTECODE'] = '1'
    # Include ROS libs in case parent shell did not source ROS (normally it has).
    autoaim_env['LD_LIBRARY_PATH'] = (
        '/opt/ros/humble/lib:' + autoaim_env.get('LD_LIBRARY_PATH', '')).strip(':')

    spin_child = decision_child = autoaim_child = None
    try:
        spin_child = subprocess.Popen(
            [sys.executable, args.nav_spin_script, '--mode', '2', '--rate-hz', '10.0',
             '--release-sec', '0.6', '--mode-topic', '/spin_mode_request',
             '--override-timeout', '1.0'],
            stdout=nav_spin_log, stderr=subprocess.STDOUT,
            env=decision_env, start_new_session=True)
        decision_child = subprocess.Popen(
            decision_cmd, stdout=decision_log, stderr=subprocess.STDOUT,
            env=decision_env, start_new_session=True)
        autoaim_cmd = [
            str(autoaim_bin), '--ros-args', '-r', '__node:=autoaim_sim_node',
            '-p', f'config_path:={args.autoaim_config}',
            '-p', f'target_distance:={args.target_distance}',
            '-p', f'target_w:={args.target_w}',
            '-p', f'bullet_speed:={args.bullet_speed}',
            '-p', 'target_visible_default:=false',
        ]
        autoaim_child = subprocess.Popen(
            autoaim_cmd, stdout=autoaim_log, stderr=subprocess.STDOUT,
            env=autoaim_env, start_new_session=True)

        wait_until(lambda: plant.autoaim.get('gimbal_valid') is True, 10.0,
                   'auto-aim gimbal telemetry')
        wait_until(lambda: sim.current_state() == 'WAIT_REFEREE', 10.0,
                   'decision WAIT_REFEREE')
        wait_until(lambda: plant.spin_rate >= 2.7, 5.0, 'spin 3 rad/s')
        wait_until(lambda: plant.autoaim.get('enabled') is False, 5.0,
                   'auto-aim disabled at startup')

        def wait_s(seconds):
            time.sleep(seconds)

        # Phase 0: no referee / no waypoint -> auto-aim disabled, gimbal holds.
        wait_s(1.2)
        t0 = time.monotonic() - plant.t0
        p_startup = phase_metrics(plant, t0 - 0.8, t0, False)

        # Issue first navigation goal via DEFEND_REGION; auto-aim becomes enabled.
        sim.set_referee(hp=400.0, zone_status=True, is_defence=True, is_attack=False)
        wait_until(lambda: sim.current_state() == 'DEFEND_REGION', 10.0,
                   'decision DEFEND_REGION')
        wait_until(lambda: plant.autoaim_enabled is True, 5.0,
                   'decision autoaim_enable')
        wait_until(lambda: sim.snapshot().get('goals_count', 0) >= 1, 5.0,
                   'first NavigateToPose goal')
        wait_s(1.6)
        t1 = time.monotonic() - plant.t0
        p_search = phase_metrics(plant, t1 - 1.2, t1, False)

        # Target appears while spinning 3 rad/s: decision enters ENGAGE_TARGET,
        # cancels navigation goal, but keeps the 3 rad/s small spin.
        plant.publish_target_visible(True)
        wait_until(lambda: sim.current_state() == 'ENGAGE_TARGET', 5.0,
                   'ENGAGE_TARGET at 3 rad/s')
        wait_s(2.6)
        t2 = time.monotonic() - plant.t0
        p_engage3 = phase_metrics(plant, t2 - 1.6, t2, True)

        # Target lost: navigation branch resumes; auto-aim returns to search.
        plant.publish_target_visible(False)
        wait_until(lambda: sim.current_state() != 'ENGAGE_TARGET', 5.0,
                   'leave ENGAGE_TARGET')
        wait_s(1.8)
        t3 = time.monotonic() - plant.t0
        p_lost = phase_metrics(plant, t3 - 1.2, t3, False)

        # Contest gain region: travel with target hidden, arrive, spin to 8 rad/s.
        sim.set_referee(hp=400.0, zone_status=False, is_defence=False, is_attack=False)
        wait_until(lambda: sim.current_state() == 'CONTEST_GAIN', 10.0, 'CONTEST_GAIN')
        wait_until(lambda: sim.current_region() == 'gain_region', 15.0,
                   'gain_region arrival')
        wait_until(lambda: plant.spin_rate >= 7.8, 8.0, 'spin 8 rad/s')
        wait_s(0.5)

        # Target appears while 8 rad/s spin is active: engage keeps spin at 8!
        plant.publish_target_visible(True)
        wait_until(lambda: sim.current_state() == 'ENGAGE_TARGET', 5.0,
                   'ENGAGE_TARGET at 8 rad/s')
        wait_s(2.6)
        t4 = time.monotonic() - plant.t0
        p_engage8 = phase_metrics(plant, t4 - 1.6, t4, True)

        # Target lost again -> nav resumes, then zone captured -> PATROL; spin down.
        plant.publish_target_visible(False)
        wait_until(lambda: sim.current_state() != 'ENGAGE_TARGET', 5.0,
                   'leave ENGAGE_TARGET after 8 rad/s')
        wait_until(lambda: plant.spin_rate <= 3.4, 8.0, 'spin down <= 3.4 rad/s')
        sim.set_referee(hp=400.0, zone_status=True, is_defence=False, is_attack=False)
        wait_until(lambda: sim.current_state() == 'PATROL', 10.0, 'PATROL after contest')
        wait_s(1.6)
        t5 = time.monotonic() - plant.t0
        p_resume = phase_metrics(plant, t5 - 1.2, t5, False)

        summary = {
            'config': {
                'gimbal_max_rate': args.gimbal_max_rate,
                'pitch_max_rate': args.pitch_max_rate,
                'firmware_hold_in_spin': args.firmware_hold_in_spin,
                'allow_gimbal_in_spin': args.allow_gimbal_in_spin,
                'allow_fire': args.allow_fire,
                'allow_fire_in_spin': args.allow_fire_in_spin,
                'target_w': args.target_w,
                'target_distance': args.target_distance,
            },
            'phases': {
                'startup_disabled': p_startup,
                'search_after_goal': p_search,
                'engage_spin3': p_engage3,
                'lost_resume': p_lost,
                'engage_spin8': p_engage8,
                'post_resume': p_resume,
            },
            'record_samples': len(plant.records),
            'spin_mode_events': sim.snapshot().get('spin_mode_events', []),
            'decision_state_history': sim.snapshot().get('state_history', []),
        }

        def yaw_p95(ph):
            s = ph.get('yaw_err_deg')
            return s['p95'] if s else float('inf')

        def pitch_p95(ph):
            s = ph.get('pitch_err_deg')
            return s['p95'] if s else float('inf')

        def spin_mean(ph):
            return ph.get('spin_rate_mean', 0.0)

        summary['metrics'] = {
            'startup_gimbal_span_deg': p_startup.get('gimbal_yaw_span_deg'),
            'startup_autoaim_enabled_rate': p_startup.get('autoaim_enabled_rate'),
            'search_gimbal_span_deg': p_search.get('gimbal_yaw_span_deg'),
            'search_autoaim_enabled_rate': p_search.get('autoaim_enabled_rate'),
            'engage3_spin_mean': spin_mean(p_engage3),
            'engage3_yaw_p95_deg': yaw_p95(p_engage3),
            'engage3_pitch_p95_deg': pitch_p95(p_engage3),
            'engage3_fire_rate': p_engage3.get('fire_effective_rate'),
            'engage8_spin_mean': spin_mean(p_engage8),
            'engage8_yaw_p95_deg': yaw_p95(p_engage8),
            'engage8_pitch_p95_deg': pitch_p95(p_engage8),
            'engage8_fire_rate': p_engage8.get('fire_effective_rate'),
            'lost_fire_rate': p_lost.get('fire_effective_rate'),
            'post_resume_fire_rate': p_resume.get('fire_effective_rate'),
        }
        fused_expected = (
            not args.firmware_hold_in_spin and args.allow_gimbal_in_spin)
        if fused_expected:
            def states(ph):
                return set(ph.get('decision_states') or [])
            summary['pass'] = bool(
                p_startup.get('samples', 0) > 0 and
                p_startup.get('autoaim_enabled_rate', 1.0) == 0.0 and
                p_startup.get('fire_effective_rate', 1.0) == 0.0 and
                p_startup.get('gimbal_yaw_span_deg', 999.0) <= 2.0 and
                'WAIT_REFEREE' in states(p_startup) and
                p_search.get('samples', 0) > 0 and
                p_search.get('autoaim_enabled_rate', 0.0) == 1.0 and
                p_search.get('fire_effective_rate', 1.0) == 0.0 and
                p_search.get('gimbal_yaw_span_deg', 0.0) >= 5.0 and
                p_engage3.get('samples', 0) > 0 and
                'ENGAGE_TARGET' in states(p_engage3) and
                spin_mean(p_engage3) >= 2.8 and
                p_engage3.get('fire_effective_rate', 0.0) > 0.05 and
                yaw_p95(p_engage3) <= 2.0 and pitch_p95(p_engage3) <= 2.0 and
                p_lost.get('samples', 0) > 0 and
                'ENGAGE_TARGET' not in states(p_lost) and
                p_lost.get('fire_effective_rate', 1.0) == 0.0 and
                p_engage8.get('samples', 0) > 0 and
                'ENGAGE_TARGET' in states(p_engage8) and
                spin_mean(p_engage8) >= 7.8 and
                p_engage8.get('fire_effective_rate', 0.0) > 0.05 and
                yaw_p95(p_engage8) <= 2.0 and pitch_p95(p_engage8) <= 2.0 and
                p_resume.get('samples', 0) > 0 and
                'PATROL' in states(p_resume) and
                p_resume.get('fire_effective_rate', 1.0) == 0.0 and
                p_resume.get('autoaim_enabled_rate', 0.0) == 1.0
            )
        else:
            summary['pass'] = None  # diagnostic scenario, not a pass/fail target
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        with (out_dir / 'records.jsonl').open('w', encoding='utf-8') as rf:
            for row in plant.records:
                rf.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if (summary['pass'] is not False) else 1
    finally:
        try:
            (out_dir / 'debug_last.json').write_text(json.dumps({
                'autoaim': plant.autoaim,
                'records_tail': plant.records[-5:],
                'decision_state': plant.decision_state,
                'autoaim_enabled': plant.autoaim_enabled,
            }, ensure_ascii=False, indent=2, default=str) + '\n')
        except Exception:
            pass
        stop_proc(autoaim_child)
        stop_proc(decision_child)
        stop_proc(spin_child)
        for f in (nav_spin_log, decision_log, autoaim_log):
            try:
                f.close()
            except Exception:
                pass
        executor.shutdown()
        if spin_thread.is_alive():
            spin_thread.join(timeout=2.0)
        plant.destroy_node()
        sim.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
