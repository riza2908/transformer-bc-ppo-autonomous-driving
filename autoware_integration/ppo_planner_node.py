import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rcl_interfaces.srv import GetParameters
from rcl_interfaces.msg import ParameterType
from autoware_adapi_v1_msgs.msg import OperationModeState, MrmState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode
from autoware_planning_msgs.msg import Trajectory
from autoware_planning_validator.msg import PlanningValidatorStatus
from autoware_vehicle_msgs.msg import ControlModeReport
from autoware_control_msgs.msg import Control
from autoware_perception_msgs.msg import PredictedObjects
from autoware_internal_planning_msgs.msg import PlanningFactorArray
from nav_msgs.msg import Odometry
from std_msgs.msg import String

from trajectory_safety_filter import (
    TrajectorySafetyFilter, stamp_seconds, state,
    adapt_reference, check_ppo_structure
)

OUTPUT = '/planning/selected_trajectory'
STOP_SERVICE = '/api/operation_mode/change_to_stop'
MODE_TOPIC = '/api/operation_mode/state'
VEHICLE_TIMEOUT = 0.25
CHECKS = (
    'curvature', 'distance_deviation', 'forward_trajectory_length',
    'interval', 'lateral_accel', 'lateral_jerk', 'lon_distance_deviation',
    'max_lon_accel', 'min_lon_accel', 'relative_angle', 'steering',
    'steering_rate', 'trajectory_shift', 'velocity_deviation', 'yaw_deviation'
)
PARAMS = ['default_handling_type'] + [f'trajectory_checker.{k}.handling_type' for k in CHECKS]
PPO_MODES = ('PPO_RAW', 'PPO_CORRECTED', 'PPO_PREVIOUS', 'PPO_RAW_ADAPTED', 'PPO_CORRECTED_ADAPTED')
STALL_TIMEOUT = 6.0
FOLLOWER = '/control/trajectory_follower/control_cmd'
FINAL = '/control/command/control_cmd'
CONTROL_TIMEOUT = 0.35
MRM_TOPIC = '/system/fail_safe/mrm_state'
MRM_TIMEOUT = 0.5
MRM_CLEAR_DWELL = 2.0

def invalid_flags(msg):
    fields = [k for k in msg.get_fields_and_field_types() if k.startswith('is_valid_')]
    if not fields:
        return ['missing validation flags']
    return [k for k in fields if not getattr(msg, k)] + (['invalid_count'] if msg.invalid_count else [])

class PPOPlannerNode(Node):

    def __init__(self):
        super().__init__('ppo_closed_loop')
        self.safety_filter = TrajectorySafetyFilter(self.get_clock())
        self.subs = []
        self.counts = {}
        self.last_log = 0.0
        self.declare_parameter('awsim_only', False)
        self.declare_parameter('enable_ppo', False)
        if not (self.get_parameter('awsim_only').value
                and self.get_parameter('use_sim_time').value
                and os.environ.get('ROS_LOCALHOST_ONLY') == '1'):
            raise RuntimeError('Require AWSIM-only acknowledgement, use_sim_time and ROS_LOCALHOST_ONLY=1')
        reliable = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        inputs = [
            ('baseline', Trajectory, '/planning/scenario_planning/velocity_smoother/trajectory', best),
            ('ppo', Trajectory, '/planning/ppo_shadow_trajectory', reliable),
            ('odom', Odometry, '/localization/kinematic_state', best),
            ('objects', PredictedObjects, '/perception/object_recognition/objects', best),
            ('lights', PlanningFactorArray, '/planning/planning_factors/traffic_light', best),
        ]
        for key, cls, topic, qos in inputs:
            self.subs.append(self.create_subscription(cls, topic, lambda msg, k=key: self.safety_filter.save(k, msg), qos))
        self.pub = self.create_publisher(Trajectory, OUTPUT, reliable)
        self.mode_pub = self.create_publisher(String, '/planning/ppo_closed_loop_status', reliable)
        self.feedback = {}
        self.feedback_rx = {}
        self.mode_publisher_gid = None
        self.armed_mode_stamp = None
        mode_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subs.append(self.create_subscription(OperationModeState, MODE_TOPIC, lambda m: self.on_feedback('mode', m), mode_qos))
        feedback_topics = [
            ('vehicle', ControlModeReport, '/vehicle/status/control_mode'),
            ('validator', PlanningValidatorStatus, '/planning/planning_validator/validation_status'),
            ('validated', Trajectory, '/planning/trajectory'),
        ]
        for key, cls, topic in feedback_topics:
            self.subs.append(self.create_subscription(
                cls, topic, lambda msg, k=key: self.on_feedback(k, msg), best
            ))
        self.stop_client = self.create_client(ChangeOperationMode, STOP_SERVICE)
        self.params_client = self.create_client(GetParameters, '/planning/planning_validator/get_parameters')
        self.stop_future = None
        self.stop_sent_at = -math.inf
        self.param_future = None
        self.param_sent_at = -math.inf
        self.param_ok_at = -math.inf
        self.param_reason = 'waiting for validator parameters'
        self.armed = False
        self.fault = None
        self.ready_since = None
        self.last_context_at = -math.inf
        self.last_choice = None
        self.stall_since = None
        self.ppo_active = False
        self.last_ppo_match = -math.inf
        self.last_ppo_start = -math.inf
        self.ppo_stamps = {}
        self.last_sim = None
        self.last_sim_progress = time.monotonic()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        for key, topic in [('follower_cmd', FOLLOWER), ('final_cmd', FINAL)]:
            self.subs.append(self.create_subscription(Control, topic, lambda m, k=key: self.on_feedback(k, m), qos))
        self.control_gids = {}
        self.last_critical_log = -math.inf
        self.fault_at = None
        self.mrm_clear_since = None
        self.mrm_gid = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.subs.append(self.create_subscription(MrmState, MRM_TOPIC, self.on_mrm, qos))
        # The watchdog must still run if simulation time stops.
        self.watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.watchdog = self.create_timer(0.1, self.wall_watchdog, clock=self.watchdog_clock)
        self.create_timer(0.1, self.update)
        self.get_logger().warning('AWSIM only. Starts on baseline; wait for READY in STOP. On fault, pause AWSIM. STOP before Ctrl+C.')

    def on_feedback(self, key, msg):
        now = time.monotonic()
        self.feedback[key] = msg
        self.feedback_rx[key] = now
        if key == 'validator' and self.armed and self.ppo_active:
            bad = invalid_flags(msg)
            if bad:
                self.latch('validator: ' + ', '.join(bad))
        if key == 'validated':
            stamp = stamp_seconds(msg.header.stamp)
            if stamp in self.ppo_stamps and len(msg.points) == self.ppo_stamps[stamp]:
                self.last_ppo_match = now

    def on_mrm(self, msg):
        self.on_feedback('mrm', msg)
        if msg.state != MrmState.NORMAL or msg.behavior != MrmState.NONE:
            self.mrm_clear_since = None
            if self.armed:
                self.latch(f'MRM active/unknown state={msg.state} behavior={msg.behavior}')
                self.request_stop()

    def mode_state_available(self):
        # The AD API mode state is event-driven, not a heartbeat.
        endpoints = self.get_publishers_info_by_topic(MODE_TOPIC)
        if len(endpoints) != 1 or 'mode' not in self.feedback:
            return False
        endpoint = endpoints[0]
        if endpoint.node_name != 'operation_mode' or endpoint.node_namespace != '/adapi/node':
            return False
        gid = tuple(endpoint.endpoint_gid)
        if self.mode_publisher_gid is None:
            self.mode_publisher_gid = gid
        if gid != self.mode_publisher_gid:
            return False
        msg = self.feedback['mode']
        stamp = stamp_seconds(msg.stamp)
        now = self.get_clock().now().nanoseconds / 1000000000.0
        return (
            math.isfinite(stamp) and 0 < stamp <= now + 0.05
            and msg.mode in (
                OperationModeState.STOP, OperationModeState.AUTONOMOUS,
                OperationModeState.LOCAL, OperationModeState.REMOTE
            )
        )

    def feedback_fresh(self, key, limit):
        if key not in self.feedback or time.monotonic() - self.feedback_rx[key] > limit:
            return False
        m = self.feedback[key]
        stamp = m.header.stamp if key == 'validated' else m.stamp
        age = self.get_clock().now().nanoseconds / 1000000000.0 - stamp_seconds(stamp)
        return math.isfinite(age) and -0.05 <= age <= limit

    def check_validator_params(self):
        now = time.monotonic()
        if self.param_future is not None and self.param_future.done():
            try:
                values = self.param_future.result().values
                bad = [
                    name for name, value in zip(PARAMS, values)
                    if value.type != ParameterType.PARAMETER_INTEGER
                    or value.integer_value not in (1, 2)
                ]
                if len(values) != len(PARAMS):
                    raise ValueError('incomplete parameter response')
                if bad:
                    self.param_ok_at = -math.inf
                    self.param_reason = 'validator permits invalid output or unknown handling: ' + ', '.join(bad)
                else:
                    self.param_ok_at = now
                    self.param_reason = 'validator handling nonzero'
            except Exception as exc:
                self.param_ok_at = -math.inf
                self.param_reason = 'validator parameter query: ' + str(exc)
            self.param_future = None
        if self.param_future is not None and now - self.param_sent_at > 2.0:
            self.param_future.cancel()
            self.param_future = None
            self.param_ok_at = -math.inf
            self.param_reason = 'validator parameter query timeout'
        if self.param_future is None and now - self.param_sent_at >= 1.0 and self.params_client.service_is_ready():
            req = GetParameters.Request()
            req.names = PARAMS
            self.param_future = self.params_client.call_async(req)
            self.param_sent_at = now
        return now - self.param_ok_at <= 3.0

    def control_health(self):
        for key, topic in [('follower_cmd', FOLLOWER), ('final_cmd', FINAL)]:
            endpoints = self.get_publishers_info_by_topic(topic)
            if len(endpoints) != 1:
                return False, f'{key} publisher count={len(endpoints)}'
            gid = tuple(endpoints[0].endpoint_gid)
            if self.armed and self.control_gids.get(key) != gid:
                return False, key + ' publisher changed after arming'
            if not self.feedback_fresh(key, CONTROL_TIMEOUT):
                return False, key + ' heartbeat stale'
            m = self.feedback[key]
            if not np.isfinite([m.lateral.steering_tire_angle, m.longitudinal.velocity, m.longitudinal.acceleration]).all():
                return False, key + ' contains nonfinite command'
            if not self.armed:
                self.control_gids[key] = gid
        return True, 'control heartbeat OK'

    def mrm_health(self):
        endpoints = self.get_publishers_info_by_topic(MRM_TOPIC)
        if len(endpoints) != 1 or not self.feedback_fresh('mrm', MRM_TIMEOUT):
            self.mrm_clear_since = None
            return False, 'MRM publisher/heartbeat missing or stale'
        gid = tuple(endpoints[0].endpoint_gid)
        if self.mrm_gid is not None and self.armed and (gid != self.mrm_gid):
            return False, 'MRM publisher changed'
        self.mrm_gid = gid
        m = self.feedback['mrm']
        if m.state != MrmState.NORMAL or m.behavior != MrmState.NONE:
            self.mrm_clear_since = None
            return False, f'MRM not NORMAL/NONE: {m.state}/{m.behavior}'
        now = time.monotonic()
        if self.mrm_clear_since is None:
            self.mrm_clear_since = now
        if now - self.mrm_clear_since < MRM_CLEAR_DWELL:
            return False, 'waiting for 2s continuous NORMAL MRM'
        return True, 'MRM NORMAL'

    def feedback_ready(self, params_ok, base):
        if not params_ok:
            return False, self.param_reason
        if not self.stop_client.service_is_ready():
            return False, 'STOP service unavailable'
        if base is None:
            return False, 'baseline missing/invalid'
        if not self.mode_state_available():
            return False, 'mode state missing or publisher changed'
        for key, age in [('vehicle', VEHICLE_TIMEOUT), ('validator', 0.5), ('validated', 0.5)]:
            if not self.feedback_fresh(key, age):
                return False, key + ' feedback stale'
        bad = invalid_flags(self.feedback['validator'])
        if bad:
            return False, 'validator: ' + ','.join(bad)
        subscribers = self.get_subscriptions_info_by_topic(OUTPUT)
        if not any((s.node_name == 'planning_validator' and s.node_namespace == '/planning' for s in subscribers)):
            return False, 'planning_validator not subscribed to selected_trajectory'
        return True, 'feedback ready'

    def ready(self, params_ok, base):
        ok, reason = self.feedback_ready(params_ok, base)
        if ok:
            ok, reason = self.control_health()
        if not ok:
            if not self.armed:
                self.mrm_clear_since = None
            return ok, reason
        return self.mrm_health()

    def latch(self, reason):
        if self.fault is None:
            self.fault = reason
            self.fault_at = time.monotonic()
            self.safety_filter.previous = None
            self.get_logger().error('FAULT LATCHED: ' + reason + ' | requesting STOP; no automatic PPO resume')
            self.get_logger().error('Pause AWSIM if moving or control feedback disappears. No custom braking trajectory will be sent.')
        self.ppo_active = False
        self.stall_since = None

    def stopped(self):
        try:
            return (
                self.mode_state_available()
                and self.feedback_fresh('vehicle', VEHICLE_TIMEOUT)
                and self.feedback['mode'].mode == OperationModeState.STOP
                and not self.feedback['mode'].is_in_transition
                and self.safety_filter.fresh('odom', 0.25)
                and state(self.safety_filter.msg['odom'])[3] < 0.05
            )
        except Exception:
            return False

    def request_stop(self):
        now = time.monotonic()
        if self.stop_future is not None and self.stop_future.done():
            try:
                status = self.stop_future.result().status
                self.get_logger().warning(f'STOP service response success={status.success} code={status.code}; verify ego actually stops')
            except Exception as exc:
                self.get_logger().error('STOP service failed: ' + str(exc))
            self.stop_future = None
        if self.stop_future is not None and now - self.stop_sent_at > 1.0:
            self.stop_future.cancel()
            self.stop_future = None
        if self.stopped():
            return
        if self.stop_future is None and now - self.stop_sent_at >= 0.5:
            self.stop_sent_at = now
            if self.stop_client.service_is_ready():
                self.stop_future = self.stop_client.call_async(ChangeOperationMode.Request())
            else:
                self.get_logger().error('STOP service unavailable! Operator: STOP/pause AWSIM immediately.')

    def wall_watchdog(self):
        now = time.monotonic()
        sim = self.get_clock().now().nanoseconds
        if self.last_sim is not None and sim < self.last_sim and self.armed:
            self.latch('simulation clock moved backwards')
        if sim != self.last_sim:
            self.last_sim = sim
            self.last_sim_progress = now
        if self.armed and now - self.last_sim_progress > 0.5:
            self.latch('simulation clock stopped')
        if self.armed and (not self.feedback_fresh('vehicle', VEHICLE_TIMEOUT)):
            self.latch('vehicle control mode heartbeat stale')
        if self.fault:
            self.request_stop()
        if self.armed:
            ok, why = self.control_health()
            if not ok:
                self.latch(why)
                self.request_stop()
        if self.fault:
            ok, why = self.control_health()
            now = time.monotonic()
            if now - self.last_critical_log >= 1.0:
                if not ok:
                    self.get_logger().error('PAUSE AWSIM NOW: ' + why + '; STOP service cannot replace missing controller')
                elif not self.stopped() and self.fault_at is not None and (now - self.fault_at >= 1.5):
                    self.get_logger().error('PAUSE AWSIM NOW: STOP not confirmed by mode + stationary odometry')
                elif self.stopped():
                    self.get_logger().info('FAULT remains latched; STOP and stationary odometry observed')
                self.last_critical_log = now
        if self.armed and (not self.fault):
            ok, reason = self.mrm_health()
            if not ok:
                self.latch(reason)
                self.request_stop()

    def emit(self, mode, reason, msg):
        if mode in PPO_MODES and msg is not None and (not self.fault):
            try:
                min_ds = check_ppo_structure(msg)
                reason += f' | min_ds={min_ds:.3f}m'
            except ValueError as exc:
                self.latch('controller input structure: ' + str(exc))
        if mode in ('STOP_PREVIEW', 'PPO_CONTROLLED_STOP'):
            self.latch('custom braking preview blocked')
        if self.fault:
            self.request_stop()
            msg = None if mode == 'BLOCKED' or len(self.get_publishers_info_by_topic(OUTPUT)) != 1 else self.safety_filter.baseline()
            mode = 'FAULT_BASELINE' if msg is not None else 'STOP_REQUIRED'
            reason = self.fault + ' | STOP requested; baseline is not braking guarantee'
        if mode not in ('PPO_RAW_ADAPTED', 'PPO_CORRECTED_ADAPTED'):
            self.stall_since = None
        self.counts[mode] = self.counts.get(mode, 0) + 1
        now = time.monotonic()
        if msg is not None:
            self.pub.publish(msg)
            if mode in PPO_MODES:
                if not self.ppo_active:
                    self.last_ppo_start = now
                    self.last_ppo_match = -math.inf
                    self.ppo_stamps.clear()
                self.ppo_active = True
                self.ppo_stamps[stamp_seconds(msg.header.stamp)] = len(msg.points)
                sim = self.get_clock().now().nanoseconds / 1000000000.0
                self.ppo_stamps = {s: n for s, n in self.ppo_stamps.items() if sim - s <= 1.0}
            else:
                self.ppo_active = False
        else:
            self.ppo_active = False
        text = f'{mode} | {reason} | ticks={self.counts}'
        log = String()
        log.data = text
        self.mode_pub.publish(log)
        if mode != self.last_choice or now - self.last_log >= 1.0:
            self.get_logger().info(text)
            self.last_log = now
        self.last_choice = mode

    def update(self):
        try:
            self.step()
        except Exception as exc:
            self.latch('unexpected exception: ' + str(exc))
            self.request_stop()
            self.emit('STOP_REQUIRED', str(exc), None)

    def step(self):
        now = time.monotonic()
        params_ok = self.check_validator_params()
        if len(self.get_publishers_info_by_topic(OUTPUT)) != 1:
            if self.armed:
                self.latch('duplicate or missing selected trajectory publisher')
            if self.fault:
                self.request_stop()
            return self.emit('BLOCKED', 'expected exactly one publisher: stop baseline relay/other selectors', None)
        base = self.safety_filter.baseline()
        if self.fault:
            self.request_stop()
            return self.emit('FAULT_BASELINE', self.fault, base)
        enabled = self.get_parameter('enable_ppo').value
        ok, why = self.ready(params_ok, base)
        if not self.armed:
            if enabled and ok and self.stopped() and self.safety_filter.fresh('objects', 0.7) and (not self.safety_filter.msg['objects'].objects):
                try:
                    kind, why, candidate = self.safety_filter.check()
                except Exception as exc:
                    kind, why, candidate = ('STOP_REQUIRED', str(exc), None)
                if kind in ('PPO_RAW', 'PPO_CORRECTED', 'BASELINE_CONTEXT') and candidate is not None:
                    if self.ready_since is None:
                        self.ready_since = now
                    if now - self.ready_since >= 0.5:
                        self.armed = True
                        self.armed_mode_stamp = stamp_seconds(self.feedback['mode'].stamp)
                        self.get_logger().info('READY: PPO armed; baseline until autonomous mode is active')
                else:
                    self.ready_since = None
            else:
                self.ready_since = None
                if enabled and ok:
                    why = 'arm only while STOP, stationary, and fresh empty perception'
            return self.emit('READY' if self.armed else 'BASELINE_ONLY', why if enabled else 'enable_ppo=false', base)
        if not enabled or not ok:
            self.latch('PPO disabled' if not enabled else why)
            self.request_stop()
            return self.emit('FAULT_BASELINE', self.fault, base)
        mode = self.feedback['mode']
        vehicle = self.feedback['vehicle']
        if not (mode.mode == OperationModeState.AUTONOMOUS
                and mode.is_autoware_control_enabled
                and not mode.is_in_transition
                and vehicle.mode == ControlModeReport.AUTONOMOUS):
            self.safety_filter.previous = None
            return self.emit('READY', 'waiting for autonomous operation; baseline', base)
        if stamp_seconds(mode.stamp) <= self.armed_mode_stamp:
            self.latch('autonomous state not newer than STOP arming event')
            self.request_stop()
            return self.emit('FAULT_BASELINE', self.fault, base)
        if self.ppo_active and now - self.last_ppo_start > 0.5 and (now - self.last_ppo_match > 0.5):
            self.latch('PPO trajectory not observed downstream within watchdog window')
            self.request_stop()
            return self.emit('FAULT_BASELINE', self.fault, base)
        if not self.safety_filter.fresh('objects', 0.7) or self.safety_filter.msg['objects'].objects:
            self.latch('perception stale or object present; outside demo scope')
            self.request_stop()
            return self.emit('FAULT_BASELINE', self.fault, base)
        kind, reason, out = self.safety_filter.check()
        if kind == 'BASELINE_CONTEXT':
            self.last_context_at = now
            return self.emit(kind, reason, base)
        if kind in PPO_MODES and out is not None:
            if now - self.last_context_at < 0.5:
                return self.emit('BASELINE_CONTEXT', 'context release dwell', base)
            if kind in ('PPO_RAW', 'PPO_CORRECTED'):
                try:
                    context, b, arc, s0, cur = self.safety_filter.evaluate_context()
                    if context:
                        self.safety_filter.previous = None
                        self.last_context_at = now
                        return self.emit('BASELINE_CONTEXT', context, base)
                    out, ref = adapt_reference(out, cur, stamp_seconds(self.safety_filter.msg['odom'].header.stamp), b, arc, s0)
                    if ref is not None:
                        kind += '_ADAPTED'
                        reason += ' | ' + ref
                        if cur[3] < 0.05 and out.points[0].longitudinal_velocity_mps >= 0.2:
                            if self.stall_since is None:
                                self.stall_since = now
                            if now - self.stall_since > STALL_TIMEOUT:
                                raise ValueError('positive PPO reference but ego stationary for 6s')
                        else:
                            self.stall_since = None
                except ValueError as exc:
                    self.latch('controller reference: ' + str(exc))
                    self.request_stop()
                    return self.emit('FAULT_BASELINE' if base is not None else 'STOP_REQUIRED', self.fault, base)
            return self.emit(kind, reason, out)
        self.latch(reason)
        self.request_stop()
        return self.emit('FAULT_BASELINE' if base is not None else 'STOP_REQUIRED', reason, base)

def main():
    rclpy.init()
    node = None
    try:
        node = PPOPlannerNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
