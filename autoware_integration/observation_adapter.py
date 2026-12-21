import math
from collections import deque
from pathlib import Path

import lanelet2
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from autoware_perception_msgs.msg import PredictedObjects
from lanelet_utils import get_yaw, find_ego_lane, make_road_points

MAP_FILE = Path.home() / 'autoware_map/Shinjuku-Map/map/lanelet2_map.osm'
DT = 0.2
HISTORY_SIZE = 10
MAX_AGENTS = 4
MAX_DISTANCE = 80.0

def to_local(world_xy, origin_xy, yaw):
    """Convert map coordinates to the ego frame."""
    delta = np.asarray(world_xy) - np.asarray(origin_xy)
    c, s = (math.cos(yaw), math.sin(yaw))
    return np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]])

def rotate_to_world(local_xy, yaw):
    """Rotate a local velocity vector into the map frame."""
    vx, vy = local_xy
    c, s = (math.cos(yaw), math.sin(yaw))
    return np.array([c * vx - s * vy, s * vx + c * vy])

def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)

class ObservationAdapter(Node):

    def __init__(self):
        super().__init__('observation_adapter')
        self.declare_parameter('map_file', str(MAP_FILE))
        self.get_logger().info('Loading Lanelet2 map...')
        try:
            from lanelet2_extension_python.projection import MGRSProjector
        except ImportError:
            from autoware_lanelet2_extension_python.projection import MGRSProjector
        projector = MGRSProjector(lanelet2.io.Origin(0.0, 0.0))
        lanelet_map = lanelet2.io.load(str(Path(self.get_parameter('map_file').value).expanduser()), projector)
        self.lanes = list(lanelet_map.laneletLayer)
        # Geometry lookup only; these rules are not Japanese traffic rules.
        rules = lanelet2.traffic_rules.create(
            lanelet2.traffic_rules.Locations.Germany,
            lanelet2.traffic_rules.Participants.Vehicle
        )
        self.graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
        self.get_logger().info(f'Map loaded: {len(self.lanes)} lanelet')
        self.odom_msg = None
        self.objects_msg = None
        self.last_odom_stamp = None
        self.previous_speed = None
        self.previous_yaw = None
        self.history = deque(maxlen=HISTORY_SIZE)
        self.agent_slots = [None] * MAX_AGENTS
        self.steps = 0
        self.create_subscription(Odometry, '/localization/kinematic_state', self.on_odometry, 10)
        self.create_subscription(PredictedObjects, '/perception/object_recognition/objects', self.on_objects, 10)
        self.create_timer(DT, self.update)
        self.get_logger().info('Waiting for localization and perception (5 Hz)')

    def on_odometry(self, msg):
        self.odom_msg = msg

    def on_objects(self, msg):
        self.objects_msg = msg

    def read_agents(self, ego_position, odom_stamp):
        nearby = []
        if self.objects_msg is not None:
            age = abs(odom_stamp - stamp_ns(self.objects_msg.header.stamp)) / 1000000000.0
            if age < 0.6 and self.objects_msg.header.frame_id == 'map':
                for obj in self.objects_msg.objects:
                    if obj.existence_probability < 0.5:
                        continue
                    labels = [c.label for c in obj.classification]
                    if labels and labels[0] not in (1, 2, 3, 4, 5):
                        continue
                    pose = obj.kinematics.initial_pose_with_covariance.pose
                    twist = obj.kinematics.initial_twist_with_covariance.twist
                    position = np.array([pose.position.x, pose.position.y])
                    distance = np.linalg.norm(position - ego_position)
                    if distance > MAX_DISTANCE:
                        continue
                    yaw = get_yaw(pose.orientation)
                    # Assumes predicted-object twist is in the object frame.
                    velocity = rotate_to_world([twist.linear.x, twist.linear.y], yaw)
                    obj_id = bytes(obj.object_id.uuid)
                    nearby.append((distance, obj_id, position, velocity, yaw))
        nearby.sort(key=lambda item: item[0])
        visible = {obj_id: (position, velocity, yaw) for _, obj_id, position, velocity, yaw in nearby}
        for slot, obj_id in enumerate(self.agent_slots):
            if obj_id is not None and obj_id not in visible:
                self.agent_slots[slot] = None
        for _, obj_id, _, _, _ in nearby:
            if obj_id in self.agent_slots:
                continue
            if None not in self.agent_slots:
                break
            slot = self.agent_slots.index(None)
            for frame in self.history:
                frame['agents'][slot] = None
            self.agent_slots[slot] = obj_id
        agents = []
        for obj_id in self.agent_slots:
            value = visible.get(obj_id)
            if value is None:
                agents.append(None)
            else:
                position, velocity, yaw = value
                agents.append({'position': position.copy(), 'velocity': velocity.copy(), 'heading': yaw})
        return agents

    def make_observation(self, road):
        current = self.history[-1]
        ego_history = np.zeros((HISTORY_SIZE, 4), dtype=np.float32)
        agent_history = np.zeros((HISTORY_SIZE, MAX_AGENTS, 7), dtype=np.float32)
        for t, frame in enumerate(self.history):
            ego_history[t] = frame['ego_features']
            for slot, agent in enumerate(frame['agents']):
                if agent is None:
                    continue
                dx, dy = to_local(agent['position'], current['position'], current['heading'])
                relative_velocity = agent['velocity'] - current['velocity']
                dvx, dvy = to_local(relative_velocity, [0, 0], current['heading'])
                dyaw = agent['heading'] - current['heading']
                agent_history[t, slot] = [dx, dy, dvx, dvy, math.sin(dyaw), math.cos(dyaw), 1.0]
        return {'ego_history': ego_history, 'agent_history': agent_history, 'road_points': road}

    def update(self):
        msg = self.odom_msg
        if msg is None or msg.header.frame_id != 'map':
            return
        current_stamp = stamp_ns(msg.header.stamp)
        if current_stamp == self.last_odom_stamp:
            return
        self.last_odom_stamp = current_stamp
        position = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        yaw = get_yaw(msg.pose.pose.orientation)
        twist = msg.twist.twist
        speed = math.hypot(twist.linear.x, twist.linear.y)
        velocity = rotate_to_world([twist.linear.x, twist.linear.y], yaw)
        acceleration, yaw_rate = (0.0, 0.0)
        if self.previous_speed is not None:
            acceleration = (speed - self.previous_speed) / DT
            delta_yaw = math.atan2(math.sin(yaw - self.previous_yaw), math.cos(yaw - self.previous_yaw))
            yaw_rate = delta_yaw / DT
        self.previous_speed, self.previous_yaw = (speed, yaw)
        try:
            (dist, delta_yaw, current_lane, lane_offset), candidates = find_ego_lane(self.lanes, float(position[0]), float(position[1]), yaw)
            left = self.graph.left(current_lane)
            right = self.graph.right(current_lane)
            road, chain, notes = make_road_points(self.graph, current_lane, left, right, float(position[0]), float(position[1]), yaw)
        except Exception as error:
            self.get_logger().warning(f'Lane/map lookup failed: {error}')
            return
        frame = {
            'position': position,
            'heading': yaw,
            'velocity': velocity,
            'ego_features': [speed, acceleration, yaw_rate, lane_offset],
            'agents': self.read_agents(position, current_stamp),
        }
        if not self.history:
            for _ in range(HISTORY_SIZE - 1):
                agents = []
                for agent in frame['agents']:
                    if agent is None:
                        agents.append(None)
                    else:
                        agents.append({
                            key: value.copy() if hasattr(value, 'copy') else value
                            for key, value in agent.items()
                        })
                self.history.append({**frame, 'agents': agents})
        self.history.append(frame)
        obs = self.make_observation(road)
        self.steps += 1
        if self.steps % 10 == 0:
            valid = [int(road[g * 8:(g + 1) * 8, 7].sum()) for g in range(6)]
            present = int(obs['agent_history'][-1, :, 6].sum())
            self.get_logger().info(
                f"ego={obs['ego_history'].shape} agents={obs['agent_history'].shape} "
                f"road={obs['road_points'].shape} | lane={current_lane.id} "
                f"offset={lane_offset:+.2f}m speed={speed:.2f}m/s "
                f"NPC={present} road_valid={valid} branches={len(notes)}"
            )
            if len(candidates) > 1 and abs(candidates[0][0] - candidates[1][0]) < 0.05:
                self.get_logger().warning('Ambiguous ego lane: route-aware matching is not implemented')
            if valid[2] < 4:
                self.get_logger().warning('Less than 4/8 forward road points')
