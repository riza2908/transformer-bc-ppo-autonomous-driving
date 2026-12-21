import copy
import math
from collections import deque

import gymnasium as gym
import numpy as np


class MapAwareObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.dt = 1 / float(env.unwrapped.config.get('policy_frequency', 5))
        self.history = deque(maxlen=10)
        self.agent_slots = [None, None, None, None]
        self.last_speed = None
        self.last_heading = None

        self.observation_space = gym.spaces.Dict({
            'ego_history': gym.spaces.Box(-np.inf, np.inf, shape=(10, 4), dtype=np.float32),
            'agent_history': gym.spaces.Box(-np.inf, np.inf, shape=(10, 4, 7), dtype=np.float32),
            'road_points': gym.spaces.Box(-np.inf, np.inf, shape=(48, 8), dtype=np.float32),
        })

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self.reset_history(), info

    def reset_history(self):
        self.history.clear()
        self.agent_slots = [None] * 4
        self.last_speed = None
        self.last_heading = None
        first_frame = self.capture_frame()

        # Fill the initial history with the first observation.
        for _ in range(10):
            self.history.append(copy.deepcopy(first_frame))
        return self.make_observation()

    def observation(self, _unused_original_obs):
        self.history.append(self.capture_frame())
        return self.make_observation()

    def vehicle_velocity(self, vehicle):
        if hasattr(vehicle, 'velocity'):
            return np.asarray(vehicle.velocity, dtype=np.float64).copy()
        return float(vehicle.speed) * np.array([
            math.cos(vehicle.heading), math.sin(vehicle.heading)
        ])

    def to_local(self, world_xy, ego_xy, ego_heading):
        dx, dy = np.asarray(world_xy) - np.asarray(ego_xy)
        c = math.cos(ego_heading)
        s = math.sin(ego_heading)
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def get_lanes(self):
        ego = self.env.unwrapped.vehicle
        road = self.env.unwrapped.road
        try:
            start, end, current_id = ego.lane_index
            lanes = road.network.graph[start][end]
            if 0 <= int(current_id) < len(lanes):
                return lanes, int(current_id)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            pass
        return None, None

    def capture_frame(self):
        ego = self.env.unwrapped.vehicle
        road = self.env.unwrapped.road
        position = np.asarray(ego.position[:2], dtype=np.float64).copy()
        speed = float(ego.speed)
        heading = float(ego.heading)

        acceleration = 0.0
        yaw_rate = 0.0
        if self.last_speed is not None:
            acceleration = (speed - self.last_speed) / self.dt
            heading_diff = heading - self.last_heading
            heading_diff = math.atan2(math.sin(heading_diff), math.cos(heading_diff))
            yaw_rate = heading_diff / self.dt
        self.last_speed = speed
        self.last_heading = heading

        lanes, lane_id = self.get_lanes()
        lane_offset = 0.0
        if lanes is not None:
            _, lane_offset = lanes[lane_id].local_coordinates(position)

        nearby = []
        for car in road.vehicles:
            if car is ego:
                continue
            distance = np.linalg.norm(np.asarray(car.position[:2]) - position)
            if distance <= 80.0:
                nearby.append((distance, car))
        nearby.sort(key=lambda pair: pair[0])
        visible = {id(car): car for _, car in nearby}

        for slot, car_id in enumerate(self.agent_slots):
            if car_id is not None and car_id not in visible:
                self.agent_slots[slot] = None

        for _, car in nearby:
            car_id = id(car)
            if car_id in self.agent_slots:
                continue
            if None not in self.agent_slots:
                break
            slot = self.agent_slots.index(None)
            for old_frame in self.history:
                old_frame['agents'][slot] = None
            self.agent_slots[slot] = car_id

        agents = []
        for car_id in self.agent_slots:
            car = visible.get(car_id)
            if car is None:
                agents.append(None)
            else:
                agents.append({
                    'position': np.asarray(car.position[:2], dtype=np.float64).copy(),
                    'velocity': self.vehicle_velocity(car),
                    'heading': float(car.heading),
                })

        return {
            'position': position,
            'heading': heading,
            'velocity': self.vehicle_velocity(ego),
            'ego_features': [speed, acceleration, yaw_rate, float(lane_offset)],
            'agents': agents,
        }

    def make_road_points(self, current):
        road_points = np.zeros((48, 8), dtype=np.float32)
        for group in range(6):
            road_points[group * 8:(group + 1) * 8, 6] = group

        lanes, lane_id = self.get_lanes()
        if lanes is None:
            return road_points

        road_sections = [
            (lanes[0], 'right_boundary'),
            (lanes[-1], 'left_boundary'),
            (lanes[lane_id], 'centerline'),
            (lanes[lane_id + 1], 'centerline') if lane_id + 1 < len(lanes) else None,
            (lanes[lane_id - 1], 'centerline') if lane_id > 0 else None,
            None,
        ]
        for group, section in enumerate(road_sections):
            if section is None:
                continue
            lane, kind = section
            initial_s, _ = lane.local_coordinates(current['position'])
            lane_length = float(getattr(lane, 'length', float('inf')))
            speed_limit = float(getattr(lane, 'speed_limit', 0.0) or 0.0)

            for point_id in range(8):
                s = float(initial_s) + point_id * 10.0
                if not (0 <= s <= lane_length):
                    continue
                width = float(lane.width_at(s)) if hasattr(lane, 'width_at') else float(getattr(lane, "width", 4.0))
                lateral = 0.0
                if kind == 'right_boundary':
                    lateral = -width / 2
                elif kind == 'left_boundary':
                    lateral = width / 2

                world_xy = lane.position(s, lateral)
                local_x, local_y = self.to_local(world_xy, current['position'], current['heading'])
                direction = float(lane.heading_at(s)) - current['heading']
                adjacent = float(group in (3, 4))
                road_points[group * 8 + point_id] = [
                    local_x, local_y, math.cos(direction), math.sin(direction),
                    speed_limit, adjacent, float(group), 1.0,
                ]
        return road_points

    def make_observation(self):
        current = self.history[-1]
        ego_history = np.zeros((10, 4), dtype=np.float32)
        agent_history = np.zeros((10, 4, 7), dtype=np.float32)

        for t, frame in enumerate(self.history):
            ego_history[t] = frame['ego_features']
            for slot, car in enumerate(frame['agents']):
                if car is None:
                    continue
                dx, dy = self.to_local(car['position'], current['position'], current['heading'])
                dvx, dvy = self.to_local(car['velocity'], current['velocity'], current['heading'])
                heading_diff = car['heading'] - current['heading']
                agent_history[t, slot] = [
                    dx, dy, dvx, dvy, math.sin(heading_diff), math.cos(heading_diff), 1.0
                ]

        return {
            'ego_history': ego_history,
            'agent_history': agent_history,
            'road_points': self.make_road_points(current),
        }
