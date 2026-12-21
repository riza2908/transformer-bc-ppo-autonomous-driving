import math

import numpy as np
from highway_env.envs.highway_env import HighwayEnv
from highway_env.vehicle.behavior import IDMVehicle

from wrapper import MapAwareObservationWrapper
from settings import TARGET_SPEED, MAX_SPEED, MAX_ACCEL, MAX_BRAKE, POLICY_DT

ENV_CONFIG = {
    'action': {'type': 'ContinuousAction', 'longitudinal': True, 'lateral': True,
               'acceleration_range': [-5.0, 5.0], 'speed_range': [0.0, MAX_SPEED]},
    'simulation_frequency': 15,
    'policy_frequency': int(round(1 / POLICY_DT)),
    'lanes_count': 3,
    'vehicles_count': 6,
    'vehicles_density': 1.0,
    'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
    'reward_speed_range': [0.0, TARGET_SPEED],
    'duration': 40,
    'offroad_terminal': True,
}


def sample_initial_speed(rng):
    r = rng.random()
    if r < 0.4:
        return 0.0
    if r < 0.7:
        return float(rng.uniform(0.0, 2.0))
    return float(rng.uniform(2.0, TARGET_SPEED))


def set_driver_behavior(vehicle, rng, behavior='normal', expert=False):
    if behavior == 'mixed':
        behavior = rng.choice(['normal', 'aggressive', 'cautious'])
    if behavior == 'aggressive':
        target = rng.uniform(3.5, 4.5)
        time_wanted = 1.2
    elif behavior == 'cautious':
        target = rng.uniform(1.0, 2.5)
        time_wanted = 2.0
    else:
        target = rng.uniform(2.5, 4.0)
        time_wanted = 1.5

    vehicle.target_speed = TARGET_SPEED if expert else float(target)
    vehicle.TIME_WANTED = time_wanted
    vehicle.DISTANCE_WANTED = 2.5 + vehicle.LENGTH
    vehicle.COMFORT_ACC_MAX = MAX_ACCEL
    vehicle.COMFORT_ACC_MIN = -MAX_BRAKE
    vehicle.ACC_MAX = MAX_BRAKE
    vehicle.MIN_SPEED = 0.0
    vehicle.MAX_SPEED = MAX_SPEED
    vehicle.LANE_CHANGE_MIN_ACC_GAIN = 0.15


class LowSpeedEnvironment(HighwayEnv):
    def _create_road(self):
        super()._create_road()
        for destinations in self.road.network.graph.values():
            for lanes in destinations.values():
                for lane in lanes:
                    lane.speed_limit = TARGET_SPEED

    def _create_vehicles(self):
        super()._create_vehicles()
        ego = self.vehicle
        ego.color = (50, 200, 0)
        ego.speed = (0.0 if self.config.get("start_from_zero", False)
                     else sample_initial_speed(self.np_random))
        ego.MIN_SPEED = 0.0
        ego.MAX_SPEED = MAX_SPEED

        lanes = self.road.network.graph[ego.lane_index[0]][ego.lane_index[1]]
        ego_s, _ = lanes[ego.lane_index[2]].local_coordinates(ego.position)
        next_s = [ego_s + float(self.np_random.uniform(15.0, 25.0)) for _ in lanes]
        for car in self.road.vehicles:
            if car is ego:
                continue
            lane_id = int(car.lane_index[2])
            lane = lanes[lane_id]
            car.position = lane.position(next_s[lane_id], 0.0)
            car.heading = lane.heading_at(next_s[lane_id])
            car.lane_index = self.road.network.get_closest_lane_index(car.position, car.heading)
            car.lane = lane
            car.target_lane_index = car.lane_index
            next_s[lane_id] += float(self.np_random.uniform(14.0, 26.0)) / max(
                0.5, min(1.5, self.config['vehicles_density'])
            )
            set_driver_behavior(car, self.np_random, 'mixed')
            car.speed = float(self.np_random.uniform(0.0, min(TARGET_SPEED, car.target_speed)))

        if self.np_random.random() < 0.35:
            for car in self.road.vehicles:
                if car is not ego:
                    car.position = car.position + np.array([45.0, 0.0])


class ExpertEnvironment(LowSpeedEnvironment):
    def _create_vehicles(self):
        super()._create_vehicles()
        old_ego = self.vehicle
        expert = IDMVehicle(
            road=old_ego.road,
            position=np.asarray(old_ego.position).copy(),
            heading=float(old_ego.heading), speed=float(old_ego.speed),
            target_speed=TARGET_SPEED, enable_lane_change=True,
        )
        set_driver_behavior(expert, self.np_random,
                            self.config.get('expert_behavior', 'normal'), expert=True)
        self.road.vehicles = [expert if car is old_ego else car for car in self.road.vehicles]
        self.controlled_vehicles[0] = expert
        expert.color = (50, 200, 0)


def make_env(vehicles=12, density=1.0, render=False, start_from_zero=False):
    config = ENV_CONFIG.copy()
    config['lanes_count'] = 3
    config['vehicles_count'] = vehicles
    config['vehicles_density'] = density
    config['start_from_zero'] = start_from_zero
    env = LowSpeedEnvironment(config=config, render_mode='human' if render else None)
    return MapAwareObservationWrapper(env)


def traffic_schedule(count, seed):
    rng = np.random.default_rng(seed)
    schedule = []
    for _ in range((count + 9) // 10):
        block = [0, 0, 0, 3, 3, 3, 6, 6, 6, 6]
        rng.shuffle(block)
        schedule.extend(block)
    return schedule[:count]


def apply_recovery(env, offset, angle, speed=None):
    ego = env.unwrapped.vehicle
    road = env.unwrapped.road
    lane = road.network.get_lane(ego.lane_index)
    s, _ = lane.local_coordinates(ego.position)
    ego.position = np.asarray(lane.position(s, offset)).copy()
    ego.heading = float(lane.heading_at(s)) + math.radians(angle)
    if speed is not None:
        ego.speed = float(speed)
    ego.lane_index = road.network.get_closest_lane_index(ego.position, ego.heading)
    ego.lane = road.network.get_lane(ego.lane_index)
    if hasattr(ego, 'target_lane_index'):
        ego.target_lane_index = ego.lane_index
    return env.reset_history()


def random_recovery(env, rng):
    kind = rng.choice(['offset', 'heading', 'both'])
    offset = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.6)) if kind in ('offset', 'both') else 0.0
    angle = float(rng.choice([-1, 1]) * rng.uniform(2, 7)) if kind in ('heading', 'both') else 0.0
    return apply_recovery(env, offset, angle)
