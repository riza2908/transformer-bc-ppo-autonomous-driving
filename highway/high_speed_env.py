import copy

import gymnasium as gym
import highway_env  # Registers environments with Gymnasium.
import numpy as np
from highway_env.envs.highway_env import HighwayEnv
from highway_env.vehicle.behavior import IDMVehicle

from wrapper import MapAwareObservationWrapper


ENV_CONFIG = {
    'action': {'type': 'ContinuousAction', 'longitudinal': True, 'lateral': True},
    'simulation_frequency': 15,
    'policy_frequency': 5,
    'vehicles_count': 30,
    'vehicles_density': 1.0,
    'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
    'duration': 40,
    'offroad_terminal': True,
}


def set_driver_behavior(vehicle, rng, behavior='normal'):
    if behavior == 'mixed':
        behavior = rng.choice(['normal', 'aggressive', 'cautious'])

    if behavior == 'aggressive':
        vehicle.target_speed = float(rng.uniform(28.0, 35.0))
        vehicle.TIME_WANTED = float(rng.uniform(0.8, 1.2))
        vehicle.COMFORT_ACC_MAX = 4.0
        vehicle.LANE_CHANGE_MIN_ACC_GAIN = 0.1
    elif behavior == 'cautious':
        vehicle.target_speed = float(rng.uniform(13.0, 19.0))
        vehicle.TIME_WANTED = float(rng.uniform(2.0, 3.0))
        vehicle.COMFORT_ACC_MAX = 1.5
        vehicle.LANE_CHANGE_MIN_ACC_GAIN = 0.3
    else:
        vehicle.target_speed = float(rng.uniform(22.0, 28.0))
        vehicle.TIME_WANTED = float(rng.uniform(1.2, 1.8))
        vehicle.COMFORT_ACC_MAX = 2.5
        vehicle.LANE_CHANGE_MIN_ACC_GAIN = 0.2


class ExpertEnvironment(HighwayEnv):
    def _create_vehicles(self):
        super()._create_vehicles()
        old_ego = self.vehicle
        expert = IDMVehicle(
            road=old_ego.road,
            position=np.asarray(old_ego.position).copy(),
            heading=float(old_ego.heading),
            speed=float(old_ego.speed),
            target_speed=30.0,
            enable_lane_change=True,
        )
        set_driver_behavior(expert, self.np_random, self.config.get('expert_behavior', 'normal'))
        self.road.vehicles = [expert if car is old_ego else car for car in self.road.vehicles]
        self.controlled_vehicles[0] = expert
        for car in self.road.vehicles:
            if car is not expert and isinstance(car, IDMVehicle):
                set_driver_behavior(car, self.np_random, 'mixed')


def make_env(vehicles=30, density=1.0, render=False):
    config = copy.deepcopy(ENV_CONFIG)
    config['vehicles_count'] = vehicles
    config['vehicles_density'] = density
    env = gym.make('highway-v0', config=config, render_mode='human' if render else None)
    return MapAwareObservationWrapper(env)
