import importlib.util
import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch


def mock_imports_if_needed():
    if (importlib.util.find_spec('gymnasium') is not None
            and importlib.util.find_spec('highway_env') is not None):
        return
    gym = types.ModuleType('gymnasium')
    gym.__path__ = []

    class SimpleWrapper:
        def __init__(self, env):
            self.env = env
            self.unwrapped = env.unwrapped
        def __getattr__(self, name):
            return getattr(self.env, name)

    gym.ObservationWrapper = SimpleWrapper
    gym.spaces = types.SimpleNamespace(Dict=lambda x: x, Box=lambda *a, **k: None)
    sys.modules['gymnasium'] = gym
    for name in ('highway_env', 'highway_env.envs', 'highway_env.vehicle'):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    highway_mod = types.ModuleType('highway_env.envs.highway_env')
    highway_mod.HighwayEnv = object
    sys.modules['highway_env.envs.highway_env'] = highway_mod
    behavior_mod = types.ModuleType('highway_env.vehicle.behavior')
    behavior_mod.IDMVehicle = object
    sys.modules['highway_env.vehicle.behavior'] = behavior_mod


class StraightLane:
    speed_limit = 30.0
    length = 10000.0
    width = 4.0
    def __init__(self, y=0.0):
        self.y = y
    def width_at(self, s):
        return 4.0
    def local_coordinates(self, pos):
        return float(pos[0]), float(pos[1] - self.y)
    def position(self, s, lateral):
        return np.array([s, self.y + lateral])
    def heading_at(self, s):
        return 0.0


class Ego:
    LENGTH = 5.0
    def __init__(self):
        self.position = np.array([0.0, 0.0])
        self.heading = 0.0
        self.speed = 25.0
        self.lane_index = ('a', 'b', 0)
        self.crashed = False
        self.on_road = True


class FakeEnv:
    def __init__(self):
        self.config = {'policy_frequency': 5}
        self.reset()
    def reset(self, seed=None):
        self.vehicle = Ego()
        lanes = [StraightLane(0), StraightLane(4), StraightLane(8)]
        self.road = types.SimpleNamespace(
            network=types.SimpleNamespace(graph={'a': {'b': lanes}}),
            vehicles=[self.vehicle],
        )
        self.unwrapped = self
        self.t = 0
        self._obs = fake_observation()
        return self._obs, {}
    def step(self, control):
        self.t += 1
        self.vehicle.speed = max(0, self.vehicle.speed + float(control[0]) * 0.3)
        self.vehicle.position[0] += self.vehicle.speed * 0.2
        obs = fake_observation()
        obs['ego_history'][:, 0] = self.vehicle.speed
        return obs, 1.0, self.t >= 4, False, {}
    def close(self):
        pass


def fake_observation():
    obs = {
        'ego_history': np.zeros((10, 4), dtype=np.float32),
        'agent_history': np.zeros((10, 4, 7), dtype=np.float32),
        'road_points': np.zeros((48, 8), dtype=np.float32),
    }
    obs['ego_history'][:, 0] = 25.0
    obs['road_points'][16:24, 7] = 1.0
    obs['road_points'][16:24, 6] = 2.0
    return obs


def main():
    torch.set_num_threads(1)
    mock_imports_if_needed()
    from model import TrajectoryTransformer
    from follower import TrajectoryFollower
    from reward import calculate_reward, highway_reward
    from ppo_agent import PPOAgent, GaussianPolicy
    import collect_data
    from train_bc import ExpertDataset, train as train_bc
    import train_ppo
    import evaluate

    obs = fake_observation()
    model = TrajectoryTransformer()
    model.eval()
    with torch.no_grad():
        result = model({k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()})
    assert result.shape == (1, 5, 3)
    assert torch.all(torch.diff(result[..., 0], dim=1) > 0)
    assert torch.isfinite(result).all()

    ego = Ego()
    road = FakeEnv().road
    follower = TrajectoryFollower()
    waypoints = np.column_stack([
        np.arange(1, 6) * 10.0, np.zeros(5), np.full(5, 25.0)
    ])
    action = follower.control(waypoints, ego, road=road)
    assert action.shape == (2,) and np.all(np.isfinite(action))
    assert not follower.last_debug['fallback']

    reward = highway_reward(ego, road)
    assert abs(reward['speed'] - 25 / 30) < 1e-5
    failure = calculate_reward(30, 30, math.inf, 0, 4, crashed=True, offroad=True)
    assert failure['failure'] == -50 and failure['total'] == -49

    gaussian = GaussianPolicy()
    mean = torch.zeros(1, 5, 3)
    sampled = gaussian.sample(mean)
    assert sampled.shape == (1, 5, 3)
    assert torch.isfinite(gaussian.log_prob(mean, sampled)).all()

    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        checkpoint = folder / 'bc.pth'
        torch.save(model.state_dict(), checkpoint)
        agent = PPOAgent(checkpoint, device=torch.device('cpu'))
        trajectory, lp, value = agent.act(obs)
        assert trajectory.shape == (5, 3) and math.isfinite(lp) and math.isfinite(value)

        data = folder / 'data.npz'
        dataset = {k: np.stack([obs[k]] * 8) for k in obs}
        dataset.update({
            'target_trajectory': np.stack([waypoints.astype(np.float32)] * 8),
            'episode_id': np.repeat(np.arange(4), 2).astype('int32'),
            'bucket': np.zeros(8, dtype='uint8'),
            'target_times_s': np.arange(1, 6, dtype='float32') * 0.4,
        })
        np.savez_compressed(data, **dataset)
        assert ExpertDataset(data).targets.shape == (8, 5, 3)

        class FakeExpert(FakeEnv):
            def step(self, control):
                self.t += 1
                self.vehicle.position[0] += 5.0
                return fake_observation(), 1.0, self.t >= 12, False, {}

        old_expert_env = collect_data.ExpertEnvironment
        old_wrapper = collect_data.MapAwareObservationWrapper
        collect_data.ExpertEnvironment = lambda *a, **k: FakeExpert()
        collect_data.MapAwareObservationWrapper = lambda env: env
        try:
            expert_file = folder / 'collected.npz'
            collect_args = types.SimpleNamespace(
                episodes=2, seed=1000, vehicles=30, density=1.0,
                expert_behavior='normal', render=False, output=str(expert_file),
            )
            collect_data.collect(collect_args)
            with np.load(expert_file) as collected:
                assert collected['target_trajectory'].shape[1:] == (5, 3)
                assert np.allclose(collected['target_times_s'], [0.4, 0.8, 1.2, 1.6, 2.0])
                assert np.allclose(collected['target_trajectory'][0, :, 0], [10, 20, 30, 40, 50])
        finally:
            collect_data.ExpertEnvironment = old_expert_env
            collect_data.MapAwareObservationWrapper = old_wrapper

        bc_args = types.SimpleNamespace(data=str(data), output=str(checkpoint),
                                         seed=42, batch_size=4, epochs=1)
        train_bc(bc_args)

        original_env = train_ppo.make_env
        original_test_env = evaluate.make_env
        train_ppo.make_env = lambda *a, **k: FakeEnv()
        evaluate.make_env = lambda *a, **k: FakeEnv()
        try:
            ppo_args = types.SimpleNamespace(
                bc_checkpoint=str(checkpoint), output_dir=str(folder / 'ppo'),
                episodes=2, rollout_steps=4, eval_every=1, eval_episodes=1,
                eval_seed=42, seed=1000, vehicles=30, density=1.0,
                actor_lr=1e-5, render=False,
            )
            train_ppo.train(ppo_args)
            ppo_checkpoint = folder / 'ppo' / 'best_rl_transformer.pth'
            assert ppo_checkpoint.exists()
            test_args = types.SimpleNamespace(
                checkpoint=str(ppo_checkpoint), episodes=1, seed=50000,
                vehicles=30, density=1.0, render=False, debug_every=0,
                csv=str(folder / 'test.csv'),
            )
            evaluate.run_test(test_args)
            assert (folder / 'test.csv').exists()
        finally:
            train_ppo.make_env = original_env
            evaluate.make_env = original_test_env

    print('\nPASS: model, reward, controller, BC checkpoint/training, PPO training/test (mock)')
    print('Driving behavior must still be tested in the real HighwayEnv simulator.')


if __name__ == '__main__':
    main()
