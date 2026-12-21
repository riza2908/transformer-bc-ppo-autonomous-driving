import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from model import TrajectoryTransformer
from low_speed_env import make_env, traffic_schedule, apply_recovery
from ppo_agent import to_tensor
from follower import TrajectoryFollower
from reward import highway_reward, extra_reward


def evaluate(agent, args):
    envs = {n: make_env(n, args.density) for n in (0, 3, 6)}
    schedule = traffic_schedule(args.eval_episodes, args.eval_seed)
    follower = TrajectoryFollower()
    rows = []
    try:
        for episode, vehicles in enumerate(schedule):
            env = envs[vehicles]

            env.unwrapped.config["start_from_zero"] = vehicles == 0
            obs, _ = env.reset(seed=args.eval_seed + episode)
            follower.reset()
            ego = env.unwrapped.vehicle
            initial_lane = ego.lane_index
            speeds = []
            total_shaped = 0.0
            total_reward = 0.0
            total_env_reward = 0.0
            crashed = offroad = False
            lane_changes = fallback_count = brake_count = steps = 0
            previous_steering = 0.0
            while True:
                old_lane = ego.lane_index
                trajectory = agent.predict(obs)
                action = follower.control(trajectory, ego, road=env.unwrapped.road)
                fallback_count += int(follower.last_debug['fallback'])
                brake_count += int(follower.last_debug['brake_guard'])

                obs, env_reward, terminated, truncated, _ = env.step(action)
                base_reward = highway_reward(ego, env.unwrapped.road, obs)['total']
                total_reward += base_reward
                steering = float(follower.last_debug['steering_deg'])
                total_shaped += base_reward + extra_reward(
                    ego, env.unwrapped.road, initial_lane, vehicles, old_lane,
                    follower.last_debug['fallback'], steering, previous_steering)
                previous_steering = steering
                speeds.append(float(ego.speed))
                total_env_reward += float(env_reward)
                crashed |= bool(ego.crashed)
                offroad |= not bool(ego.on_road)
                lane_changes += int(ego.lane_index != old_lane)
                steps += 1
                if terminated or truncated or offroad:
                    break

            rows.append({
                'reward': total_reward, 'shaped_reward': total_shaped,
                'env_reward': total_env_reward, 'vehicles': vehicles,
                'mean_speed': float(np.mean(speeds)), 'max_speed': max(speeds),
                'crashed': int(crashed), 'offroad': int(offroad),
                'lane_changes': lane_changes,
                'fallback': fallback_count, 'brake': brake_count, 'steps': steps,
            })
    finally:
        for env in envs.values():
            env.close()

    empty = [r for r in rows if r["vehicles"] == 0]
    empty_good = [not (r["crashed"] or r["offroad"]) and r["lane_changes"] == 0
                  and r["mean_speed"] >= 3.2 and r["max_speed"] >= 3.0
                  and r["fallback"] / r["steps"] <= 0.05 for r in empty]
    total_steps = sum(row['steps'] for row in rows)
    return {
        'empty_success_rate': float(np.mean(empty_good)),
        'empty_mean_speed': float(np.mean([r['mean_speed'] for r in empty])),
        'empty_mean_lane_changes': float(np.mean([r['lane_changes'] for r in empty])),
        'empty_fallback_rate': sum(r['fallback'] for r in empty) / sum(r['steps'] for r in empty),
        'mean_shaped_reward': float(np.mean([r['shaped_reward'] for r in rows])),
        'safe_rate': np.mean([not (r['crashed'] or r['offroad']) for r in rows]),
        'collision_rate': np.mean([r['crashed'] for r in rows]),
        'offroad_rate': np.mean([r['offroad'] for r in rows]),
        'mean_lane_changes': np.mean([r['lane_changes'] for r in rows]),
        'mean_ppo_reward': np.mean([r['reward'] for r in rows]),
        'mean_env_reward': np.mean([r['env_reward'] for r in rows]),
        'fallback_rate': sum(r['fallback'] for r in rows) / total_steps,
        'brake_guard_rate': sum(r['brake'] for r in rows) / total_steps,
    }


def evaluate_recovery(agent, args):
    cases = [(0., 0.), (0.3, 0.), (-0.3, 0.), (0., 5.), (0., -5.),
             (0.5, 5.), (-0.5, -5.)]
    env = make_env(0, args.density)
    follower = TrajectoryFollower()
    successes, errors, lane_changes, fallbacks = [], [], [], []
    try:
        for offset, heading in cases:
            env.reset(seed=args.eval_seed + 10000)
            obs = apply_recovery(env, offset, heading, speed=3.0)
            ego = env.unwrapped.vehicle
            road = env.unwrapped.road
            lane = road.network.get_lane(ego.lane_index)
            follower.reset()
            ys, hs = [], []
            changes = fallback = 0
            for _ in range(100):
                old_lane = ego.lane_index
                action = follower.control(agent.predict(obs), ego, road=road)
                fallback += int(follower.last_debug['fallback'])
                obs, _, terminated, truncated, _ = env.step(action)
                changes += int(ego.lane_index != old_lane)
                s, y = lane.local_coordinates(ego.position)
                h = float(ego.heading) - float(lane.heading_at(s))
                ys.append(abs(float(y)))
                hs.append(abs(math.degrees(math.atan2(math.sin(h), math.cos(h)))))
                if terminated or truncated or ego.crashed or not ego.on_road:
                    break
            failed = bool(ego.crashed or not ego.on_road or len(ys) < 100)
            successes.append(not failed and changes == 0 and max(ys[-10:]) < 0.15
                             and max(hs[-10:]) < 2.0)
            errors.append(float(np.mean(ys[-25:])) if not failed else 10.0)
            lane_changes.append(changes)
            fallbacks.append(fallback / len(ys))
    finally:
        env.close()
    return {'recovery_success_rate': float(np.mean(successes)),
            'recovery_tail_error': float(np.mean(errors)),
            'recovery_lane_changes': float(np.mean(lane_changes)),
            'recovery_fallback_rate': float(np.mean(fallbacks))}


def run_test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrajectoryTransformer().to(device)
    weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if isinstance(weights, dict) and 'actor' in weights:
        weights = weights['actor']
    model.load_state_dict(weights)
    model.eval()

    env = make_env(args.vehicles, args.density, render=args.render, start_from_zero=args.start_from_zero)
    follower = TrajectoryFollower()
    results = []
    reasons = Counter()

    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            follower.reset()
            ego = env.unwrapped.vehicle
            initial_speed = float(ego.speed)
            initial_position = ego.position.copy()
            speeds = []
            startup_time = None
            total_reward = total_env = 0.0
            fallback = brake = lane_changes = steps = 0
            crashed = offroad = False

            while True:
                old_lane = ego.lane_index
                with torch.no_grad():
                    trajectory = model(to_tensor(obs, device))[0].cpu().numpy()
                action = follower.control(trajectory, ego, road=env.unwrapped.road)
                debug = follower.last_debug
                fallback += int(debug['fallback'])
                brake += int(debug['brake_guard'])
                if debug['fallback']:
                    reasons[debug['fallback_reason']] += 1
                if args.debug_every and steps % args.debug_every == 0:
                    print(f'  step={steps}, speed={ego.speed:.1f}, '
                          f'dy_end={trajectory[-1, 1]:+.2f}, '
                          f'steer={debug["steering_deg"]:+.1f}, '
                          f'fallback={debug["fallback_reason"]}')

                obs, env_reward, terminated, truncated, _ = env.step(action)
                total_reward += highway_reward(ego, env.unwrapped.road, obs)['total']
                total_env += float(env_reward)
                lane_changes += int(ego.lane_index != old_lane)
                crashed |= bool(ego.crashed)
                offroad |= not bool(ego.on_road)
                steps += 1
                speeds.append(float(ego.speed))
                if startup_time is None and ego.speed >= 3.0:
                    startup_time = steps * 0.2
                if terminated or truncated or offroad:
                    break

            row = {
                'episode': episode + 1, 'seed': args.seed + episode,
                'crashed': int(crashed), 'offroad': int(offroad),
                'safe': int(not crashed and not offroad),
                'initial_speed': initial_speed,
                'mean_speed': float(np.mean(speeds)),
                'max_speed': float(np.max(speeds)),
                'progress_m': float(ego.position[0] - initial_position[0]),
                'time_to_3mps': startup_time,
                'lane_changes': lane_changes, 'steps': steps,
                'ppo_reward': total_reward, 'env_reward': total_env,
                'fallback_steps': fallback, 'brake_guard_steps': brake,
                'fallback_rate': fallback / steps, 'brake_guard_rate': brake / steps,
            }
            results.append(row)
            print(f'Episode {episode + 1}: safe={row["safe"]}, '
                  f'reward={total_reward:.2f}, lane_changes={lane_changes}')
    finally:
        env.close()

    total_steps = sum(row['steps'] for row in results)
    print('\nCHECKPOINT:', args.checkpoint)
    print(f'Traffic: vehicles={args.vehicles}, density={args.density}')
    print(f'Collision: {np.mean([r["crashed"] for r in results]):.1%} | '
          f'Offroad: {np.mean([r["offroad"] for r in results]):.1%} | '
          f'Safe: {np.mean([r["safe"] for r in results]):.1%}')
    print(f'Mean lane changes: {np.mean([r["lane_changes"] for r in results]):.2f} '
          '(lane-index transitions, not confirmed overtakes)')
    print(f'Mean PPO reward: {np.mean([r["ppo_reward"] for r in results]):.2f} | '
          f'Mean env reward: {np.mean([r["env_reward"] for r in results]):.2f}')
    print(f'Lateral fallback: {sum(r["fallback_steps"] for r in results)}/{total_steps} '
          f'({sum(r["fallback_steps"] for r in results) / total_steps:.1%})')
    print(f'Longitudinal guard: {sum(r["brake_guard_steps"] for r in results)}/{total_steps} '
          f'({sum(r["brake_guard_steps"] for r in results) / total_steps:.1%})')
    print('Fallback reasons:', dict(reasons))
    print(f'Mean speed: {np.mean([r["mean_speed"] for r in results]):.2f} m/s')
    print(f'Mean progress: {np.mean([r["progress_m"] for r in results]):.2f} m')
    stopped = [r for r in results if r['initial_speed'] < 0.01]
    if stopped:
        print(f'Startup to 3 m/s: {sum(r["time_to_3mps"] is not None for r in stopped)}/{len(stopped)} stopped starts')

    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print('Saved:', path)


def main():
    parser = argparse.ArgumentParser(description='Test BC/PPO Transformer')
    parser.add_argument('--checkpoint', default='ppo_runs_low_speed_recovery_100/best_rl_transformer.pth')
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--seed', type=int, default=50000)
    parser.add_argument('--vehicles', type=int, default=12)
    parser.add_argument('--density', type=float, default=1.0)
    parser.add_argument('--start-from-zero', action='store_true')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--debug-every', type=int, default=0)
    parser.add_argument('--csv', default=None)
    run_test(parser.parse_args())


if __name__ == '__main__':
    main()
