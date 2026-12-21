import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from model import TrajectoryTransformer
from high_speed_env import make_env
from ppo_agent import to_tensor
from follower import TrajectoryFollower
from reward import highway_reward


def evaluate(agent, args):
    env = make_env(args.vehicles, args.density)
    follower = TrajectoryFollower()
    rows = []
    try:
        for episode in range(args.eval_episodes):
            obs, _ = env.reset(seed=args.eval_seed + episode)
            follower.reset()
            ego = env.unwrapped.vehicle
            total_reward = 0.0
            total_env_reward = 0.0
            crashed = offroad = False
            lane_changes = fallback_count = brake_count = steps = 0
            while True:
                old_lane = ego.lane_index
                trajectory = agent.predict(obs)
                action = follower.control(trajectory, ego, road=env.unwrapped.road)
                fallback_count += int(follower.last_debug['fallback'])
                brake_count += int(follower.last_debug['brake_guard'])

                obs, env_reward, terminated, truncated, _ = env.step(action)
                total_reward += highway_reward(ego, env.unwrapped.road)['total']
                total_env_reward += float(env_reward)
                crashed |= bool(ego.crashed)
                offroad |= not bool(ego.on_road)
                lane_changes += int(ego.lane_index != old_lane)
                steps += 1
                if terminated or truncated or offroad:
                    break

            rows.append({
                'reward': total_reward, 'env_reward': total_env_reward,
                'crashed': int(crashed), 'offroad': int(offroad),
                'lane_changes': lane_changes,
                'fallback': fallback_count, 'brake': brake_count, 'steps': steps,
            })
    finally:
        env.close()

    total_steps = sum(row['steps'] for row in rows)
    return {
        'safe_rate': np.mean([not (r['crashed'] or r['offroad']) for r in rows]),
        'collision_rate': np.mean([r['crashed'] for r in rows]),
        'offroad_rate': np.mean([r['offroad'] for r in rows]),
        'mean_lane_changes': np.mean([r['lane_changes'] for r in rows]),
        'mean_ppo_reward': np.mean([r['reward'] for r in rows]),
        'mean_env_reward': np.mean([r['env_reward'] for r in rows]),
        'fallback_rate': sum(r['fallback'] for r in rows) / total_steps,
        'brake_guard_rate': sum(r['brake'] for r in rows) / total_steps,
    }


def run_test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrajectoryTransformer().to(device)
    weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if isinstance(weights, dict) and 'actor' in weights:
        weights = weights['actor']
    model.load_state_dict(weights)
    model.eval()

    env = make_env(args.vehicles, args.density, render=args.render)
    follower = TrajectoryFollower()
    results = []
    reasons = Counter()

    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            follower.reset()
            ego = env.unwrapped.vehicle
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
                total_reward += highway_reward(ego, env.unwrapped.road)['total']
                total_env += float(env_reward)
                lane_changes += int(ego.lane_index != old_lane)
                crashed |= bool(ego.crashed)
                offroad |= not bool(ego.on_road)
                steps += 1
                if terminated or truncated or offroad:
                    break

            row = {
                'episode': episode + 1, 'seed': args.seed + episode,
                'crashed': int(crashed), 'offroad': int(offroad),
                'safe': int(not crashed and not offroad),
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
    parser.add_argument('--checkpoint', default='ppo_runs_1000/best_rl_transformer.pth')
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--seed', type=int, default=50000)
    parser.add_argument('--vehicles', type=int, default=30)
    parser.add_argument('--density', type=float, default=1.0)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--debug-every', type=int, default=0)
    parser.add_argument('--csv', default=None)
    run_test(parser.parse_args())


if __name__ == '__main__':
    main()
