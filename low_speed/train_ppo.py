import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from follower import TrajectoryFollower
from reward import highway_reward, extra_reward
from ppo_agent import PPOAgent, RolloutBuffer

from low_speed_env import make_env, traffic_schedule, random_recovery
from evaluate import evaluate, evaluate_recovery


def checkpoint_score(scores):
    return (scores['safe_rate'], -scores['collision_rate'], -scores['offroad_rate'],
            scores['empty_success_rate'], scores['recovery_success_rate'],
            -scores['recovery_tail_error'], -scores['fallback_rate'],
            scores['mean_shaped_reward'])


def print_eval(scores):
    print(f'  Eval: safe={scores["safe_rate"]:.1%}, collision={scores["collision_rate"]:.1%}, '
          f'fallback={scores["fallback_rate"]:.1%}, brake={scores["brake_guard_rate"]:.1%}')
    print(f'  Empty road: speed={scores["empty_mean_speed"]:.2f}, '
          f'LC={scores["empty_mean_lane_changes"]:.2f}, '
          f'fallback={scores["empty_fallback_rate"]:.1%}, success={scores["empty_success_rate"]:.1%}')
    print(f'  Recovery: success={scores["recovery_success_rate"]:.1%}, '
          f'tail error={scores["recovery_tail_error"]:.2f}m, '
          f'LC={scores["recovery_lane_changes"]:.2f}')


def save_csv(path, row):
    file_exists = path.exists()
    with open(path, 'a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(agent, folder, name, episode):
    torch.save(agent.actor.state_dict(), folder / f'{name}_rl_transformer.pth')

    torch.save({
        'actor': agent.actor.state_dict(),
        'critic': agent.critic.state_dict(),
        'policy': agent.policy.state_dict(),
        'actor_optimizer': agent.actor_optimizer.state_dict(),
        'critic_optimizer': agent.critic_optimizer.state_dict(),
        'episode': episode,
    }, folder / f'{name}_ppo_full.pth')


def save_plots(folder, train_rewards, eval_points):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9, 4))
    plt.plot(range(1, len(train_rewards) + 1), train_rewards, alpha=0.3, label='Training')
    average = [np.mean(train_rewards[max(0, i-19):i+1]) for i in range(len(train_rewards))]
    plt.plot(range(1, len(train_rewards) + 1), average, label='20-episode average')
    plt.xlabel('Episode')
    plt.ylabel('Shaped PPO reward')
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / 'ppo_reward_plot.png')
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot([x['episode'] for x in eval_points], [x['mean_ppo_reward'] for x in eval_points], marker='o')
    plt.xlabel('Training episode')
    plt.ylabel('Mean evaluation reward')
    plt.tight_layout()
    plt.savefig(folder / 'ppo_evaluation_reward.png')
    plt.close()


def run_episode(agent, env, follower, buffer, args, episode, vehicles, recovery_rng):
    obs, _ = env.reset(seed=args.seed + episode)
    perturbed = recovery_rng.random() < args.recovery_prob
    if perturbed:
        obs = random_recovery(env, recovery_rng)
    follower.reset()
    ego = env.unwrapped.vehicle
    initial_lane = ego.lane_index
    base_reward_sum = 0.0
    extra_reward_sum = 0.0
    episode_reward = 0.0
    env_reward_sum = 0.0
    steps = 0
    fallback_count = brake_count = lane_changes = 0
    crashed = offroad = False
    previous_steering = 0.0
    reward_sums = {'speed': 0., 'ttc': 0., 'lane': 0., 'failure': 0., 'comfort': 0.}

    while True:
        old_lane = ego.lane_index
        action, log_prob, value = agent.act(obs)
        control = follower.control(agent.decode_action(obs, action), ego, road=env.unwrapped.road)
        fallback_count += int(follower.last_debug['fallback'])
        brake_count += int(follower.last_debug['brake_guard'])

        new_obs, env_reward, terminated, truncated, _ = env.step(control)
        components = highway_reward(ego, env.unwrapped.road, new_obs)
        base_reward = components['total']
        steering = float(follower.last_debug['steering_deg'])
        extra = extra_reward(ego, env.unwrapped.road, initial_lane, vehicles,
                             old_lane, follower.last_debug['fallback'], steering, previous_steering)
        previous_steering = steering
        reward = base_reward + extra
        base_reward_sum += base_reward
        extra_reward_sum += extra
        for name in reward_sums:
            reward_sums[name] += components[name]

        terminated = bool(terminated or not ego.on_road)
        timeout_value = agent.get_value(new_obs) if truncated and not terminated else 0.0
        buffer.add(obs, action, log_prob, reward, value, terminated, truncated, timeout_value)

        obs = new_obs
        episode_reward += reward
        env_reward_sum += float(env_reward)
        steps += 1
        lane_changes += int(old_lane != ego.lane_index)
        crashed |= bool(ego.crashed)
        offroad |= not bool(ego.on_road)

        if len(buffer) >= args.rollout_steps:
            bootstrap = agent.get_value(obs) if not (terminated or truncated) else 0.0
            result = agent.update(buffer, bootstrap)
            print(f'  PPO update: KL={result["kl"]:.5f}, '
                  f'EV={result["explained_variance"]:.3f}, '
                  f'actor_updates={result["actor_updates"]}')
        if terminated or truncated:
            break

    row = {
        'episode': episode, 'vehicles': vehicles, 'perturbed': int(perturbed), 'ppo_reward': episode_reward,
        'base_reward': base_reward_sum, 'extra_reward': extra_reward_sum,
        'env_reward': env_reward_sum, 'steps': steps,
        'crashed': int(crashed), 'offroad': int(offroad),
        'lane_changes': lane_changes,
        'fallback_rate': fallback_count / steps,
        'brake_guard_rate': brake_count / steps,
        **{f'{name}_term': value for name, value in reward_sums.items()},
    }
    return row


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'training_episodes.csv').exists():
        raise FileExistsError('Output folder already has training logs. Use another --output-dir.')
    with open(folder / 'config.json', 'w') as file:
        json.dump(vars(args), file, indent=2)

    agent = PPOAgent(args.bc_checkpoint, device=device, actor_lr=args.actor_lr)
    envs = {n: make_env(n, args.density, render=args.render) for n in (0, 3, 6)}
    schedule = traffic_schedule(args.episodes, args.seed)
    follower = TrajectoryFollower()
    buffer = RolloutBuffer()
    train_rewards = []
    eval_points = []
    recovery_rng = np.random.default_rng(args.seed + 12345)

    print('PPO training device:', device)
    try:
        # Evaluate BC before fine-tuning so it remains a checkpoint candidate.
        baseline = evaluate(agent, args)
        baseline.update(evaluate_recovery(agent, args))
        baseline['episode'] = 0
        eval_points.append(baseline)
        save_csv(folder / 'evaluation.csv', baseline)
        save_checkpoint(agent, folder, 'best', 0)
        best_score = checkpoint_score(baseline)
        best_episode = 0
        print('BC baseline (episode 0):')
        print_eval(baseline)
        for episode in range(1, args.episodes + 1):
            vehicles = schedule[episode - 1]
            env = envs[vehicles]
            row = run_episode(agent, env, follower, buffer, args, episode, vehicles, recovery_rng)
            train_rewards.append(row['ppo_reward'])
            save_csv(folder / 'training_episodes.csv', row)
            print(f'Episode {episode}/{args.episodes}: NPC={vehicles}, reward={row["ppo_reward"]:.2f}, '
                  f'crash={bool(row["crashed"])}, lane_changes={row["lane_changes"]}')

            if episode == args.episodes and len(buffer) > 0:
                agent.update(buffer, 0.0)

            if episode % args.eval_every == 0 or episode == args.episodes:
                scores = evaluate(agent, args)
                scores.update(evaluate_recovery(agent, args))
                scores['episode'] = episode
                eval_points.append(scores)
                save_csv(folder / 'evaluation.csv', scores)
                save_checkpoint(agent, folder, 'latest', episode)

                # Preserve empty-road performance when selecting the best model.
                eligible = (scores['empty_success_rate'] >= baseline['empty_success_rate']
                            and scores['empty_mean_lane_changes'] <= baseline['empty_mean_lane_changes']
                            and scores['empty_fallback_rate'] <= max(0.05, baseline['empty_fallback_rate']))
                score = checkpoint_score(scores)
                if eligible and score > best_score:
                    best_score = score
                    best_episode = episode
                    save_checkpoint(agent, folder, 'best', episode)
                print_eval(scores)
                print(f'  Best episode: {best_episode}; candidate eligible: {eligible}')
    finally:
        for env in envs.values():
            env.close()

    save_plots(folder, train_rewards, eval_points)
    print('Best episode:', best_episode, '(0 = BC baseline)')
    print('Saved results to:', folder.resolve())


def main():
    parser = argparse.ArgumentParser(description='Train PPO from BC checkpoint')
    parser.add_argument('--bc-checkpoint', default='best_transformer_low_speed_recovery.pth')
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--rollout-steps', type=int, default=1024)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--eval-episodes', type=int, default=30)
    parser.add_argument('--eval-seed', type=int, default=42)
    parser.add_argument('--density', type=float, default=1.0)
    parser.add_argument('--actor-lr', type=float, default=5e-6)
    parser.add_argument('--recovery-prob', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--output-dir', default='ppo_runs_low_speed_recovery')
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_episodes < 10 or args.eval_episodes % 10:
        parser.error("--eval-episodes must be a multiple of 10 and at least 10")
    if not 0 <= args.recovery_prob <= 1 or args.eval_every < 1 or args.rollout_steps < 2:
        parser.error("Invalid recovery probability, eval interval, or rollout steps")
    train(args)


if __name__ == '__main__':
    main()
