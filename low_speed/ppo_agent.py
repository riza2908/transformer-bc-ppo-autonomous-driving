import math
import numpy as np
import torch
from torch import nn

from model import (TrajectoryTransformer, EGO_SCALE, AGENT_SCALE, CRITIC_ROAD_SCALE, divide_by_scale)

GAMMA = 0.99
GAE_LAMBDA = 0.95
PPO_CLIP = 0.15
PPO_EPOCHS = 4
BATCH_SIZE = 64
TARGET_KL = 0.025
CRITIC_LR = 3e-4
STD_LR = 1e-4
NOISE_STD = (0.25, 0.12)
NOISE_RHO = 0.81
OBS_KEYS = ('ego_history', 'agent_history', 'road_points')

def to_tensor(obs, device):
    return {
        key: torch.as_tensor(obs[key], dtype=torch.float32, device=device).unsqueeze(0)
        for key in OBS_KEYS
    }

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        input_size = 10 * 4 + 10 * 4 * 7 + 48 * 8
        self.net = nn.Sequential(
            nn.Linear(input_size, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        ego = divide_by_scale(obs['ego_history'], EGO_SCALE)
        agents = divide_by_scale(obs['agent_history'], AGENT_SCALE)
        road = divide_by_scale(obs['road_points'], CRITIC_ROAD_SCALE)
        flat = torch.cat([
            ego.reshape(len(ego), -1),
            agents.reshape(len(agents), -1),
            road.reshape(len(road), -1),
        ], dim=1)
        return self.net(flat).squeeze(-1)


class GaussianPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_std = nn.Parameter(torch.log(torch.tensor(NOISE_STD, dtype=torch.float32)))
        self.rho = NOISE_RHO
        self.innovation = math.sqrt(1.0 - self.rho ** 2)

    def get_std(self):
        return self.log_std.exp().reshape(1, 1, 2)

    def sample(self, mean):
        random_values = torch.randn_like(mean)
        noise_steps = [random_values[:, 0, :]]
        for i in range(1, 5):
            next_noise = self.rho * noise_steps[-1] + self.innovation * random_values[:, i, :]
            noise_steps.append(next_noise)
        noise = torch.stack(noise_steps, dim=1)
        return mean + self.get_std() * noise

    def log_prob(self, mean, action):
        z = (action - mean) / self.get_std()
        first = z[:, :1, :]
        later = (z[:, 1:, :] - self.rho * z[:, :-1, :]) / self.innovation
        whitened = torch.cat([first, later], dim=1)

        squares = whitened.square().sum(dim=(1, 2))
        jacobian = 5 * torch.log(self.get_std()).sum() + 8 * math.log(self.innovation)
        return -0.5 * (squares + 10 * math.log(2 * math.pi)) - jacobian


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.terminated = []
        self.finished = []
        self.timeout_values = []

    def __len__(self):
        return len(self.rewards)

    def add(self, obs, action, log_prob, reward, value, terminated, truncated, timeout_value):
        self.states.append({key: obs[key].copy() for key in OBS_KEYS})
        self.actions.append(action.copy())
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.terminated.append(terminated)
        self.finished.append(terminated or truncated)
        self.timeout_values.append(timeout_value)


class PPOAgent:
    def __init__(self, checkpoint, device, actor_lr=1e-5):
        self.device = device
        self.actor = TrajectoryTransformer().to(device)
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        if isinstance(weights, dict) and 'actor' in weights:
            weights = weights['actor']
        self.actor.load_state_dict(weights)
        self.critic = Critic().to(device)
        self.policy = GaussianPolicy().to(device)

        # Keep dropout disabled for consistent PPO log probabilities.
        self.actor.eval()
        self.critic.eval()
        self.actor_optimizer = torch.optim.AdamW([
            {'params': self.actor.parameters(), 'lr': actor_lr, 'weight_decay': 1e-4},
            {'params': self.policy.parameters(), 'lr': STD_LR, 'weight_decay': 0.0},
        ])
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=CRITIC_LR)

    @torch.no_grad()
    def act(self, obs):
        obs_tensor = to_tensor(obs, self.device)
        mean = self.actor.predict_raw(obs_tensor)
        sampled = self.policy.sample(mean)
        log_prob = self.policy.log_prob(mean, sampled)
        value = self.critic(obs_tensor)
        return sampled[0].cpu().numpy(), log_prob.item(), value.item()

    @torch.no_grad()
    def decode_action(self, obs, action):
        obs_tensor = to_tensor(obs, self.device)
        raw = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor.decode_trajectory(raw, obs_tensor['ego_history'][:, -1, 0])[0].cpu().numpy()

    @torch.no_grad()
    def predict(self, obs):
        return self.actor(to_tensor(obs, self.device))[0].cpu().numpy()

    @torch.no_grad()
    def get_value(self, obs):
        return self.critic(to_tensor(obs, self.device)).item()

    def calculate_advantages(self, buffer, last_value):
        advantages = np.zeros(len(buffer), dtype=np.float32)
        running_gae = 0.0
        for i in reversed(range(len(buffer))):
            # Time limits bootstrap from the critic; terminal failures do not.
            if buffer.terminated[i]:
                next_value = 0.0
                running_gae = 0.0
            elif buffer.finished[i]:
                next_value = buffer.timeout_values[i]
                running_gae = 0.0
            else:
                next_value = buffer.values[i + 1] if i + 1 < len(buffer) else last_value

            td_error = buffer.rewards[i] + GAMMA * next_value - buffer.values[i]
            running_gae = td_error + GAMMA * GAE_LAMBDA * running_gae
            advantages[i] = running_gae

        returns = advantages + np.asarray(buffer.values, dtype=np.float32)
        return advantages, returns

    def update(self, buffer, last_value):
        if len(buffer) == 0:
            return {}

        advantages, returns = self.calculate_advantages(buffer, last_value)
        value_variance = np.var(returns)
        explained_variance = float('nan')
        if value_variance > 1e-8:
            explained_variance = 1.0 - np.var(returns - np.array(buffer.values)) / value_variance

        states = {
            key: torch.as_tensor(np.stack([s[key] for s in buffer.states]),
                                 dtype=torch.float32, device=self.device)
            for key in OBS_KEYS
        }
        actions = torch.as_tensor(np.stack(buffer.actions), dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(buffer.log_probs, dtype=torch.float32, device=self.device)
        advantage = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        targets = torch.tensor(returns, dtype=torch.float32, device=self.device)
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)

        kl_values = []
        clip_values = []
        actor_updates = 0
        actor_stopped = False
        indices = np.arange(len(buffer))

        for _ in range(PPO_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, len(buffer), BATCH_SIZE):
                batch_ids = indices[start:start + BATCH_SIZE]
                obs_batch = {key: value[batch_ids] for key, value in states.items()}

                # Stop actor updates when the KL limit is reached.
                if not actor_stopped:
                    mean = self.actor.predict_raw(obs_batch)
                    new_log_probs = self.policy.log_prob(mean, actions[batch_ids])
                    log_ratio = (new_log_probs - old_log_probs[batch_ids]).clamp(-30, 30)
                    ratio = torch.exp(log_ratio)
                    kl = ((ratio.detach() - 1) - log_ratio.detach()).mean().item()
                    kl_values.append(kl)

                    if kl > TARGET_KL:
                        actor_stopped = True
                    else:
                        clip_values.append(((ratio.detach() - 1).abs() > PPO_CLIP).float().mean().item())
                        unclipped_gain = ratio * advantage[batch_ids]
                        clipped_gain = torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * advantage[batch_ids]
                        actor_loss = -torch.minimum(unclipped_gain, clipped_gain).mean()

                        self.actor_optimizer.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(
                            list(self.actor.parameters()) + list(self.policy.parameters()), 0.5
                        )
                        self.actor_optimizer.step()
                        with torch.no_grad():
                            self.policy.log_std.clamp_(math.log(0.005), math.log(1.0))
                        actor_updates += 1

                predicted_values = self.critic(obs_batch)
                critic_loss = (predicted_values - targets[batch_ids]).square().mean()
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

        buffer.clear()
        return {
            'kl': float(np.mean(kl_values)) if kl_values else float('nan'),
            'clip_fraction': float(np.mean(clip_values)) if clip_values else float('nan'),
            'explained_variance': float(explained_variance),
            'actor_updates': actor_updates,
            'early_stop': actor_stopped,
        }
