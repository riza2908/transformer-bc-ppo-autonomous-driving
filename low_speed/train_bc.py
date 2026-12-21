import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset

from model import TrajectoryTransformer

OBS_KEYS = ('ego_history', 'agent_history', 'road_points')


class ExpertDataset(Dataset):
    def __init__(self, filename):
        with np.load(filename) as file:
            self.observations = {
                key: torch.tensor(file[key], dtype=torch.float32)
                for key in OBS_KEYS
            }
            self.targets = torch.tensor(file['target_trajectory'], dtype=torch.float32)
            self.episode_ids = file['episode_id'].copy()
            self.buckets = file['bucket'].copy()
            if 'target_times_s' not in file:
                raise ValueError('Missing target_times_s. Collect the five-waypoint dataset again.')
            times = file['target_times_s']

        expected = np.array([0.4, 0.8, 1.2, 1.6, 2.0])
        if not np.allclose(times, expected):
            raise ValueError('Target times must be [0.4, 0.8, 1.2, 1.6, 2.0] s')
        if self.targets.ndim != 3 or self.targets.shape[1:] != (5, 3):
            raise ValueError('Target shape must be (N, 5, 3)')
        if len(self.targets) == 0 or not torch.isfinite(self.targets).all():
            raise ValueError('Dataset is empty or contains non-finite targets')
        if self.targets[..., 2].max() > 5.05 or self.observations['ego_history'][..., 0].max() > 5.05:
            raise ValueError('Expected a low-speed dataset. Run collect_data.py again.')

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        obs = {key: self.observations[key][i] for key in OBS_KEYS}
        return obs, self.targets[i]


def split_dataset(dataset, seed):
    episode_ids = np.unique(dataset.episode_ids)
    if len(episode_ids) < 2:
        raise ValueError('At least two expert episodes are required')
    rng = np.random.default_rng(seed)
    rng.shuffle(episode_ids)
    val_count = max(1, min(len(episode_ids) - 1, round(0.2 * len(episode_ids))))
    # Split by episode, not by overlapping observation windows.
    val_episodes = episode_ids[:val_count]

    is_val = np.isin(dataset.episode_ids, val_episodes)
    train_indices = np.where(~is_val)[0].tolist()
    val_indices = np.where(is_val)[0].tolist()
    print(f'Train {len(train_indices)} samples, val {len(val_indices)} samples')
    print(f'Lateral fraction train={dataset.buckets[train_indices].mean():.1%}; '
          f'val={dataset.buckets[val_indices].mean():.1%}')
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    huber = nn.HuberLoss(delta=1.0)
    total_loss = 0.0
    dx_sum = dy_sum = speed_sum = 0.0
    count = 0

    for obs, target in loader:
        obs = {key: tensor.to(device) for key, tensor in obs.items()}
        target = target.to(device)
        with torch.set_grad_enabled(training):
            pred = model(obs)
            dx_loss = huber(pred[..., 0], target[..., 0])
            dy_loss = huber(pred[..., 1], target[..., 1])
            speed_loss = huber(pred[..., 2], target[..., 2])

            per_point = nn.functional.huber_loss(pred, target, reduction='none')
            per_sample = (per_point[..., 0] + 3.0 * per_point[..., 1] + per_point[..., 2]).mean(dim=1)
            # Give extra weight to low-speed startup samples.
            weights = 1.0 + 4.0 * (obs['ego_history'][:, -1, 0] < 1.0).float()
            loss = (per_sample * weights).sum() / weights.sum()

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        batch_size = len(target)
        total_loss += loss.item() * batch_size
        dx_sum += dx_loss.item() * batch_size
        dy_sum += dy_loss.item() * batch_size
        speed_sum += speed_loss.item() * batch_size
        count += batch_size

    return (total_loss / count, dx_sum / count, dy_sum / count, speed_sum / count)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = ExpertDataset(args.data)
    train_data, val_data = split_dataset(dataset, args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    model = TrajectoryTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    checkpoint = Path(args.output)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    log_file = checkpoint.with_suffix('.csv')
    history = []
    best_val = float('inf')
    print('BC training on:', device)

    for epoch in range(1, args.epochs + 1):
        train_losses = run_epoch(model, train_loader, device, optimizer)
        val_losses = run_epoch(model, val_loader, device)
        scheduler.step()

        row = {
            'epoch': epoch, 'train_loss': train_losses[0], 'val_loss': val_losses[0],
            'val_dx': val_losses[1], 'val_dy': val_losses[2],
            'val_speed': val_losses[3],
        }
        history.append(row)
        with open(log_file, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        print(f'Epoch {epoch}/{args.epochs}: train={train_losses[0]:.3f}, '
              f'val={val_losses[0]:.3f}, dy={val_losses[2]:.3f}')
        if val_losses[0] < best_val:
            best_val = val_losses[0]
            torch.save(model.state_dict(), checkpoint)
            print('  Saved best BC checkpoint:', checkpoint)


def main():
    parser = argparse.ArgumentParser(description='Train Transformer with BC')
    parser.add_argument('--data', default='data/expert_dataset_low_speed_recovery.npz')
    parser.add_argument('--output', default='best_transformer_low_speed_recovery.pth')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
