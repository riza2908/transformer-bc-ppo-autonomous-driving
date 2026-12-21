import math
import torch
from torch import nn
from settings import (MAX_SPEED, MAX_ACCEL, MAX_BRAKE, MAX_CURVATURE,
                      MAX_LATERAL_ACCEL, WAYPOINT_DT, PRED_LEN)


# Feature scales must match the observation format.
EGO_SCALE = [5.0, 3.0, 0.5, 4.0]

AGENT_SCALE = [80.0, 20.0, 5.0, 5.0, 1.0, 1.0, 1.0]

ROAD_SCALE = [80.0, 20.0, 1.0, 1.0, 5.0, 1.0, 1.0]

CRITIC_ROAD_SCALE = [80.0, 20.0, 1.0, 1.0, 5.0, 1.0, 5.0, 1.0]


def divide_by_scale(values, scales):
    scale_tensor = torch.tensor(scales, dtype=values.dtype, device=values.device)
    return values / scale_tensor


class TrajectoryTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_size = 128
        self.pred_len = PRED_LEN

        self.ego_encoder = nn.Sequential(
            nn.Linear(10 * 4, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.agent_encoder = nn.Sequential(
            nn.Linear(10 * 7, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.map_encoder = nn.Sequential(
            nn.Linear(7, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.map_type_embedding = nn.Embedding(6, hidden_size)
        self.ego_token_type = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.agent_token_type = nn.Parameter(torch.zeros(1, 1, hidden_size))

        encoder = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=256,
            dropout=0.1, batch_first=True,
        )
        self.scene_transformer = nn.TransformerEncoder(
            encoder, num_layers=2, enable_nested_tensor=False,
        )

        self.future_queries = nn.Parameter(torch.randn(1, self.pred_len, hidden_size) * 0.02)
        decoder = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=256,
            dropout=0.1, batch_first=True,
        )
        self.trajectory_decoder = nn.TransformerDecoder(decoder, num_layers=2)
        self.output_head = nn.Linear(hidden_size, 2)

        nn.init.normal_(self.output_head.weight, mean=0.0, std=0.001)
        with torch.no_grad():
            self.output_head.bias.copy_(torch.tensor([0.5, 0.0]))

    def forward(self, obs):
        return self.decode_trajectory(self.predict_raw(obs), obs['ego_history'][:, -1, 0])

    def predict_raw(self, obs):
        ego = obs['ego_history'].float()
        agents = obs['agent_history'].float()
        road = obs['road_points'].float()
        batch_size = ego.shape[0]

        ego = divide_by_scale(ego, EGO_SCALE)
        ego_token = self.ego_encoder(ego.reshape(batch_size, -1)).unsqueeze(1)
        ego_token = ego_token + self.ego_token_type

        agent_exists = agents[..., 6].amax(dim=1) > 0.5
        agents = divide_by_scale(agents, AGENT_SCALE)
        agents = agents.permute(0, 2, 1, 3).reshape(batch_size, 4, -1)
        agent_tokens = self.agent_encoder(agents) + self.agent_token_type

        road_exists = road[..., 7] > 0.5
        road_numbers = road[..., [0, 1, 2, 3, 4, 5, 7]]
        road_numbers = divide_by_scale(road_numbers, ROAD_SCALE)

        # Road type is a categorical feature.
        road_type = road[..., 6].long().clamp(0, 5)
        map_tokens = self.map_encoder(road_numbers) + self.map_type_embedding(road_type)

        all_tokens = torch.cat([ego_token, agent_tokens, map_tokens], dim=1)
        ignore_token = torch.cat([
            torch.zeros(batch_size, 1, dtype=torch.bool, device=ego.device),
            ~agent_exists,
            ~road_exists,
        ], dim=1)
        scene = self.scene_transformer(all_tokens, src_key_padding_mask=ignore_token)

        queries = self.future_queries.expand(batch_size, -1, -1)
        decoded = self.trajectory_decoder(
            tgt=queries, memory=scene, memory_key_padding_mask=ignore_token,
        )
        return self.output_head(decoded)

    def decode_trajectory(self, raw, initial_speed):
        dt = WAYPOINT_DT
        speed = initial_speed.float().clamp(min=0.0)
        x = torch.zeros_like(speed)
        y = torch.zeros_like(speed)
        yaw = torch.zeros_like(speed)
        points = []
        for i in range(self.pred_len):
            acceleration = torch.tanh(raw[:, i, 0])
            acceleration = torch.where(acceleration >= 0, acceleration * MAX_ACCEL, acceleration * MAX_BRAKE)

            upper = torch.maximum(torch.full_like(speed, MAX_SPEED), speed - MAX_BRAKE * dt)
            next_speed = torch.minimum((speed + acceleration * dt).clamp(min=0.0), upper)
            distance = (speed + next_speed) * 0.5 * dt
            max_speed = torch.maximum(speed, next_speed)
            curvature_limit = (MAX_LATERAL_ACCEL / (max_speed.square() + 1e-6)).clamp(max=MAX_CURVATURE)
            curvature = torch.tanh(raw[:, i, 1]) * curvature_limit
            delta_yaw = curvature * distance

            # Integrate the arc using average speed and constant curvature.
            chord = distance * torch.sinc(delta_yaw / (2.0 * math.pi))
            x = x + chord * torch.cos(yaw + 0.5 * delta_yaw)
            y = y + chord * torch.sin(yaw + 0.5 * delta_yaw)
            yaw = yaw + delta_yaw
            speed = next_speed
            points.append(torch.stack([x, y, speed], dim=-1))
        return torch.stack(points, dim=1)
