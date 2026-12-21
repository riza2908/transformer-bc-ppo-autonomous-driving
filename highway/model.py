import math
import torch
from torch import nn
from torch.nn import functional as F


# Fixed feature scales, in observation column order.
EGO_SCALE = [35.0, 5.0, 0.5, 4.0]


AGENT_SCALE = [80.0, 20.0, 30.0, 15.0, 1.0, 1.0, 1.0]


ROAD_SCALE = [80.0, 20.0, 1.0, 1.0, 40.0, 1.0, 1.0]


CRITIC_ROAD_SCALE = [80.0, 20.0, 1.0, 1.0, 40.0, 1.0, 5.0, 1.0]


def divide_by_scale(values, scales):
    scale_tensor = torch.tensor(scales, dtype=values.dtype, device=values.device)
    return values / scale_tensor


class TrajectoryTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_size = 128
        self.pred_len = 5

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

        self.future_queries = nn.Parameter(torch.randn(1, 5, hidden_size) * 0.02)
        decoder = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=256,
            dropout=0.1, batch_first=True,
        )
        self.trajectory_decoder = nn.TransformerDecoder(decoder, num_layers=2)
        self.output_head = nn.Linear(hidden_size, 3)

        nn.init.normal_(self.output_head.weight, mean=0.0, std=0.001)
        with torch.no_grad():
            self.output_head.bias.copy_(torch.tensor([
                math.log(math.expm1(10.0)), 0.0, math.log(25.0 / 15.0)
            ]))

    def forward(self, obs):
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

        # Map type uses an embedding instead of numerical scaling.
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
        raw = self.output_head(decoded)

        # Positive increments keep x increasing across the predicted waypoints.
        dx = torch.cumsum(F.softplus(raw[..., 0]) + 0.05, dim=1)
        dy = raw[..., 1]
        speed = 40.0 * torch.sigmoid(raw[..., 2])
        return torch.stack([dx, dy, speed], dim=-1)
