import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class CBAM(nn.Module):
    def __init__(self, gate_channels):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_channels, gate_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(gate_channels // 8, gate_channels, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        ch_att = self.channel_att(x)
        x = x * ch_att
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        sp_att = self.spatial_att(torch.cat([max_pool, avg_pool], dim=1))
        return x * sp_att


class MultiScaleFusion(nn.Module):
    def __init__(self, in_channels=(64, 32, 16), out_channels=16, out_size=(256, 256)):
        super().__init__()
        self.out_size = out_size

        self.low_proj = nn.Sequential(
            nn.Conv2d(in_channels[0], 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.mid_enhance = nn.Sequential(
            nn.Conv2d(in_channels[1], 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            CBAM(gate_channels=32),
            nn.Conv2d(32, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.high_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((64, 64)),
            nn.Conv2d(in_channels[2], 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat_low, feat_mid, feat_high):
        f_low = self.low_proj(feat_low)
        f_mid = self.mid_enhance(feat_mid)
        f_high = self.high_proj(feat_high)

        f_low = F.interpolate(f_low, size=self.out_size, mode="bilinear", align_corners=False)
        f_mid = F.interpolate(f_mid, size=self.out_size, mode="bilinear", align_corners=False)
        f_high = F.interpolate(f_high, size=self.out_size, mode="bilinear", align_corners=False)

        fused = torch.cat([f_low, f_mid, f_high], dim=1)
        fused = self.fusion(fused)  # (B,16,256,256)
        return fused


class RLEncoder(nn.Module):
    """Shared encoder for Actor-Critic."""
    def __init__(self, in_channels=19):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),   # -> (64,128,128)
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),          # -> (128,64,64)
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),         # -> (256,32,32)
            nn.ReLU(inplace=True)
        )
        self.attention = nn.Sequential(
            nn.Conv2d(256, 1, 1),   # -> (1,32,32)
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.conv_layers(x)      # (B,256,32,32)
        attn = self.attention(feat)     # (B,1,32,32)
        return feat * attn              # broadcast -> (B,256,32,32)


class DiscreteActorHead(nn.Module):
    """
    Actor head for discrete actions.
    Outputs pixel-wise logits with K=6 actions:
    [-0.5, -0.2, -0.1, +0.1, +0.2, +0.5]
    """
    def __init__(self, num_actions=6):
        super().__init__()
        self.num_actions = int(num_actions)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # -> (128,64,64)
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # -> (64,128,128)
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # -> (32,256,256)
            nn.ReLU(inplace=True),
            nn.Conv2d(32, self.num_actions, 3, padding=1)          # -> (6,256,256) logits
        )

    def forward(self, x):
        return self.decoder(x)  # (B,6,256,256)


class CriticHeadGAP(nn.Module):
    """Lightweight critic using global average pooling (recommended)."""
    def __init__(self):
        super().__init__()
        self.spatial_path = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),   # -> (512,32,32)
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))         # -> (512,1,1)
        )
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.spatial_path(x)        # (B,512,1,1)
        x = x.view(x.size(0), -1)       # (B,512)
        return self.fc(x)               # (B,1)


class PPONetwork(nn.Module):
    """
    Discrete-action PPO network (pixel-wise Categorical policy).
    Action set A={±0.1, ±0.2, ±0.5} (no zero action).
    """
    def __init__(self):
        super().__init__()
        self.encoder = RLEncoder(in_channels=19)
        self.actor = DiscreteActorHead(num_actions=6)
        self.critic = CriticHeadGAP()

        # Mapping indices -> action deltas (no zero)
        self.register_buffer(
            "action_values",
            torch.tensor([-0.5, -0.2, -0.1, 0.1, 0.2, 0.5], dtype=torch.float32)
        )

    def _ids_to_delta(self, action_ids: torch.Tensor) -> torch.Tensor:
        """
        action_ids: (B,H,W) int64
        returns: (B,1,H,W) float
        """
        delta = self.action_values[action_ids]   # (B,H,W)
        return delta.unsqueeze(1)                # (B,1,H,W)

    def forward(self, fused_feat, pred_map, conf_map, sc_map):
        """
        fused_feat: (B,16,256,256)
        pred_map : (B,1,256,256)
        conf_map : (B,1,256,256)
        sc_map   : (B,1,256,256)

        returns:
          action_ids: (B,H,W)  int64
          delta_map : (B,1,H,W)
          logp_map  : (B,H,W)
          ent_map   : (B,H,W)
          values    : (B,1)
        """
        state = torch.cat([fused_feat, pred_map, conf_map, sc_map], dim=1)  # (B,19,256,256)
        shared_feat = self.encoder(state)                                   # (B,256,32,32)

        values = self.critic(shared_feat)                                   # (B,1)
        logits = self.actor(shared_feat)                                    # (B,6,256,256)

        B, K, H, W = logits.shape
        logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, K)             # (B*H*W, K)
        dist = Categorical(logits=logits_flat)

        action_ids_flat = dist.sample()                                     # (B*H*W,)
        logp_flat = dist.log_prob(action_ids_flat)                          # (B*H*W,)
        ent_flat = dist.entropy()                                           # (B*H*W,)

        action_ids = action_ids_flat.view(B, H, W)                          # (B,H,W)
        logp_map = logp_flat.view(B, H, W)
        ent_map = ent_flat.view(B, H, W)

        delta_map = self._ids_to_delta(action_ids)                          # (B,1,H,W)
        return action_ids, delta_map, logp_map, ent_map, values

    def evaluate_actions(self, fused_feat, pred_map, conf_map, sc_map, action_ids):
        """
        PPO update: compute log_probs/entropy/value for given action_ids.
        action_ids: (B,H,W) int64
        returns:
          logp_map: (B,H,W)
          ent_map : (B,H,W)
          values  : (B,1)
        """
        state = torch.cat([fused_feat, pred_map, conf_map, sc_map], dim=1)  # (B,19,256,256)
        shared_feat = self.encoder(state)                                   # (B,256,32,32)

        values = self.critic(shared_feat)                                   # (B,1)
        logits = self.actor(shared_feat)                                    # (B,6,256,256)

        B, K, H, W = logits.shape
        logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, K)             # (B*H*W, K)
        dist = Categorical(logits=logits_flat)

        action_flat = action_ids.reshape(-1)                                # (B*H*W,)
        logp_flat = dist.log_prob(action_flat)
        ent_flat = dist.entropy()

        logp_map = logp_flat.view(B, H, W)
        ent_map = ent_flat.view(B, H, W)
        return logp_map, ent_map, values