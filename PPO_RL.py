import torch
import torch.nn as nn
import torch.nn.functional as F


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
        fused = self.fusion(fused)
        return fused


class RLEncoder(nn.Module):
    def __init__(self, in_channels=19):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        self.attention = nn.Sequential(
            nn.Conv2d(256, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        attn = self.attention(x)
        return x * attn


class ActorHead(nn.Module):
    def __init__(self, max_delta=0.2):
        super().__init__()
        self.max_delta = float(max_delta)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.decoder(x) * self.max_delta


class CriticHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_path = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.MaxPool2d(2),
            nn.ReLU(inplace=True)
        )
        self.fc = nn.Sequential(
            nn.Linear(512 * 16 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.spatial_path(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class PPONetwork(nn.Module):
    def __init__(self, max_delta=0.2, init_log_std=0.0):
        super().__init__()
        self.encoder = RLEncoder(in_channels=19)
        self.actor = ActorHead(max_delta=max_delta)
        self.critic = CriticHead()
        self.log_std = nn.Parameter(torch.full((1, 1, 1, 1), float(init_log_std)))

    def forward(self, fused_feat, pred_map, conf_map, sc_map):
        state = torch.cat([fused_feat, pred_map, conf_map, sc_map], dim=1)
        shared_feat = self.encoder(state)
        values = self.critic(shared_feat)
        mean = self.actor(shared_feat)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        actions = dist.rsample()
        actions = torch.clamp(actions, -self.actor.max_delta, self.actor.max_delta)
        log_probs = dist.log_prob(actions)
        return actions, log_probs, values, dist

    def evaluate_actions(self, state, actions):
        fused_feat, pred_map, conf_map, sc_map = state
        state_tensor = torch.cat([fused_feat, pred_map, conf_map, sc_map], dim=1)
        shared_feat = self.encoder(state_tensor)
        mean = self.actor(shared_feat)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        values = self.critic(shared_feat)
        return log_probs, entropy, values