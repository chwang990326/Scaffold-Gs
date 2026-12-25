"""Pre-rasterization features for lightweight per-view Gaussian ranking."""

import math

import torch
from torch import nn


def budget_features(camera, xyz, opacity, scaling):
    depth = xyz @ camera.world_view_transform[:3, 2] + camera.world_view_transform[3, 2]
    safe_depth = depth.clamp_min(0.2)
    projection = camera.full_proj_transform
    clip_xy = xyz @ projection[:3, :2] + projection[3, :2]
    clip_w = xyz @ projection[:3, 3] + projection[3, 3]
    screen = (clip_xy / clip_w.abs().clamp_min(1e-5)[:, None]).abs().clamp_max(4)
    scales = scaling.sort(dim=-1).values.clamp_min(1e-8)
    focal_x = camera.image_width / (2 * math.tan(camera.FoVx / 2))
    focal_y = camera.image_height / (2 * math.tan(camera.FoVy / 2))
    log_area = scales[:, 1].log() + scales[:, 2].log() + math.log(focal_x * focal_y) - 2 * safe_depth.log()
    log_alpha = opacity[:, 0].clamp_min(1e-8).log()
    features = torch.stack((
        log_alpha, log_area, safe_depth.log(), scales[:, 2].log() - scales[:, 0].log(),
        screen[:, 0], screen[:, 1], depth.gt(0.2).float(),
    ), dim=1)
    return features


class GaussianBudgetRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(7))
        self.register_buffer("feature_scale", torch.ones(7))
        self.score = nn.Sequential(nn.Linear(7, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, features):
        return self.score((features - self.feature_mean) / self.feature_scale).squeeze(-1)
