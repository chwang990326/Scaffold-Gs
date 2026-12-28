"""Pre-rasterization features for lightweight per-view Gaussian ranking."""

import math

import torch
from torch import nn


def _project_budget_geometry(camera, xyz, scaling):
    depth = xyz @ camera.world_view_transform[:3, 2] + camera.world_view_transform[3, 2]
    safe_depth = depth.clamp_min(0.2)
    projection = camera.full_proj_transform
    clip_xy = xyz @ projection[:3, :2] + projection[3, :2]
    clip_w = xyz @ projection[:3, 3] + projection[3, 3]
    screen = clip_xy / clip_w.abs().clamp_min(1e-5)[:, None]
    scales = scaling.sort(dim=-1).values.clamp_min(1e-8)
    focal_x = camera.image_width / (2 * math.tan(camera.FoVx / 2))
    focal_y = camera.image_height / (2 * math.tan(camera.FoVy / 2))
    log_area = scales[:, 1].log() + scales[:, 2].log() + math.log(focal_x * focal_y) - 2 * safe_depth.log()
    return depth, screen, log_area, scales


def budget_features(camera, xyz, opacity, scaling):
    depth, screen, log_area, scales = _project_budget_geometry(camera, xyz, scaling)
    screen = screen.abs().clamp_max(4)
    log_alpha = opacity[:, 0].clamp_min(1e-8).log()
    features = torch.stack((
        log_alpha, log_area, depth.clamp_min(0.2).log(), scales[:, 2].log() - scales[:, 0].log(),
        screen[:, 0], screen[:, 1], depth.gt(0.2).float(),
    ), dim=1)
    return features


def coarse_occlusion_scores(camera, xyz, opacity, scaling, tile_size=16, depth_bins=64, stage_timer=None):
    """Estimate front-layer attenuation with one screen tile and depth bin per candidate."""
    if stage_timer is not None:
        stage_timer("projection")
    depth, screen, log_area, _ = _project_budget_geometry(camera, xyz, scaling)
    if stage_timer is not None:
        stage_timer("tile_statistics")
    alpha = opacity[:, 0]
    usable = (depth > 0.2) & (alpha >= 1.0 / 255)
    on_screen = (screen.abs() < 1).all(dim=1)
    width, height = camera.image_width, camera.image_height
    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size
    pixels = (screen.clamp(-1, 1) + 1) * screen.new_tensor([width / 2, height / 2])
    tiles = (pixels / tile_size).long()
    tile_ids = tiles[:, 1].clamp_max(tiles_y - 1) * tiles_x + tiles[:, 0].clamp_max(tiles_x - 1)

    log_depth = depth.clamp_min(0.2).log()
    depth_min = math.log(0.2)
    depth_span = (log_depth.amax() - depth_min).clamp_min(1e-6)
    layer = ((log_depth - depth_min) / depth_span * depth_bins).long().clamp(0, depth_bins - 1)
    flat_ids = tile_ids * depth_bins + layer

    # Average opacity over a tile; saturate coverage for splats larger than the tile.
    area_ratio = (log_area + math.log(2 * math.pi / (tile_size * tile_size))).clamp_max(8).exp()
    coverage = -torch.expm1(-area_ratio)
    tile_alpha = torch.where(usable & on_screen, alpha * coverage, 0).clamp(0, 0.99)
    thickness = -torch.log1p(-tile_alpha)
    histogram = thickness.new_zeros(tiles_x * tiles_y * depth_bins)
    histogram.scatter_add_(0, flat_ids, thickness)
    histogram = histogram.reshape(-1, depth_bins)
    # Candidates in the same depth bin do not attenuate one another.
    front = (histogram.cumsum(dim=1) - histogram)[tile_ids, layer]
    front = torch.where(on_screen, front, 0)
    score = alpha.clamp_min(1e-8).log() + log_area - front
    return score.masked_fill(~usable, -torch.inf)


class GaussianBudgetRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(7))
        self.register_buffer("feature_scale", torch.ones(7))
        self.score = nn.Sequential(nn.Linear(7, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, features):
        return self.score((features - self.feature_mean) / self.feature_scale).squeeze(-1)
