"""Training-time statistics and gates for semantic Scaffold-GS density control."""

import torch
import torch.nn.functional as F
from torch import nn


class HierarchicalDensity(nn.Module):
    def __init__(self, model, options):
        super().__init__()
        self.options = options
        self.gates_only = getattr(options, "density_gates_only", False)
        self.active = False
        self.semantic_dim = model._semantic_features.shape[1] if model._semantic_features.ndim == 2 else 0
        self.semantic = nn.Sequential(nn.Linear(self.semantic_dim + 2, 16), nn.ReLU())
        self.geometry = nn.Sequential(nn.Linear(9, 16), nn.ReLU())
        self.rendering = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
        self.anchor_head = nn.Linear(48, 1)
        self.offset_head = nn.Sequential(nn.Linear(53, 24), nn.ReLU(), nn.Linear(24, 1))
        for head in (self.anchor_head, self.offset_head[-1]):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, 4.0)

        count, offsets = model._offset.shape[:2]
        # Anchor columns: opacity, visibility, residual, expert gain, semantic contrast,
        # frustum observations, second view seen, ablation observations, retention EMA.
        self.register_buffer("anchor_stats", model.get_anchor.new_zeros((count, 9)))
        # Offset columns: opacity, visibility, retention EMA.
        self.register_buffer("offset_stats", model.get_anchor.new_zeros((count, offsets, 3)))
        self.register_buffer("first_view", torch.full((count,), -1, dtype=torch.long, device=model.get_anchor.device))

    @torch.no_grad()
    def refresh_neighbors(self, model):
        from scipy.spatial import cKDTree

        semantics = model._semantic_features
        if len(semantics) < 2 or self.semantic_dim == 0:
            return
        xyz = model.get_anchor.detach().cpu().numpy()
        tree = cKDTree(xyz)
        features = F.normalize(semantics.detach(), dim=-1)
        confidence = model._semantic_confidence.clamp(0, 1) * (semantics.norm(dim=-1) > 0)
        for start in range(0, len(xyz), 16384):
            end = min(start + 16384, len(xyz))
            ids = torch.arange(start, end, device=features.device)
            neighbors = tree.query(xyz[start:end], k=min(9, len(xyz)))[1]
            neighbors = torch.as_tensor(neighbors, device=features.device)
            weight = confidence[neighbors] * (neighbors != ids[:, None])
            distance = (1 - (features[ids, None] * features[neighbors]).sum(-1)).clamp(0, 2) / 2
            self.anchor_stats[ids, 4] = confidence[ids] * (distance * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)

    def gates(self, model, ids):
        stats = self.anchor_stats[ids]
        offsets = model._offset[ids].detach()
        offset_stats = self.offset_stats[ids, :, :2]
        semantics = model._semantic_features[ids].detach() if self.semantic_dim else stats[:, :0]
        confidence = model._semantic_confidence[ids, None].detach().clamp(0, 1)
        semantic = self.semantic(torch.cat((F.normalize(semantics, dim=-1) * confidence, confidence, stats[:, 4:5]), dim=1))
        xyz = model.get_anchor[ids].detach().tanh()
        geometry = self.geometry(torch.cat((xyz, model._scaling[ids].detach().tanh()), dim=1))
        rendering = self.rendering(torch.stack((stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]), dim=1))
        fused = torch.cat((semantic, geometry, rendering), dim=1)
        anchor = self.anchor_head(fused).sigmoid()
        per_offset = torch.cat((fused[:, None].expand(-1, offsets.shape[1], -1), offsets.tanh(), offset_stats), dim=-1)
        return anchor, self.offset_head(per_offset).squeeze(-1).sigmoid()

    @torch.no_grad()
    def observe(self, ids, opacity, selected, visible, camera_id, residual, expert_gain, ablated, scores):
        prior = self.anchor_stats[ids]
        raw = opacity.detach().reshape_as(selected).clamp(0, 1)
        hits = torch.zeros_like(selected)
        hits[selected] = visible
        observed = hits.any(dim=1)
        anchor_score, offset_scores = scores
        first_observation = prior[:, 5] == 0
        offsets = self.offset_stats[ids]
        offsets[..., 0] = torch.lerp(offsets[..., 0], raw, 0.1)
        offsets[..., 1] = torch.lerp(offsets[..., 1], hits.float(), 0.1)
        offset_average = torch.where(first_observation[:, None], offset_scores, torch.lerp(offsets[..., 2], offset_scores, 0.15))
        offsets[..., 2] = offset_average
        self.offset_stats[ids] = offsets
        prior[:, 0] = torch.lerp(prior[:, 0], raw.mean(dim=1), 0.1)
        prior[:, 1] = torch.lerp(prior[:, 1], hits.float().mean(dim=1), 0.1)
        prior[:, 2] = torch.where(observed, torch.lerp(prior[:, 2], residual, 0.1), prior[:, 2])
        first_measurement = prior[:, 7] == 0
        gain = torch.where(first_measurement, expert_gain, torch.lerp(prior[:, 3], expert_gain, 0.2))
        prior[:, 3] = torch.where(ablated, gain, prior[:, 3])
        prior[:, 7] += ablated
        anchor_average = torch.where(first_observation, anchor_score[:, 0], torch.lerp(prior[:, 8], anchor_score[:, 0], 0.15))
        prior[:, 8] = anchor_average
        # Prefiltered anchors can be observed even when all their opacities are nonpositive.
        prior[:, 5] += 1
        first = self.first_view[ids]
        prior[:, 6] = torch.maximum(prior[:, 6], ((first >= 0) & (first != camera_id)).float())
        self.first_view[ids] = torch.where(first < 0, camera_id, first)
        self.anchor_stats[ids] = prior

    def extend(self, count):
        self.anchor_stats = torch.cat((self.anchor_stats, self.anchor_stats.new_zeros((count, self.anchor_stats.shape[1]))))
        self.offset_stats = torch.cat((self.offset_stats, self.offset_stats.new_zeros((count, *self.offset_stats.shape[1:]))))
        self.first_view = torch.cat((self.first_view, self.first_view.new_full((count,), -1)))

    def retain_anchors(self, keep):
        self.anchor_stats = self.anchor_stats[keep]
        self.offset_stats = self.offset_stats[keep]
        self.first_view = self.first_view[keep]

    @torch.no_grad()
    def all_gates(self, model):
        scores = [self.gates(model, ids) for ids in torch.arange(len(self.first_view), device=self.first_view.device).split(16384)]
        return tuple(torch.cat(parts) for parts in zip(*scores))

    @torch.no_grad()
    def freeze(self, model, protected=None):
        if not self.active:
            return torch.zeros_like(self.first_view, dtype=torch.bool), torch.ones_like(self.offset_stats[..., 0])
        anchor, offsets = self.all_gates(model)
        options = self.options
        stats = self.anchor_stats
        observed = (stats[:, 5] >= options.density_min_observations) & (stats[:, 6] > 0)
        low_offsets = torch.maximum(offsets, self.offset_stats[..., 2]) < options.density_offset_threshold
        keep = ~low_offsets | ~observed[:, None]
        rows = torch.arange(len(keep), device=keep.device)
        best = (offsets * (self.offset_stats[..., 0] + 1e-6)).argmax(dim=1)
        restore = ~keep.any(dim=1)
        keep[rows[restore], best[restore]] = True
        prune = (
            observed & (torch.maximum(anchor[:, 0], stats[:, 8]) < options.density_anchor_threshold)
            & low_offsets.all(dim=1)
        )
        if not self.gates_only:
            prune &= stats[:, 3] < options.density_expert_protection
        if protected is not None:
            prune[protected] = False
        # Keep a renderable scene even when all scores fall below the thresholds.
        if prune.all():
            prune[anchor[:, 0].argmax()] = False
        return prune, (anchor * offsets * keep)[~prune]


@torch.no_grad()
def observe_view(controller, probe, camera_id, rendered, target, opacity, selected, visible, radii, anchor_mask):
    ids = anchor_mask.nonzero(as_tuple=True)[0]
    selected = selected.reshape(len(ids), controller.offset_stats.shape[1])
    rows = selected.nonzero(as_tuple=True)[0]
    observed_rows = rows[visible]
    pixel = probe["pixels"][visible]
    radius = radii[visible, None].float() * 0.5
    stencil = pixel.new_tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    positions = (pixel[:, None] + radius[:, None] * stencil).round().long()
    height, width = target.shape[-2:]
    x, y = positions.unbind(dim=-1)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x.clamp(0, width - 1), y.clamp(0, height - 1)
    error = (rendered - target).abs().mean(dim=0)
    values = error[y, x]

    def aggregate(samples, mask):
        sums = opacity.new_zeros(len(ids)).index_add_(0, observed_rows, (samples * mask).sum(dim=1))
        counts = opacity.new_zeros(len(ids)).index_add_(0, observed_rows, mask.sum(dim=1).to(opacity))
        return sums / counts.clamp_min(1), counts > 0

    residual, _ = aggregate(values, valid)
    gain = torch.zeros_like(residual)
    ablated = torch.zeros_like(residual, dtype=torch.bool)
    if "counterfactual" in probe:
        base_error = (probe["counterfactual"] - target).abs().mean(dim=0)
        gain, ablated = aggregate(base_error[y, x] - values, valid & probe["ablated"][visible, None])
        gain = gain.clamp_min(0)
    controller.observe(ids, opacity, selected, visible, camera_id, residual, gain, ablated, probe["scores"])
