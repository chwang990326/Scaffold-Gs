#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import torch
from einops import repeat

import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from gaussian_renderer.budget_scoring import budget_features, coarse_occlusion_scores
from scene.gaussian_model import GaussianModel

def _budget_keep(scores, budget):
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep[scores.topk(budget, sorted=False).indices] = True
    return keep


def _predict_gaussian_colors(pc, inputs, cluster_ids, visible_mask, stage_timer, shared_expert_indices=False):
    options = {"shared_expert_indices": True} if shared_expert_indices else {}
    if stage_timer is not None:
        if getattr(stage_timer, "profile_color", False):
            stage_timer("expert_routing")
            return pc.predict_color(inputs, cluster_ids, visible_mask=visible_mask, color_timer=stage_timer, **options)
        stage_timer("color_prediction")
    return pc.predict_color(inputs, cluster_ids, visible_mask=visible_mask, **options)


def generate_neural_gaussians(viewpoint_camera, pc : GaussianModel, visible_mask=None, is_training=False, density_probe=None, gaussian_budget=None, budget_ranking="gated_opacity", stage_timer=None, deferred_color=None, budget_selection=None, shared_expert_indices=False):
    ## view frustum filtering for acceleration    
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device = pc.get_anchor.device)
    
    feat = pc._anchor_feat[visible_mask]
    anchor = pc.get_anchor[visible_mask]
    grid_offsets = pc._offset[visible_mask]
    grid_scaling = pc.get_scaling[visible_mask]

    ## get view properties for anchor
    ob_view = anchor - viewpoint_camera.camera_center
    # dist
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    # view
    ob_view = ob_view / ob_dist

    ## view-adaptive feature
    if pc.use_feat_bank:
        cat_view = torch.cat([ob_view, ob_dist], dim=1)
        
        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1) # [n, 1, 3]

        ## multi-resolution feat
        feat = feat.unsqueeze(dim=-1)
        feat = feat[:,::4, :1].repeat([1,4,1])*bank_weight[:,:,:1] + \
            feat[:,::2, :1].repeat([1,2,1])*bank_weight[:,:,1:2] + \
            feat[:,::1, :1]*bank_weight[:,:,2:]
        feat = feat.squeeze(dim=-1) # [n, c]


    cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1) # [N, c+3+1]
    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1) # [N, c+3]
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        # camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * 10
        appearance = pc.get_appearance(camera_indicies)

    # get offset's opacity
    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view) # [N, k]
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    # opacity mask generation
    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity>0.0)
    mask = mask.view(-1)
    density = getattr(pc, "density_controller", None)
    fixed_gate = getattr(pc, "density_fixed_gate", None)
    gate = None
    if fixed_gate is not None:
        gate = fixed_gate[visible_mask].reshape(-1, 1)
        mask = mask & (gate[:, 0] > 0)
    elif density is not None and density.active:
        anchor_score, offset_scores = density.gates(pc, visible_mask.nonzero(as_tuple=True)[0])
        gate = (anchor_score * offset_scores).reshape(-1, 1)
        if density_probe is not None:
            density_probe["scores"] = (anchor_score.detach(), offset_scores.detach())
            density_probe["sparsity"] = (
                density.options.density_anchor_cost * anchor_score.sum()
                + density.options.density_offset_cost * (anchor_score * offset_scores).sum() / pc.n_offsets
            ) / max(anchor_score.shape[0], 1)

    # select opacity 
    opacity = neural_opacity[mask]
    if gate is not None:
        opacity = opacity * gate[mask]
    if gaussian_budget is not None:
        if gaussian_budget < 1:
            raise ValueError("gaussian_budget must be positive")
        if opacity.shape[0] > gaussian_budget:
            if stage_timer is not None:
                stage_timer("topk_selection")
            scores = neural_opacity[mask, 0] if budget_ranking == "raw_opacity" else opacity[:, 0]
            keep = _budget_keep(scores, gaussian_budget)
            if stage_timer is not None:
                stage_timer("index_gather")
            selected = mask.nonzero(as_tuple=True)[0]
            mask = torch.zeros_like(mask)
            mask[selected[keep]] = True
            opacity = opacity[keep]
            if stage_timer is not None:
                stage_timer("gaussian_decode")

    # get offset's color
    semantic_cluster_ids = pc.get_visible_semantic_cluster_ids(visible_mask)
    if pc.appearance_dim > 0:
        if pc.add_color_dist:
            color_input = torch.cat([cat_local_view, appearance], dim=1)
        else:
            color_input = torch.cat([cat_local_view_wodist, appearance], dim=1)
    else:
        if pc.add_color_dist:
            color_input = cat_local_view
        else:
            color_input = cat_local_view_wodist
    if deferred_color is not None:
        deferred_color.update(inputs=color_input, cluster_ids=semantic_cluster_ids,
                              visible=visible_mask, slots=mask)
        color = None
    else:
        color = _predict_gaussian_colors(pc, color_input, semantic_cluster_ids, visible_mask,
                                         stage_timer, shared_expert_indices)
        if stage_timer is not None:
            stage_timer("gaussian_decode")
        if budget_selection is not None:
            budget_selection["color_anchors"] = color_input.shape[0]
    if density_probe is not None and density_probe.get("ablate") and semantic_cluster_ids is not None:
        if pc.has_semantic_color_experts() and pc.semantic_expert_blend > 0 and mask.any():
            routed = (semantic_cluster_ids >= 0) & (semantic_cluster_ids < len(pc.mlp_color_experts))
            with torch.no_grad():
                base = pc.apply_local_context_color(pc.mlp_color_fallback(color_input), visible_mask)
                density_probe["base_color"] = base.reshape(-1, 3)[mask]
                density_probe["routed"] = routed.repeat_interleave(pc.n_offsets)[mask]

    # get offset's cov
    if pc.add_cov_dist:
        scale_rot = pc.get_cov_mlp(cat_local_view)
    else:
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist)
    scale_rot = scale_rot.reshape([anchor.shape[0]*pc.n_offsets, 7]) # [mask]
    
    # offsets
    offsets = grid_offsets.view([-1, 3]) # [mask]
    
    # combine for parallel masking
    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)
    if color is None:
        masked = torch.cat([concatenated_repeated, scale_rot, offsets], dim=-1)[mask]
        scaling_repeat, repeat_anchor, scale_rot, offsets = masked.split([6, 3, 7, 3], dim=-1)
    else:
        color = color.reshape(anchor.shape[0] * pc.n_offsets, 3)
        masked = torch.cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)[mask]
        scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)
    
    # post-process cov
    scaling = scaling_repeat[:,3:] * torch.sigmoid(scale_rot[:,:3]) # * (1+torch.sigmoid(repeat_dist))
    rot = pc.rotation_activation(scale_rot[:,3:7])
    
    # post-process offsets to get centers for gaussians
    offsets = offsets * scaling_repeat[:,:3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot

def _make_rasterizer(viewpoint_camera, pipe, bg_color, scaling_modifier):
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )
    return GaussianRasterizer(raster_settings=raster_settings)


def _pixel_contribution(rasterizer, xyz, color, opacity, scaling, rot):
    # With geometry and opacity fixed, d(sum of red pixels)/d(red_i) is sum_p T_i(p) * alpha_i(p).
    with torch.enable_grad():
        probe_color = color.detach().requires_grad_(True)
        probe_image, _ = rasterizer(
            means3D=xyz.detach(), means2D=torch.zeros_like(xyz), shs=None,
            colors_precomp=probe_color, opacities=opacity.detach(),
            scales=scaling.detach(), rotations=rot.detach(), cov3D_precomp=None,
        )
        return torch.autograd.grad(probe_image[0].sum(), probe_color)[0][:, 0]


@torch.no_grad()
def budget_teacher_view(camera, pc, pipe, bg_color, minimum_candidates):
    visible = prefilter_voxel(camera, pc, pipe, bg_color)
    xyz, color, opacity, scaling, rot = generate_neural_gaussians(camera, pc, visible)
    if xyz.shape[0] <= minimum_candidates:
        return None
    rasterizer = _make_rasterizer(camera, pipe, bg_color, 1.0)
    scores = _pixel_contribution(rasterizer, xyz, color, opacity, scaling, rot)
    return xyz, opacity, scaling, scores


def _retained_colors(pc, deferred_color, indices, stage_timer, budget_selection, shared_expert_indices=False):
    if stage_timer is not None:
        stage_timer("color_input_gather")
    slots = deferred_color["slots"].nonzero(as_tuple=True)[0]
    if indices is not None:
        slots = slots.index_select(0, indices)
    owners = slots // pc.n_offsets
    anchors, color_rows = torch.unique_consecutive(owners, return_inverse=True)
    inputs = deferred_color["inputs"]
    cluster_ids = deferred_color["cluster_ids"]
    if len(anchors) != len(inputs):
        inputs = inputs.index_select(0, anchors)
        if cluster_ids is not None:
            cluster_ids = cluster_ids.index_select(0, anchors)
    selected_visible = None
    if getattr(pc, "local_context_enabled", False) and pc.local_context_is_ready():
        visible = deferred_color["visible"]
        if len(anchors) == deferred_color["inputs"].shape[0]:
            selected_visible = visible
        else:
            selected_visible = torch.zeros_like(visible)
            selected_visible[visible.nonzero(as_tuple=True)[0].index_select(0, anchors)] = True
    if budget_selection is not None:
        budget_selection["color_anchors"] = len(anchors)
    colors = _predict_gaussian_colors(pc, inputs, cluster_ids, selected_visible, stage_timer, shared_expert_indices)
    if stage_timer is not None:
        stage_timer("color_output_gather")
    return colors.reshape(-1, pc.n_offsets, 3)[color_rows, slots % pc.n_offsets].contiguous()


def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False, density_probe=None, gaussian_budget=None, budget_ranking="gated_opacity", budget_ranker=None, stage_timer=None, budget_gather="boolean_mask", budget_selection=None, late_color=False, shared_expert_indices=False):
    """Render a view with an optional Gaussian submission budget."""
    is_training = pc.get_color_mlp.training
    geometry_rankings = ("pixel_contribution", "projected_opacity", "learned_contribution", "coarse_occlusion")
    if budget_ranking not in ("raw_opacity", "gated_opacity", *geometry_rankings):
        raise ValueError(f"Unknown budget ranking: {budget_ranking}")
    rank_after_geometry = gaussian_budget is not None and budget_ranking in geometry_rankings
    if rank_after_geometry and (is_training or gaussian_budget < 1):
        raise ValueError("Geometry-based budget ranking requires eval mode and a positive Gaussian budget")
    if rank_after_geometry and budget_ranking == "learned_contribution" and budget_ranker is None:
        raise ValueError("Learned contribution ranking needs a fitted ranker")
    if budget_gather not in ("boolean_mask", "shared_indices"):
        raise ValueError(f"Unknown budget gather implementation: {budget_gather}")
    if budget_gather == "shared_indices" and not rank_after_geometry:
        raise ValueError("Shared-index gather needs geometry-based budget ranking")
    if late_color and (not rank_after_geometry or budget_ranking != "coarse_occlusion" or budget_gather != "shared_indices"):
        raise ValueError("Late color needs coarse-occlusion evaluation with shared indices")
    generation_budget = None if rank_after_geometry else gaussian_budget
    deferred_color = {} if late_color else None
    if stage_timer is not None:
        stage_timer("gaussian_decode")
    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training, density_probe=density_probe, gaussian_budget=generation_budget, budget_ranking=budget_ranking, stage_timer=stage_timer, shared_expert_indices=shared_expert_indices)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=is_training, gaussian_budget=generation_budget, budget_ranking=budget_ranking, stage_timer=stage_timer, deferred_color=deferred_color, budget_selection=budget_selection, shared_expert_indices=shared_expert_indices)

    if stage_timer is not None:
        stage_timer("rasterizer_setup")
    rasterizer = _make_rasterizer(viewpoint_camera, pipe, bg_color, scaling_modifier)
    indices = None
    if rank_after_geometry and xyz.shape[0] > gaussian_budget:
        if budget_ranking == "pixel_contribution":
            scores = _pixel_contribution(rasterizer, xyz, color, opacity, scaling, rot)
        elif budget_ranking == "coarse_occlusion":
            scores = coarse_occlusion_scores(viewpoint_camera, xyz, opacity, scaling * scaling_modifier, stage_timer=stage_timer)
        else:
            if stage_timer is not None:
                stage_timer("projection_and_scoring")
            features = budget_features(viewpoint_camera, xyz, opacity, scaling * scaling_modifier)
            scores = features[:, 0] + features[:, 1] if budget_ranking == "projected_opacity" else budget_ranker(features)
            scores = scores.masked_fill((features[:, 6] == 0) | (opacity[:, 0] < 1.0 / 255), -torch.inf)
        if stage_timer is not None:
            stage_timer("topk_selection")
        keep = _budget_keep(scores, gaussian_budget)
        if stage_timer is not None:
            stage_timer("index_gather")
        tensors = (xyz, color, opacity, scaling, rot)
        if budget_gather == "shared_indices":
            # nonzero preserves candidate order, including after an unsorted Top-K.
            indices = keep.nonzero(as_tuple=True)[0]
            xyz, color, opacity, scaling, rot = (
                tensor.index_select(0, indices) if tensor is not None else None for tensor in tensors
            )
        else:
            xyz, color, opacity, scaling, rot = (tensor[keep] for tensor in tensors)
            if budget_selection is not None:
                indices = keep.nonzero(as_tuple=True)[0]
        if budget_selection is not None:
            budget_selection["indices"] = indices

    if deferred_color is not None:
        color = _retained_colors(pc, deferred_color, indices, stage_timer, budget_selection, shared_expert_indices)

    # Keep the screen-space gradients used by the training density statistics.
    if stage_timer is not None:
        stage_timer("rasterizer_setup")
    screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True) + 0
    if retain_grad and screenspace_points.requires_grad:
        screenspace_points.retain_grad()
    
    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if stage_timer is not None:
        stage_timer("rasterization")
    rendered_image, radii = rasterizer(
        means3D = xyz,
        means2D = screenspace_points,
        shs = None,
        colors_precomp = color,
        opacities = opacity,
        scales = scaling,
        rotations = rot,
        cov3D_precomp = None)

    if stage_timer is not None:
        stage_timer("result_assembly")
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    if is_training:
        if density_probe is not None:
            with torch.no_grad():
                homogeneous = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
                clip = homogeneous @ viewpoint_camera.full_proj_transform
                ndc = clip[:, :2] / (clip[:, 3:4] + 1e-7)
                height, width = rendered_image.shape[-2:]
                pixels = ((ndc + 1) * xyz.new_tensor([width, height]) - 1) / 2
                density_probe["pixels"] = pixels
                if "routed" in density_probe:
                    candidates = (density_probe["routed"] & (radii > 0)).nonzero(as_tuple=True)[0]
                    if candidates.numel():
                        # Replace expert colors only within one randomly sampled screen tile.
                        seed = candidates[torch.randint(candidates.numel(), (1,), device=xyz.device)]
                        tiles = torch.floor(pixels / max(16, min(height, width) // 8))
                        ablated = density_probe["routed"] & (tiles == tiles[seed]).all(dim=1)
                        colors = torch.where(ablated[:, None], density_probe["base_color"], color)
                        density_probe["counterfactual"], _ = rasterizer(
                            means3D=xyz, means2D=screenspace_points, shs=None,
                            colors_precomp=colors, opacities=opacity, scales=scaling,
                            rotations=rot, cov3D_precomp=None,
                        )
                        density_probe["ablated"] = ablated
                    del density_probe["base_color"], density_probe["routed"]
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                "selection_mask": mask,
                "neural_opacity": neural_opacity,
                "scaling": scaling,
                }
    else:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                }


def prefilter_voxel(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_anchor, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_anchor


    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    radii_pure = rasterizer.visible_filter(means3D = means3D,
        scales = scales[:,:3],
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return radii_pure > 0
