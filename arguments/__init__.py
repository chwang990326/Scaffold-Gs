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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self.feat_dim = 32
        self.n_offsets = 10
        self.voxel_size =  0.001 # if voxel_size<=0, using 1nn dist
        self.update_depth = 3
        self.update_init_factor = 16
        self.update_hierachy_factor = 4

        self.use_feat_bank = False
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.lod = 0

        self.appearance_dim = 32
        self.semantic_num_experts = 4
        self.lowpoly = False
        self.ds = 1
        self.ratio = 1 # sampling the input point cloud
        self.undistorted = False 
        
        # In the Bungeenerf dataset, we propose to set the following three parameters to True,
        # Because there are enough dist variations.
        self.add_opacity_dist = False
        self.add_cov_dist = False
        self.add_color_dist = False
        
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.0
        self.position_lr_final = 0.0
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        
        self.offset_lr_init = 0.01
        self.offset_lr_final = 0.0001
        self.offset_lr_delay_mult = 0.01
        self.offset_lr_max_steps = 30_000

        self.feature_lr = 0.0075
        self.opacity_lr = 0.02
        self.scaling_lr = 0.007
        self.rotation_lr = 0.002
        self.semantic_adapter_lr = 0.005
        
        
        self.mlp_opacity_lr_init = 0.002
        self.mlp_opacity_lr_final = 0.00002  
        self.mlp_opacity_lr_delay_mult = 0.01
        self.mlp_opacity_lr_max_steps = 30_000

        self.mlp_cov_lr_init = 0.004
        self.mlp_cov_lr_final = 0.004
        self.mlp_cov_lr_delay_mult = 0.01
        self.mlp_cov_lr_max_steps = 30_000
        
        self.mlp_color_lr_init = 0.008
        self.mlp_color_lr_final = 0.00005
        self.mlp_color_lr_delay_mult = 0.01
        self.mlp_color_lr_max_steps = 30_000

        self.mlp_color_lr_init = 0.008
        self.mlp_color_lr_final = 0.00005
        self.mlp_color_lr_delay_mult = 0.01
        self.mlp_color_lr_max_steps = 30_000
        
        self.mlp_featurebank_lr_init = 0.01
        self.mlp_featurebank_lr_final = 0.00001
        self.mlp_featurebank_lr_delay_mult = 0.01
        self.mlp_featurebank_lr_max_steps = 30_000

        self.appearance_lr_init = 0.05
        self.appearance_lr_final = 0.0005
        self.appearance_lr_delay_mult = 0.01
        self.appearance_lr_max_steps = 30_000

        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        
        # for anchor densification
        self.start_stat = 500
        self.update_from = 1500
        self.update_interval = 100
        self.update_until = 15_000
        
        self.min_opacity = 0.005
        self.success_threshold = 0.8
        self.densify_grad_threshold = 0.0002
        self.semantic_loss_weight = 0.01
        self.semantic_loss_start_iter = 1_500
        self.semantic_loss_ramp_iters = 2_000
        self.semantic_sample_size = 4_096
        self.semantic_min_count = 64
        self.train_view_stride = 1
        self.train_view_offset = 0
        self.semantic_confidence_threshold = 0.6
        self.semantic_min_views = 2
        self.semantic_view_stride = 1
        self.semantic_view_offset = 0
        self.semantic_feature_source = "sam_clip"
        self.semantic_language_feature_level = 3
        self.semantic_cluster_attach_enabled = False
        self.semantic_attach_num_clusters = 256
        self.semantic_attach_topk_views = 5
        self.semantic_attach_min_views = 2
        self.semantic_attach_min_score = 0.03
        self.semantic_attach_min_points = 3
        self.semantic_attach_blend = 0.7
        self.semantic_attach_visibility_filter = False
        self.semantic_attach_depth_epsilon = 0.03
        self.semantic_boundary_kernel = 5
        self.semantic_min_interior_pixels = 32
        self.method_profile = "manual"
        self.semantic_cluster_seed = 42
        self.semantic_cluster_batch_size = 2_048
        self.semantic_cluster_xyz_weight = 0.15
        self.semantic_auto_experts = False
        self.semantic_auto_target_experts = 0
        self.semantic_auto_min_experts = 4
        self.semantic_auto_max_experts = 16
        self.semantic_auto_overcluster_factor = 3
        self.semantic_auto_sem_weight = 0.60
        self.semantic_auto_color_weight = 0.30
        self.semantic_auto_xyz_weight = 0.10
        self.semantic_auto_merge_threshold = 0.86
        self.semantic_auto_min_cluster_size = 256
        self.semantic_auto_min_cluster_ratio = 0.0
        self.semantic_auto_force_small_merge = False
        self.transductive_train_test_views = True
        self.transductive_test_view_count = 0
        self.transductive_test_view_ratio = 0.08
        self.transductive_test_view_seed = 42
        self.semantic_missing_policy = "shared_fallback"
        self.semantic_expert_blend = 0.25
        self.hierarchical_density = False
        self.density_gates_only = False
        self.density_lr = 0.001
        self.density_sparse_weight = 0.005
        self.density_anchor_cost = 1.0
        self.density_offset_cost = 1.0
        self.density_anchor_threshold = 0.25
        self.density_offset_threshold = 0.25
        self.density_min_observations = 12
        self.density_probe_interval = 25
        self.density_expert_protection = 0.015
        self.density_residual_weight = 1.0
        self.density_structure_weight = 1.0
        self.local_context_enabled = False
        self.local_context_k = 8
        self.local_context_dim = 16
        self.local_context_blend = 0.05
        self.local_context_lr_init = 0.001
        self.local_context_lr_final = 0.00005
        self.local_context_start_iter = -1
        self.local_context_chunk_size = 32_768
        self.boundary_loss_weight = 0.0
        self.boundary_loss_start_ratio = 0.6
        self.boundary_loss_ramp_iters = 2_000
        self.boundary_mask_score_thresh = 0.90
        self.boundary_mask_min_area_ratio = 0.005
        self.boundary_mask_max_area_ratio = 0.20
        self.boundary_border_ignore_ratio = 0.10
        self.boundary_center_inner_ratio = 0.25
        self.boundary_center_outer_ratio = 0.15
        self.boundary_center_min_overlap_ratio = 0.30
        self.boundary_gt_grad_thresh = 0.08
        self.boundary_min_pixels = 256
        self.triangle_feature_dim = 128
        self.enable_triangle_branch = False
        self.disable_triangle_branch = False
        self.triangle_init_start_iter = -1
        self.triangle_only_iters = 1_000
        self.triangle_ramp_iters = 1_000
        self.triangle_confidence_threshold = 0.55
        self.triangle_min_views = 2
        self.triangle_max_candidates = 1_024
        self.triangle_render_max_per_view = 256
        self.triangle_neighbor_k = 8
        self.triangle_init_scale = 1.0
        self.triangle_init_alpha = 0.35
        self.triangle_init_thickness = 2.0
        self.triangle_thickness_min = 1.0
        self.triangle_thickness_max = 6.0
        self.triangle_depth_temperature = 0.25
        self.triangle_render_sharpness = 6.0
        self.triangle_mask_band_kernel = 3
        self.triangle_mask_ring_weight = 0.35
        self.triangle_mask_min_pixels = 256
        self.triangle_support_band_scale = 2.5
        self.triangle_support_band_bias = 2.0
        self.triangle_support_sharpness_scale = 0.5
        self.triangle_support_min_weight = 0.10
        self.triangle_gt_grad_high_thresh = 0.16
        self.triangle_gt_peak_kernel = 3
        self.triangle_peak_min_pixels = 64
        self.triangle_ctrl_lr_init = 0.0005
        self.triangle_ctrl_lr_final = 0.00005
        self.triangle_ctrl_lr_delay_mult = 0.01
        self.triangle_ctrl_lr_max_steps = 30_000
        self.triangle_alpha_lr = 0.0005
        self.triangle_thickness_lr = 0.0005
        self.triangle_color_lr = 0.001
        self.triangle_semantic_lr = 0.0005
        self.triangle_loss_weight_mask = 0.02
        self.triangle_loss_weight_edge_rgb = 0.01
        self.triangle_loss_weight_sem = 0.005
        self.triangle_loss_weight_mv = 0.002
        self.triangle_loss_weight_depth = 0.002
        self.triangle_loss_weight_reg = 0.001
        self.triangle_log_interval = 50

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
