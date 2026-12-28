"""Measure image quality and Gaussian counts under inference-only per-frame budgets."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import lpips
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import prefilter_voxel, render
from gaussian_renderer.budget_scoring import GaussianBudgetRanker
from scene import Scene
from scene.gaussian_model_seg import GaussianModel
from utils.image_utils import psnr
from utils.loss_utils import ssim


def load_model(model_path, iteration):
    parser = argparse.ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    args = get_combined_args(parser, ["-m", str(model_path)])
    model = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    gaussians = GaussianModel(
        model.feat_dim, model.n_offsets, model.voxel_size, model.update_depth,
        model.update_init_factor, model.update_hierachy_factor, model.use_feat_bank,
        model.appearance_dim, model.ratio, model.add_opacity_dist, model.add_cov_dist,
        model.add_color_dist, model.semantic_num_experts,
    )
    scene = Scene(model, gaussians, load_iteration=iteration, shuffle=False)
    if gaussians.has_boundary_triangles:
        raise ValueError("Budget evaluation currently supports Gaussian-only models.")
    gaussians.eval()
    gaussians.compile_color_modules_for_inference()
    if gaussians.local_context_enabled:
        gaussians.build_local_context_neighbors()
    background = torch.full((3,), float(model.white_background), device="cuda")
    return model, scene, gaussians, pipeline, background


def render_frame(view, gaussians, pipeline, background, budget=None, visible=None, ranking="gated_opacity", ranker=None, stage_timer=None):
    if visible is None:
        if stage_timer is not None:
            stage_timer("anchor_prefilter")
        visible = prefilter_voxel(view, gaussians, pipeline, background)
    return render(view, gaussians, pipeline, background, visible_mask=visible, gaussian_budget=budget,
                  budget_ranking=ranking, budget_ranker=ranker, stage_timer=stage_timer)


def calibration_counts(views, count, gaussians, pipeline, background):
    count = min(len(views), count)
    frames = {}
    for i in range(count):
        view = views[(2 * i + 1) * len(views) // (2 * count)]
        pkg = render_frame(view, gaussians, pipeline, background)
        frames[view.image_name] = pkg["radii"].numel()
    return frames


def evaluate(views, gaussians, pipeline, background, budgets, lpips_fn, rankings=None, ranker=None):
    rankings = rankings or {}
    records = {label: [] for label in budgets}
    for view in views:
        visible = prefilter_voxel(view, gaussians, pipeline, background)
        target = (view.original_image[:3].to(background.device).clamp(0, 1) * 255).round()[None] / 255
        for label, budget in budgets.items():
            pkg = render_frame(view, gaussians, pipeline, background, budget, visible,
                               rankings.get(label, "gated_opacity"), ranker)
            radii = pkg["radii"]
            image = (pkg["render"].clamp(0, 1) * 255).round()[None] / 255
            records[label].append({
                "view": view.image_name,
                "submitted": radii.numel(),
                "visible": (radii > 0).sum().item(),
                "PSNR": psnr(image, target).mean().item(),
                "SSIM": ssim(image, target).mean().item(),
                "LPIPS": lpips_fn(image, target).mean().item(),
            })
    return records


class CudaStageTimer:
    def __init__(self):
        self.events = []
        self.labels = []

    def reset(self):
        self.labels.clear()

    def __call__(self, label):
        index = len(self.labels)
        if index == len(self.events):
            self.events.append(torch.cuda.Event(enable_timing=True))
        self.events[index].record()
        self.labels.append(label)

    def milliseconds(self):
        totals = defaultdict(float)
        for i, label in enumerate(self.labels[:-1]):
            totals[label] += self.events[i].elapsed_time(self.events[i + 1])
        return totals


def benchmark(views, gaussians, pipeline, background, budgets, rankings, ranker, repeats, profile_stages=False):
    # Include camera prefiltering, scoring, Top-K and rendering. Exclude image metrics and disk I/O.
    modes = [label for label in budgets if rankings.get(label) != "pixel_contribution"]
    timings = {label: [] for label in modes}
    stage_trials = {label: [] for label in modes}
    topk_counts = {label: [] for label in modes}
    timer = CudaStageTimer() if profile_stages else None
    for trial in range(repeats + 1):
        trial_times = {label: [] for label in modes}
        trial_stages = {label: defaultdict(float) for label in modes}
        trial_topk = {label: 0 for label in modes}
        for view in views:
            for label in modes:
                torch.cuda.synchronize()
                if timer is not None:
                    timer.reset()
                start = perf_counter()
                render_frame(view, gaussians, pipeline, background, budgets[label],
                             ranking=rankings.get(label, "gated_opacity"), ranker=ranker, stage_timer=timer)
                if timer is not None:
                    timer(None)
                torch.cuda.synchronize()
                trial_times[label].append(perf_counter() - start)
                if timer is not None and trial > 0:
                    stages = timer.milliseconds()
                    for stage, elapsed in stages.items():
                        trial_stages[label][stage] += elapsed
                    trial_topk[label] += "topk_and_gather" in stages
        if trial > 0:
            for label in modes:
                timings[label].append(mean(trial_times[label]))
                if timer is not None:
                    stage_trials[label].append({stage: total / len(views) for stage, total in trial_stages[label].items()})
                    topk_counts[label].append(trial_topk[label])
        modes = modes[1:] + modes[:1]
    if timer is None:
        return {
            label: {
                "median_ms_per_frame": 1000 * median(times),
                "median_fps": 1 / median(times),
                "trial_ms_per_frame": [1000 * t for t in times],
            }
            for label, times in timings.items()
        }
    return {
        label: {
            "median_stage_ms_per_frame": {
                stage: median(row.get(stage, 0) for row in trials)
                for stage in sorted({stage for row in trials for stage in row})
            },
            "trial_stage_ms_per_frame": trials,
            "topk_frames_per_trial": topk_counts[label],
        }
        for label, trials in stage_trials.items()
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--iteration", type=int, default=30_000)
    parser.add_argument("--calibration-views", type=int, default=24)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.95, 0.90])
    parser.add_argument("--rankings", nargs="+", default=["gated_opacity"],
                        choices=("raw_opacity", "gated_opacity", "pixel_contribution", "projected_opacity",
                                 "learned_contribution", "coarse_occlusion"))
    parser.add_argument("--ranker", type=Path, help="Checkpoint from tools.train_gaussian_ranker")
    parser.add_argument("--timing-repeats", type=int, default=0,
                        help="Time complete frames after one warm-up pass. Use an otherwise idle GPU.")
    parser.add_argument("--profile-stages", action="store_true",
                        help="Also split the rendering path into CUDA-event intervals in a separate pass.")
    args = parser.parse_args()
    if args.iteration < 1 or args.calibration_views < 1:
        parser.error("iteration and calibration-views must be positive")
    if any(not 0 < ratio <= 1 for ratio in args.ratios):
        parser.error("ratios must be greater than zero and at most one")
    if args.timing_repeats < 0:
        parser.error("timing-repeats cannot be negative")
    if args.profile_stages and args.timing_repeats < 1:
        parser.error("profile-stages requires at least one timing repeat")
    if "learned_contribution" in args.rankings and args.ranker is None:
        parser.error("learned_contribution requires --ranker")
    if args.output_dir.resolve() in (args.model.resolve(), args.reference_model.resolve()):
        parser.error("Use an output directory separate from the model directories")

    model, scene, gaussians, pipeline, background = load_model(args.reference_model, args.iteration)
    ref_settings = (model.source_path, model.resolution, model.images, model.white_background)
    train_views = scene.getTrainCameras()
    test_views = scene.getTestCameras()
    if not train_views or not test_views:
        raise ValueError("The reference model needs both training and held-out cameras.")
    ref_views = [(v.image_name, v.image_width, v.image_height) for v in test_views]

    calibration = calibration_counts(train_views, args.calibration_views, gaussians, pipeline, background)
    reference_train_mean = mean(calibration.values())
    budgets = {f"budget_{ratio:g}": max(1, int(reference_train_mean * ratio)) for ratio in args.ratios}
    print(f"Reference train submission mean over {len(calibration)} views: {reference_train_mean:,.1f}")
    print(f"Per-frame budgets: {budgets}")
    lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()
    records = evaluate(test_views, gaussians, pipeline, background, {"reference": None}, lpips_fn)
    timings = {}
    stage_timings = {}
    if args.timing_repeats:
        timings.update(benchmark(test_views, gaussians, pipeline, background, {"reference": None},
                                 {}, None, args.timing_repeats))
    if args.profile_stages:
        stage_timings.update(benchmark(test_views, gaussians, pipeline, background, {"reference": None},
                                       {}, None, args.timing_repeats, profile_stages=True))
    del train_views, test_views, scene, gaussians, background
    torch.cuda.empty_cache()

    model, scene, gaussians, pipeline, background = load_model(args.model, args.iteration)
    test_views = scene.getTestCameras()
    if (
        (model.source_path, model.resolution, model.images, model.white_background) != ref_settings
        or [(v.image_name, v.image_width, v.image_height) for v in test_views] != ref_views
    ):
        raise ValueError("The two models must use the same test images, resolution and background.")
    rankings = {}
    candidate_budgets = {"model_no_budget": None}
    for label, budget in budgets.items():
        for ranking in args.rankings:
            name = label if args.rankings == ["gated_opacity"] else f"{label}_{ranking}"
            candidate_budgets[name] = budget
            rankings[name] = ranking
    ranker = None
    if args.ranker is not None:
        checkpoint = torch.load(args.ranker, map_location="cuda", weights_only=True)
        ranker = GaussianBudgetRanker().cuda().eval()
        ranker.load_state_dict(checkpoint["state_dict"])
    records.update(evaluate(test_views, gaussians, pipeline, background, candidate_budgets, lpips_fn, rankings, ranker))
    if args.timing_repeats:
        timings.update(benchmark(test_views, gaussians, pipeline, background, candidate_budgets,
                                 rankings, ranker, args.timing_repeats))
    if args.profile_stages:
        stage_timings.update(benchmark(test_views, gaussians, pipeline, background, candidate_budgets,
                                       rankings, ranker, args.timing_repeats, profile_stages=True))

    reference_mean = mean(row["submitted"] for row in records["reference"])
    results = {}
    for label, rows in records.items():
        result = {key: mean(row[key] for row in rows) for key in ("submitted", "visible", "PSNR", "SSIM", "LPIPS")}
        result["budget"] = candidate_budgets.get(label)
        result["ranking"] = rankings.get(label)
        result["submitted_change_vs_reference_pct"] = 100 * (result["submitted"] / reference_mean - 1)
        results[label] = result
        print(f"{label}: {result['submitted']:,.0f} submitted, {result['visible']:,.0f} visible, "
              f"PSNR {result['PSNR']:.4f}, SSIM {result['SSIM']:.5f}, LPIPS {result['LPIPS']:.5f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "reference_model": str(args.reference_model.resolve()),
        "model": str(args.model.resolve()),
        "iteration": args.iteration,
        "reference_train_mean_submitted": reference_train_mean,
        "calibration_view_counts": calibration,
        "test_views": len(test_views),
        "ranker": str(args.ranker.resolve()) if args.ranker is not None else None,
        "results": results,
    }
    for name, data in (("summary.json", summary), ("per_view.json", records)):
        (args.output_dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if timings:
        timing_file = {"test_views": len(test_views), "repeats": args.timing_repeats,
                       "warmup_passes": 1, "timings": timings}
        (args.output_dir / "timings.json").write_text(json.dumps(timing_file, indent=2) + "\n", encoding="utf-8")
        for label, result in timings.items():
            print(f"{label}: {result['median_ms_per_frame']:.3f} ms/frame, {result['median_fps']:.2f} FPS")
    if stage_timings:
        stage_file = {"test_views": len(test_views), "repeats": args.timing_repeats,
                      "warmup_passes": 1, "method": "CUDA event intervals; skipped stages count as zero",
                      "stage_timings": stage_timings}
        (args.output_dir / "stage_timings.json").write_text(json.dumps(stage_file, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
