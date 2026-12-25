"""Fit a pre-rasterization ranker to pixel-contribution labels from training cameras."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from gaussian_renderer import budget_teacher_view
from gaussian_renderer.budget_scoring import GaussianBudgetRanker, budget_features
from tools.eval_gaussian_budget import load_model


def collect_samples(scene, gaussians, pipeline, background, args):
    # Follow the saved sparse training subset when one exists.
    views = scene.getTrainCameras()
    subset = args.model / "sparse_train_views.json"
    if subset.is_file():
        names = set(json.loads(subset.read_text(encoding="utf-8"))["image_names"])
        views = [view for view in views if view.image_name in names]
    count = min(len(views), args.teacher_views)
    feature_blocks, label_blocks, used_views = [], [], []
    for i in range(count):
        view = views[(2 * i + 1) * len(views) // (2 * count)]
        frame = budget_teacher_view(view, gaussians, pipeline, background, args.budget)
        if frame is None:
            continue
        xyz, opacity, scaling, score = frame
        cutoff = score.topk(args.budget, sorted=False).values.min()
        # Zero-contribution ties at the budget boundary are interchangeable.
        important = (score > 0) & (score >= cutoff)
        pos = important.nonzero(as_tuple=True)[0]
        neg = (~important).nonzero(as_tuple=True)[0]
        if not len(pos) or not len(neg):
            continue
        ids = torch.cat([
            group[torch.randint(len(group), (args.samples_per_class,), device=score.device)]
            for group in (pos, neg)
        ])
        feature_blocks.append(budget_features(view, xyz[ids], opacity[ids], scaling[ids]))
        label_blocks.append(important[ids].float())
        used_views.append(view.image_name)
        print(f"Teacher {i + 1}/{count} {view.image_name}: {len(score):,} candidates, "
              f"{len(pos):,} retained with nonzero contribution", flush=True)
    if not used_views:
        raise RuntimeError("No sampled training view had enough candidates and both teacher classes; check the budget.")
    return torch.cat(feature_blocks), torch.cat(label_blocks), used_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--teacher-views", type=int, default=48)
    parser.add_argument("--samples-per-class", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if min(args.budget, args.iteration, args.teacher_views, args.samples_per_class, args.epochs) < 1:
        parser.error("budget, iteration, teacher-views, samples-per-class and epochs must be positive")

    torch.manual_seed(0)
    with torch.no_grad():
        _, scene, gaussians, pipeline, background = load_model(args.model, args.iteration)
        features, labels, views = collect_samples(scene, gaussians, pipeline, background, args)
        del scene, gaussians, background
        torch.cuda.empty_cache()

    ranker = GaussianBudgetRanker().to(features.device)
    ranker.feature_mean.copy_(features.mean(dim=0))
    ranker.feature_scale.copy_(features.std(dim=0, unbiased=False).clamp_min(1e-3))
    optimizer = torch.optim.Adam(ranker.parameters(), lr=0.003)
    print(f"Fitting ranker on {len(features):,} samples from {len(views)} training views.", flush=True)
    for epoch in range(args.epochs):
        totals = features.new_zeros(())
        for batch in torch.randperm(len(features), device=features.device).split(8192):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(ranker(features[batch]), labels[batch])
            loss.backward()
            optimizer.step()
            totals += loss.detach() * len(batch)
        print(f"Epoch {epoch + 1}/{args.epochs}: balanced training BCE {totals.item() / len(features):.5f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": ranker.cpu().state_dict(),
        "budget": args.budget,
        "source_model": str(args.model.resolve()),
        "iteration": args.iteration,
        "training_views": views,
    }, args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
