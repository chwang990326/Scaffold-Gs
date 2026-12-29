#!/usr/bin/env bash
# Train matched semantic models sequentially and compare per-scene Gaussian budgets.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
DATA_ROOT=${DATA_ROOT:-/data1/chwang/datasets/mipnerf360}
RUN_ROOT=${RUN_ROOT:-/data1/chwang/output/mipnerf360_occlusion_95}
WEIGHTS=${WEIGHTS:-"$PWD/weights"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

timing=0
profile=0
gather_ab=0
late_color_ab=0
color_profile=0
expert_index_ab=0
if [[ ${1:-} == --timing || ${1:-} == --profile || ${1:-} == --gather-ab || ${1:-} == --late-color-ab || ${1:-} == --color-profile || ${1:-} == --expert-index-ab ]]; then
  timing=1
  if [[ $1 != --timing ]]; then
    profile=1
  fi
  if [[ $1 == --gather-ab ]]; then
    gather_ab=1
  fi
  if [[ $1 == --late-color-ab || $1 == --color-profile ]]; then
    late_color_ab=1
  fi
  if [[ $1 == --color-profile ]]; then
    color_profile=1
  fi
  if [[ $1 == --expert-index-ab ]]; then
    expert_index_ab=1
  fi
  shift
fi
scenes=("$@")
if [[ ${#scenes[@]} -eq 0 ]]; then
  scenes=(bicycle stump room)
  if (( late_color_ab || expert_index_ab )); then
    scenes=(room)
  fi
fi

for scene in "${scenes[@]}"; do
  source_dir="$DATA_ROOT/$scene"
  if [[ ! -d "$source_dir/images" || ! -f "$source_dir/sparse/0/cameras.bin" ]]; then
    printf 'Missing Mip-NeRF360 images or COLMAP cameras for %s\n' "$source_dir" >&2
    exit 1
  fi
done

train_model() {
  local data=$1 model=$2 port=$3
  shift 3
  if [[ -s "$model/end_to_end_summary.json" && -s "$model/point_cloud/iteration_30000/point_cloud.ply" ]]; then
    printf 'Reusing completed model %s\n' "$model"
    return
  fi
  mkdir -p -- "$model"
  python -u seg_train.py \
    -s "$data" -m "$model" \
    --iterations 30000 --eval --appearance_dim 0 --voxel_size 0.001 \
    --update_init_factor 16 --ratio 1 -r -1 \
    --sam_checkpoint "$WEIGHTS/sam_hq_vit_base" \
    --clip_model_path "$WEIGHTS/clip-vit-base-patch32" \
    --method_profile semantic_expert_strong_8_b10 \
    --semantic_view_stride 1 --semantic_view_offset 0 --transductive_test_view_ratio 0 \
    --save_iterations 30000 --test_iterations 30000 --port "$port" "$@" \
    2>&1 | tee -- "$model/batch_train.log"
}

stage=budget_95
rankings=(raw_opacity projected_opacity coarse_occlusion pixel_contribution)
extra=()
if (( timing )); then
  stage=budget_95_timing
  rankings=(raw_opacity projected_opacity coarse_occlusion)
  extra=(--timing-repeats 3)
fi
if (( profile )); then
  stage=budget_95_profile
  extra+=(--profile-stages)
fi
if (( gather_ab )); then
  stage=budget_95_gather_ab
  extra+=(--compare-gather)
fi
if (( late_color_ab )); then
  stage=budget_95_late_color_ab
  extra+=(--compare-late-color)
fi
if (( color_profile )); then
  stage=budget_95_color_profile
  extra+=(--profile-color)
fi
if (( expert_index_ab )); then
  stage=budget_95_expert_index_ab
  extra+=(--compare-expert-indices --profile-color)
fi

for scene in "${scenes[@]}"; do
  printf '\n=== %s ===\n' "$scene"
  dir="$RUN_ROOT/$scene"
  control="$dir/expert_control"
  candidate="$dir/gates_sparse0"
  if (( timing )); then
    for model in "$control" "$candidate"; do
      if [[ ! -s "$model/point_cloud/iteration_30000/point_cloud.ply" ]]; then
        printf 'Missing checkpoint for %s. Run the training batch first.\n' "$model" >&2
        exit 1
      fi
    done
  else
    train_model "$DATA_ROOT/$scene" "$control" "${CONTROL_PORT:-8371}"
    train_model "$DATA_ROOT/$scene" "$candidate" "${CANDIDATE_PORT:-8372}" \
      --density_gates_only --density_sparse_weight 0
  fi

  out="$dir/$stage"
  mkdir -p -- "$out"
  python -u -m tools.eval_gaussian_budget \
    --reference-model "$control" --model "$candidate" \
    --iteration 30000 --calibration-views 24 --ratios 0.95 \
    --rankings "${rankings[@]}" --output-dir "$out" "${extra[@]}" \
    2>&1 | tee -- "$out/eval.log"
done

python - "$RUN_ROOT" "$stage" "${scenes[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root, stage = Path(sys.argv[1]), sys.argv[2]
rows = []
for scene in sys.argv[3:]:
    folder = root / scene / stage
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    result = summary["results"]
    views = json.loads((folder / "per_view.json").read_text(encoding="utf-8"))
    label = "budget_0.95_coarse_occlusion"
    coarse, reference = result[label], result["reference"]
    reference_psnr = {row["view"]: row["PSNR"] for row in views["reference"]}
    worst_delta, worst_view = min((row["PSNR"] - reference_psnr[row["view"]], row["view"])
                                 for row in views[label])
    row = {
        "scene": scene,
        "test_views": len(views[label]),
        "budget": coarse["budget"],
        "reference_submitted": round(reference["submitted"]),
        "coarse_submitted": round(coarse["submitted"]),
        "submitted_change_pct": round(coarse["submitted_change_vs_reference_pct"], 4),
        "reference_psnr": round(reference["PSNR"], 5),
        "raw_psnr": round(result["budget_0.95_raw_opacity"]["PSNR"], 5),
        "projected_psnr": round(result["budget_0.95_projected_opacity"]["PSNR"], 5),
        "coarse_psnr": round(coarse["PSNR"], 5),
        "coarse_ssim": round(coarse["SSIM"], 5),
        "coarse_lpips": round(coarse["LPIPS"], 5),
        "psnr_delta_vs_reference": round(coarse["PSNR"] - reference["PSNR"], 5),
        "worst_psnr_delta_vs_reference": round(worst_delta, 5),
        "worst_view": worst_view,
    }
    if stage != "budget_95":
        timing = json.loads((folder / "timings.json").read_text(encoding="utf-8"))["timings"]
        row.update(
            reference_ms=round(timing["reference"]["median_ms_per_frame"], 4),
            raw_ms=round(timing["budget_0.95_raw_opacity"]["median_ms_per_frame"], 4),
            coarse_ms=round(timing[label]["median_ms_per_frame"], 4),
            coarse_speedup_vs_reference=round(timing["reference"]["median_ms_per_frame"] /
                                             timing[label]["median_ms_per_frame"], 4),
        )
    else:
        row["pixel_contribution_psnr"] = round(result["budget_0.95_pixel_contribution"]["PSNR"], 5)
    if stage not in ("budget_95", "budget_95_timing"):
        stages = json.loads((folder / "stage_timings.json").read_text(encoding="utf-8"))["stage_timings"]
        coarse_profile = stages[label]
        coarse_stages = coarse_profile["median_stage_ms_per_frame"]
        raw_stages = stages["budget_0.95_raw_opacity"]["median_stage_ms_per_frame"]
        for key, mode, stage_name in (
            ("coarse_prefilter_ms", label, "anchor_prefilter"),
            ("coarse_geometry_decode_ms", label, "gaussian_decode"),
            ("coarse_color_prediction_ms", label, "color_prediction"),
            ("coarse_projection_ms", label, "projection"),
            ("coarse_tile_ms", label, "tile_statistics"),
            ("coarse_topk_selection_ms", label, "topk_selection"),
            ("coarse_index_gather_ms", label, "index_gather"),
            ("coarse_raster_ms", label, "rasterization"),
            ("uncapped_raster_ms", "model_no_budget", "rasterization"),
            ("raw_raster_ms", "budget_0.95_raw_opacity", "rasterization"),
            ("reference_raster_ms", "reference", "rasterization"),
        ):
            row[key] = round(stages[mode]["median_stage_ms_per_frame"].get(stage_name, 0), 4)
        row["coarse_decode_ms"] = round(coarse_stages["gaussian_decode"] + coarse_stages["color_prediction"], 4)
        row["coarse_topk_ms"] = round(coarse_stages.get("topk_selection", 0) + coarse_stages.get("index_gather", 0), 4)
        row["raw_topk_ms"] = round(raw_stages.get("topk_selection", 0) + raw_stages.get("index_gather", 0), 4)
        row["coarse_topk_frames"] = coarse_profile["topk_frames_per_trial"][0]
    if stage == "budget_95_gather_ab":
        optimized = f"{label}_shared_indices"
        optimized_stages = stages[optimized]["median_stage_ms_per_frame"]
        coarse_ms = timing[label]["median_ms_per_frame"]
        optimized_ms = timing[optimized]["median_ms_per_frame"]
        gather_ms = coarse_stages.get("index_gather", 0)
        optimized_gather_ms = optimized_stages.get("index_gather", 0)
        row.update(
            gather_ab_verified_views=summary["gather_ab_verified_views"][optimized],
            shared_topk_selection_ms=round(optimized_stages.get("topk_selection", 0), 4),
            shared_index_gather_ms=round(optimized_gather_ms, 4),
            index_gather_saved_ms=round(gather_ms - optimized_gather_ms, 4),
            shared_frame_ms=round(optimized_ms, 4),
            frame_saved_ms=round(coarse_ms - optimized_ms, 4),
        )
    if stage in ("budget_95_late_color_ab", "budget_95_color_profile"):
        early, late = f"{label}_shared_indices", f"{label}_late_color"
        early_stages = stages[early]["median_stage_ms_per_frame"]
        late_stages = stages[late]["median_stage_ms_per_frame"]
        early_ms = timing[early]["median_ms_per_frame"]
        late_ms = timing[late]["median_ms_per_frame"]
        early_anchors, late_anchors = result[early]["color_anchors"], result[late]["color_anchors"]
        row.update(
            late_color_verified_views=summary["late_color_ab_verified_views"][late],
            max_abs_rgb_error=result[late]["rgb_max_abs_error"],
            early_color_anchors=round(early_anchors),
            late_color_anchors=round(late_anchors),
            color_anchors_saved_pct=round(100 * (1 - late_anchors / early_anchors), 4),
            early_color_prediction_ms=round(early_stages["color_prediction"], 4),
            late_color_prediction_ms=round(late_stages["color_prediction"], 4),
            late_color_input_gather_ms=round(late_stages["color_input_gather"], 4),
            late_color_output_gather_ms=round(late_stages["color_output_gather"], 4),
            early_color_frame_ms=round(early_ms, 4),
            late_color_frame_ms=round(late_ms, 4),
            late_color_frame_saved_ms=round(early_ms - late_ms, 4),
            late_color_psnr_delta=round(result[late]["PSNR"] - result[early]["PSNR"], 6),
        )
    if stage == "budget_95_color_profile":
        color = json.loads((folder / "color_timings.json").read_text(encoding="utf-8"))["color_timings"]
        for prefix, mode in (("early", early), ("late", late)):
            part = color[mode]["median_stage_ms_per_frame"]
            for section in ("expert_routing", "expert_input_gather", "expert_mlp_forward",
                            "expert_writeback", "color_local_context"):
                row[f"{prefix}_{section}_ms"] = round(part.get(section, 0), 4)
    if stage == "budget_95_expert_index_ab":
        original, optimized = f"{label}_shared_indices", f"{label}_shared_expert_indices"
        original_ms = timing[original]["median_ms_per_frame"]
        optimized_ms = timing[optimized]["median_ms_per_frame"]
        original_color = stages[original]["median_stage_ms_per_frame"]["color_prediction"]
        optimized_color = stages[optimized]["median_stage_ms_per_frame"]["color_prediction"]
        row.update(
            expert_index_verified_views=summary["expert_index_ab_verified_views"][optimized],
            original_color_prediction_ms=round(original_color, 4),
            shared_expert_color_prediction_ms=round(optimized_color, 4),
            color_prediction_saved_ms=round(original_color - optimized_color, 4),
            original_frame_ms=round(original_ms, 4),
            shared_expert_frame_ms=round(optimized_ms, 4),
            expert_index_frame_saved_ms=round(original_ms - optimized_ms, 4),
        )
        color = json.loads((folder / "color_timings.json").read_text(encoding="utf-8"))["color_timings"]
        for prefix, mode in (("original", original), ("shared", optimized)):
            part = color[mode]["median_stage_ms_per_frame"]
            for section in ("expert_routing", "expert_input_gather", "expert_mlp_forward", "expert_writeback"):
                row[f"{prefix}_{section}_ms"] = round(part.get(section, 0), 4)
    rows.append(row)

path = root / f"{stage}_summary.csv"
with path.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved {path}")
PY
